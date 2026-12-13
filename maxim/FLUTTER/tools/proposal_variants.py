"""Ordered FP32 proposal alternatives. Physical access only inside proposal."""
from kernel_transforms import replace_once, genome_tile, genome_tile_host, unroll


def redirect(shader, accessor):
    # These two functions share logical, absolute word offsets. Other passes
    # (including mutation) deliberately use the ordinary logical accessor.
    for start, end in [('fn identity_tune(', 'fn developmental_weight('),
                       ('fn propose(', 'let fp=footprint(p);')]:
        lo = shader.index(start)
        hi = shader.index(end, lo)
        block = shader[lo:hi]
        if 'weight_at(' not in block:
            raise ValueError(f'No proposal loads in {start}')
        shader = shader[:lo] + block.replace('weight_at(', accessor) + shader[hi:]
    return shader


def stripe(shader):
    # Compute lane and stride from j, independent of the inner-loop index.
    # Subtract the logical base before multiplying, avoiding a large product.
    s = redirect(genome_tile(shader, 32), 'proposal_load(j,')
    return replace_once(s, '// GENOME_ACCESSORS', """// GENOME_ACCESSORS
fn proposal_load(j:u32, logical:u32)->f32 {
    if BANK_SIZE>0u {return weight_at(logical);}
    let first=j & 0xffffffe0u;
    let lanes=min(32u,cfg.cap-first);
    let index=first*GENE_STRIDE+(logical-j*GENE_STRIDE)*lanes+(j-first);
    return physical_load(index);
}""")


def stripe_host(source):
    source = genome_tile_host(source, 32)
    # Reuse the generated one/two-shard branch on physical addresses.
    return replace_once(source, '        if self.compact_cells() {\n            shader.replace("array<f32,64>"',
        '''        let shader = shader.replace("fn weight_at(logical:u32)->f32 { let index=physical_weight_index(logical);",
            "fn weight_at(logical:u32)->f32 { return physical_load(physical_weight_index(logical)); } fn physical_load(index:u32)->f32 {");
        assert!(shader.contains("fn physical_load("));
        if self.compact_cells() {
            shader.replace("array<f32,64>"''')


def cooperative(shader):
    # 12 KiB, fits H16 development. Private, larger, and override reads
    # fall back to canonical storage. Barrier must precede all early returns.
    s = redirect(shader, 'bank_load(')
    s = replace_once(s, '// GENOME_ACCESSORS', """// GENOME_ACCESSORS
var<workgroup> shared_genes: array<f32,3072>;
fn bank_load(index:u32)->f32 {
    if BANK_SIZE==1u && GENE_STRIDE<=3072u && index<GENE_STRIDE {
        return shared_genes[index];
    }
    return weight_at(index);
}""")
    entry = 'fn propose(@builtin(global_invocation_id) gid: vec3<u32>) {'
    return replace_once(s, entry, entry + """
    if BANK_SIZE==1u && GENE_STRIDE<=3072u {
        for(var i=gid.x%64u;i<GENE_STRIDE;i+=64u){shared_genes[i]=weight_at(i);}
        workgroupBarrier();
    }""")


# Each descriptor pairs the WGSL and host transform. No runtime selector.
EXPERIMENTS = {
    'stripe32': (stripe, stripe_host),
    'stripe32-unroll': (lambda s: stripe(unroll(s)), stripe_host),
    'bank-cache': (cooperative, lambda s: s),
}


def split_spawn(s):
    """16 lanes per private parent. Lane zero alone commits child and traits."""
    lo = s.index('fn spawn(')
    hi = s.index('fn immigrate(', lo)
    body = s[lo:hi]
    key = 'let key=hash32(cfg.seed ^ hash32(cfg.tick) ^ hash32(j) ^ hash32(child.born));'
    body = replace_once(body, key, '')
    # No invocation writes the parent's born field. Every winning dst was
    # dead at arbitration, so no winner can also be another winner's dst.
    body = replace_once(body, 'var child=cells[j];', """
    let lane=gid.y;
    let key=hash32(cfg.seed ^ hash32(cfg.tick) ^ hash32(j) ^ hash32(cells[j].born));
    if lane==0u {
    var child=cells[j];""")
    body = replace_once(body, 'cells[dst]=child;', 'cells[dst]=child;\n    }')
    body = replace_once(body, 'for(var k=0u;k<P;k++){', 'for(var k=lane;k<P;k+=16u){')
    body = replace_once(body, 'for(var k=0u;k<4u;k++){', 'if lane!=0u {return;}\n    for(var k=0u;k<4u;k++){')
    return s[:lo] + body + s[hi:]


def split_host(s):
    lo = s.index('    fn encode_step(')
    hi = s.index('    fn rebuild_density(',lo)
    block = replace_once(s[lo:hi], 'pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);',
        '''let lanes = if PHASES[i] == "spawn" && !o.banked() { 16 } else { 1 };
            pass.dispatch_workgroups(count.div_ceil(WORKGROUP), lanes, 1);''')
    return s[:lo]+block+s[hi:]


EXPERIMENTS.update({
    'spawn16': (split_spawn, split_host),
    'stripe-spawn': (lambda s: split_spawn(stripe(unroll(s))), lambda s: split_host(stripe_host(s))),
})


def fast_host(source):
    """Move integer division outside the canonical readback inner loop."""
    source = split_host(stripe_host(source))
    return replace_once(source,
        'for k in first..end {let p=(tile_index(k,slots,stride)-lo*stride)*4;out.extend_from_slice(&raw[p..p+4]);}',
        """let mut k = first;
        while k < end {
            let slot = k / stride;
            let lanes = GENOME_TILE.min(slots - slot / GENOME_TILE * GENOME_TILE);
            let stop = end.min((slot + 1) * stride);
            let mut p = (tile_index(k, slots, stride) - lo * stride) * 4;
            for _ in k..stop {
                out.extend_from_slice(&raw[p..p+4]);
                p += lanes * 4;
            }
            k = stop;
        }""")


def forced_shard(source):
    # Test only. Intentionally split inside a full tile and a word row.
    return replace_once(fast_host(source), 'max_single.min(u32::MAX as u64 - 3)',
                        'max_single.min(160000004)')


EXPERIMENTS.update({
    'stripe-fast': (EXPERIMENTS['stripe-spawn'][0], fast_host),
    'stripe-shard-test': (EXPERIMENTS['stripe-spawn'][0], forced_shard),
})

# Further isolated exact-FP32 candidates. The original winning stripe-fast
# remains available byte-for-byte in the archived evidence. No default switch.
def stripe_copy(shader, lanes=16):
    s=EXPERIMENTS['stripe-fast'][0](shader)
    lo=s.index('fn spawn('); hi=s.index('fn immigrate(',lo)
    body=s[lo:hi]
    # The original branch cannot mutate when the rate is exactly zero.
    # Keep trait handling, keyed RNG for mutating offspring, and slot arbitration.
    anchor='for(var k=lane;k<P;k+=16u){'
    body=replace_once(body,anchor,'''if cfg.controller_mode!=2u && (cfg.controller_mode!=0u || cfg.mutation_rate==0.0) {
        for(var k=lane;k<P;k+=16u){
            weight_store(dst*GENE_STRIDE+k,weight_at(j*GENE_STRIDE+k));
        }
    } else {
    for(var k=lane;k<P;k+=16u){''')
    body=replace_once(body,'if lane!=0u {return;}','}\n    if lane!=0u {return;}')
    body=body.replace('k+=16u)',f'k+={lanes}u)')
    return s[:lo]+body+s[hi:]

def stripe_copy_host(source, lanes=16):
    s=fast_host(source)
    if lanes==16:return s
    return replace_once(s,'PHASES[i] == "spawn" && !o.banked() { 16 }',f'PHASES[i] == "spawn" && !o.banked() {{ {lanes} }}')

for _lanes in (4,8,16,32):
    EXPERIMENTS[f'stripe-copy{_lanes}']=(
        lambda shader, lanes=_lanes: stripe_copy(shader,lanes),
        lambda source, lanes=_lanes: stripe_copy_host(source,lanes))

# Lossless immutable cohort representation: only eligible zero-mutation private
# groups; all other configurations keep the original private/frozen layout.
import dedup_variant
EXPERIMENTS['clone-pool']=(dedup_variant.shader,dedup_variant.host)
