"""Pure, anchor-checked source transforms. No I/O or production mutations."""
def replace_once(text,old,new):
    if text.count(old)!=1: raise ValueError(f'Expected exactly one source anchor: {old[:100]}')
    return text.replace(old,new,1)

def wrap(s):
    # Exact for signed coordinates and positive widths; fallback for all other sizes.
    s=replace_once(s,'fn wrap_index(x: i32, y: i32) -> u32 {\n    let g = i32(cfg.grid); return u32((y % g + g) % g) * cfg.grid + u32((x % g + g) % g);\n}', '''fn periodic_coord(v:i32,g:u32)->u32 {
    if (g & (g-1u))==0u {return bitcast<u32>(v)&(g-1u);}
    let n=i32(g);return u32((v%n+n)%n);
}
fn wrap_index(x: i32, y: i32) -> u32 {
    return periodic_coord(y,cfg.grid)*cfg.grid+periodic_coord(x,cfg.grid);
}''')
    s=replace_once(s,'let g=i32(cfg.grid/stride);\n    return level_offset(stride)+u32((y%g+g)%g)*u32(g)+u32((x%g+g)%g);','let g=cfg.grid/stride;\n    return level_offset(stride)+periodic_coord(y,g)*g+periodic_coord(x,g);')
    return s

STENCIL='''// Candidate: reuse periodic indices and spline coefficients across channels at a level.
struct CubicStencil { xs:vec4<u32>, ys:vec4<u32>, wx:vec4<f32>, wy:vec4<f32>, dx:vec4<f32>, dy:vec4<f32> }
fn cubic_stencil(pos:vec2<f32>,stride:u32)->CubicStencil {
    let q=pos/f32(stride);let p=vec2<i32>(floor(q));let f=fract(q);
    // Store absolute addresses in ys and relative x coordinates in xs. Both derive
    // from the exact level index function (including negative torus coordinates).
    let off=level_offset(stride);
    var xs=vec4<u32>(0u);var ys=vec4<u32>(0u);
    for(var k=0u;k<4u;k++) {
        xs[k]=level_index(p.x+i32(k)-1,0,stride)-off;
        ys[k]=level_index(0,p.y+i32(k)-1,stride);
    }
    return CubicStencil(xs,ys,cubic_weights(f.x),cubic_weights(f.y),cubic_derivative(f.x),cubic_derivative(f.y));
}
fn stencil_sample(st:CubicStencil,c:u32,stride:u32)->vec3<f32> {
    // Naga 0.19 requires dynamically indexed vector fields to be addressable on some backends.
    var a=st;
    var result=vec3<f32>(0.0);
    for(var y=0u;y<4u;y++){for(var x=0u;x<4u;x++){
        let raw=mid_field[a.ys[y]+a.xs[x]].v[c];
        var v=norm_field(raw,c);
        if stride!=1u {v=clamp(f32(raw)/(512.0*f32(stride*stride)),-1.0,1.0);}
        result+=v*vec3<f32>(a.wx[x]*a.wy[y],a.dx[x]*a.wy[y],a.wx[x]*a.dy[y]);
    }}return vec3<f32>(result.x,result.yz/f32(stride));
}
'''

def stencil(s):
    s=replace_once(s,'fn sample_gradient(pos:vec2<f32>,c:u32)->vec3<f32> {',STENCIL+'\nfn sample_gradient(pos:vec2<f32>,c:u32)->vec3<f32> {')
    start=s.index('    for(var c=0u;c<F;c++) {',s.index('fn propose('));end=s.index('    obs[48]',start)
    old=s[start:end]
    new='''    if CUBIC_SAMPLING==1u && cfg.sensor_frame>=2u {
        // Group read-only observations by resolution. No state mutation or reduction
        // order changes: each channel writes only its own three sensor entries.
        for(var level=0u;level<3u;level++) {
            let stride=select(1u,select(2u,8u,level==2u),level>0u);
            if level>0u && cfg.native_fields==0u {continue;}
            let st=cubic_stencil(p,stride);
            for(var c=0u;c<F;c++) {
                if signal_stride(c)!=stride {continue;}
                let v=stencil_sample(st,c,stride);obs[c]=v.x;
                if cfg.sensor_frame==3u {let g=v.yz;obs[F+c]=clamp(dot(g,sensor_axis)*4.0,-1.0,1.0);obs[2u*F+c]=clamp(dot(g,sensor_side)*4.0,-1.0,1.0);}
                else {obs[F+c]=clamp(v.y,-1.0,1.0);obs[2u*F+c]=clamp(v.z,-1.0,1.0);}
            }
        }
    } else {
'''+old+'    }\n'
    return s[:start]+new+s[end:]

def unroll(s):
    # Explicit ordered scalar additions, NOT dot() or reassociated reductions.
    # Four-at-a-time allows compiler to hoist loads without a giant generated kernel.
    loops=[('I','weight_at(base+k*I+q)*obs[q]'),('H','weight_at(base+H*I+k*H+q)*cells[j].h[q]'),('16u','weight_at(idbase+q)*cell_extra(j,q)'),('H','weight_at(outbase+k*H+q)*nh[q]'),('H','weight_at(row+q)*nh[q]')]
    import re
    for bound,expr in loops:
        old=f'for(var q=0u;q<{bound};q++){{z+={expr};}}'
        lines=''.join('z+='+re.sub(r'\bq\b',f'(q+{i}u)',expr)+';' for i in range(4))
        new=f'{{var q=0u;for(;q+3u<{bound};q+=4u){{{lines}}}for(;q<{bound};q++){{z+={expr};}}}}'
        s=replace_once(s,old,new)
    return s

def acc_soa(s):
    # Twenty 32-bit accumulator planes, same allocation (80 bytes/texel), no
    # change to committed cells/fields, checkpoint or host-side buffer lengths.
    # Signed additions are bit-equivalent modulo 2^32; all atomicAdd return values
    # in the original shader are discarded. Keep signed loads as bitcasts.
    import re
    s=replace_once(s,'var<storage,read_write> acc: array<Accum>;', 'var<storage,read_write> acc: array<atomic<u32>>;')
    s=replace_once(s,'fn level_footprint(pos:vec2<f32>,stride:u32)->Footprint {',
        'fn acc_index(j:u32,lane:u32)->u32 {return lane*field_slots()+j;}\nfn level_footprint(pos:vec2<f32>,stride:u32)->Footprint {')
    # Extract the access paths with a balanced one-level nested array index.
    pattern=r'&acc\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\.(demand|used|density|recycle|reserve_demand|reserve_used|reserve_gift|signal\[[^\]]+\])'
    lanes={'demand':0,'used':1,'density':2,'recycle':3,'reserve_demand':17,'reserve_used':18,'reserve_gift':19}
    matches=list(re.finditer(pattern,s))
    if len(matches)!=34: raise ValueError(f'Accumulator access inventory changed: {len(matches)}')
    for m in reversed(matches):
        j,field=m.groups();signed=field.startswith('signal[');lane='4u+u32('+field[7:-1]+')' if signed else str(lanes[field])+'u'
        address=f'&acc[acc_index({j},{lane})]'
        if signed:
            # Replace the complete call, not surrounding expressions. Find the
            # closing parenthesis through balanced nested arithmetic calls.
            start=s.rfind('atomic',0,m.start());prefix=s[start:m.start()]
            if prefix not in ('atomicLoad(','atomicAdd(','atomicStore('):raise ValueError('Unrecognized signed atomic call')
            end=m.end();depth=1
            while depth:
                ch=s[end];depth+=(ch=='(')-(ch==')');end+=1
            if prefix=='atomicLoad(': replacement='bitcast<i32>(atomicLoad('+address+'))'
            else:
                arg=s[m.end()+1:end-1]
                replacement=prefix+address+',bitcast<u32>(i32('+arg+')))' 
            s=s[:start]+replacement+s[end:]
        else:s=s[:m.start()]+address+s[m.end():]
    if re.search(pattern,s):raise ValueError('Unconverted accumulator access')
    return s

def state_cache(s):
    # Keep the old RNN/identity state in a function-local array, rather than
    # reloading cell AoS storage in every weight row. Actual register promotion
    # is compiler-dependent. The host already specializes array<f32,64>.
    a=s.index('fn identity_tune(');b=s.index('fn developmental_weight(',a)
    tune=s[a:b].replace('identity_tune(j:u32,','identity_tune(old:ptr<function,array<f32,64>>,').replace('cell_extra(j,q)','(*old)[H+q]')
    s=s[:a]+tune+s[b:]
    a=s.index('fn propose(');b=s.index('fn medium_gradient(',a);body=s[a:b]
    body=replace_once(body,'var obs: array<f32,51>;','var old = cells[j].h;\n    var obs: array<f32,51>;')
    body=body.replace('cells[j].h[q]','old[q]').replace('cells[j].h[(q+','old[(q+').replace('cells[j].h[k]','old[k]')
    body=body.replace('cell_extra(j,q)','old[H+q]').replace('cell_extra(j,(q+','old[H+(q+').replace('cell_extra(j,k-8u)','old[H+k-8u]')
    # For unrolled identity inputs, replacement above needs matching bracket.
    import re
    body=re.sub(r'old\[H\+\(q\+([0-3])u\)\)',r'old[H+(q+\1u)]',body)
    body=body.replace('identity_tune(j,','identity_tune(&old,')
    if body.count('identity_tune(&old,')!=2 or body.count('var old = cells[j].h;')!=1:raise ValueError('State-cache anchors changed')
    return s[:a]+body+s[b:]

def propose_workgroup(s, size):
    if size not in (32, 128): raise ValueError('Unsupported proposal workgroup')
    return replace_once(s, '@compute @workgroup_size(64)\nfn propose(', f'@compute @workgroup_size({size})\nfn propose(')

def host_variant(s, variant):
    if variant.startswith('genome-tile'): return genome_tile_host(s,int(variant.split('tile')[1]))
    if variant not in ('propose-wg32','propose-wg128'): return s
    size=int(variant.split('wg')[1])
    anchor='pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);'
    a=s.index('for (i, pipeline) in self.gpu.pipelines.iter().enumerate()');b=s.index('fn rebuild_density',a)
    body=replace_once(s[a:b],anchor,f'pass.dispatch_workgroups(count.div_ceil(if PHASES[i] == "propose" {{ {size} }} else {{ WORKGROUP }}), 1, 1);')
    return s[:a]+body+s[b:]

def identity_unroll(s):
    old='for(var q=0u;q<16u;q++){\n        let z=cell_extra(j,q);gain+=weight_at(at+q)*z;bias+=weight_at(at+416u+q)*z;\n    }'
    new='\n    '.join(f'let z{q}=cell_extra(j,{q}u);gain+=weight_at(at+{q}u)*z{q};bias+=weight_at(at+416u+{q}u)*z{q};' for q in range(16))
    return replace_once(s,old,new)

def generate(s,variant):
    if variant.startswith('genome-tile'): return genome_tile(s,int(variant.split('tile')[1]))
    if variant in ('propose-wg32','propose-wg128'): return propose_workgroup(s,int(variant.split('wg')[1]))
    for name in (('wrap','stencil','unroll','acc-soa') if variant=='combined' else ('stencil','unroll','state-cache') if variant=='neural-hot' else (variant,)):
        s=globals()[name.replace('-','_')](s)
    return s


# Tile-local transpose of private genomes; no padding, no precision changes.
# Banked genomes retain the existing layout. Same mapping on both sides of ABI.
def genome_tile(s, width):
    body=f'''fn physical_weight_index(logical:u32)->u32 {{
    if BANK_SIZE>0u {{return logical;}}
    let slot=logical/GENE_STRIDE;let gene=logical%GENE_STRIDE;
    let first=(slot/{width}u)*{width}u;let lanes=min({width}u,cfg.cap-first);
    return first*GENE_STRIDE+gene*lanes+(slot-first);
}}
'''
    return replace_once(s,'// GENOME_ACCESSORS',body+'// GENOME_ACCESSORS')

def genome_tile_host(s, width):
    # The canonical logical offset stays authoritative for every consumer.
    s=replace_once(s,'struct World {','''struct World {
    private_genome_layout: Option<(usize, usize)>, // (slots, words per genome)
''')
    s=replace_once(s,'let genome_bytes = bytemuck::cast_slice::<f32, u8>(w);','''let private_genome_layout = (!o.banked()).then_some((o.cap as usize, o.genome_stride()));
        let tiled;
        let genome_bytes = if let Some((slots, stride)) = private_genome_layout {
            tiled = tile_genomes(w, slots, stride);
            bytemuck::cast_slice::<f32,u8>(&tiled)
        } else { bytemuck::cast_slice::<f32,u8>(w) };''')
    s=replace_once(s,'Self {\n            gpu,\n            bind,','Self {\n            private_genome_layout,\n            gpu,\n            bind,')
    # The shader factory's injected accessor strings are the only paths to weights.
    s=replace_once(s,'fn weight_at(index:u32)->f32 { return weights0[index]; }','fn weight_at(logical:u32)->f32 { let index=physical_weight_index(logical); return weights0[index]; }')
    s=replace_once(s,'fn weight_store(index:u32,value:f32) { weights0[index]=value; }','fn weight_store(logical:u32,value:f32) { let index=physical_weight_index(logical); weights0[index]=value; }')
    s=replace_once(s,'fn weight_at(index:u32)->f32 { if index<WEIGHT_SHARD_FLOATS','fn weight_at(logical:u32)->f32 { let index=physical_weight_index(logical); if index<WEIGHT_SHARD_FLOATS')
    s=replace_once(s,'fn weight_store(index:u32,value:f32) { if index<WEIGHT_SHARD_FLOATS','fn weight_store(logical:u32,value:f32) { let index=physical_weight_index(logical); if index<WEIGHT_SHARD_FLOATS')
    s=replace_once(s,'    fn read_genome_at(&self, offset: u64, size: u64) -> Vec<u8> {','''    fn read_genome_at(&self, offset: u64, size: u64) -> Vec<u8> {
        let Some((slots,stride)) = self.private_genome_layout else { return self.read_genome_raw(offset,size); };
        assert_eq!((offset|size)&3,0);
        if size==0 {return Vec::new();}
        let first=offset as usize/4;let end=first+size as usize/4;
        assert!(end<=slots*stride);
        // Read a contiguous span of complete tiles, even across physical shards.
        let lo=(first/stride/GENOME_TILE)*GENOME_TILE;
        let hi=(((end-1)/stride/GENOME_TILE+1)*GENOME_TILE).min(slots);
        let raw=self.read_genome_raw((lo*stride*4) as u64,((hi-lo)*stride*4) as u64);
        let mut out=Vec::with_capacity(size as usize);
        for k in first..end {let p=(tile_index(k,slots,stride)-lo*stride)*4;out.extend_from_slice(&raw[p..p+4]);}
        out
    }
    fn read_genome_raw(&self, offset: u64, size: u64) -> Vec<u8> {''')
    s=replace_once(s,'    fn write_genome_at(&self, offset: u64, bytes: &[u8]) {','''    fn write_genome_at(&self, offset: u64, bytes: &[u8]) {
        if let Some((slots,stride))=self.private_genome_layout {
            assert_eq!(offset&3,0);assert_eq!(bytes.len()&3,0);
            let first=offset as usize/4;assert!(first+bytes.len()/4<=slots*stride);
            // Explicit interventions are rare. Preserve arbitrary aligned edits.
            for (i,word) in bytes.chunks_exact(4).enumerate() {
                self.write_genome_raw((tile_index(first+i,slots,stride)*4) as u64,word);
            }
        } else { self.write_genome_raw(offset,bytes); }
    }
    fn write_genome_raw(&self, offset: u64, bytes: &[u8]) {''')
    # Inline so the existing main.rs checkpoint fingerprint covers these routines.
    s += f'''
// Generated candidate only: canonical-to-physical weight permutation.
const GENOME_TILE: usize = {width};
fn tile_index(logical:usize,slots:usize,stride:usize)->usize {{
    let slot=logical/stride;let gene=logical%stride;
    let first=slot/GENOME_TILE*GENOME_TILE;let lanes=GENOME_TILE.min(slots-first);
    first*stride+gene*lanes+slot-first
}}
fn tile_genomes(w:&[f32],slots:usize,stride:usize)->Vec<f32> {{
    assert_eq!(w.len(),slots*stride);
    let mut out=vec![0.0;w.len()];
    for (i,&value) in w.iter().enumerate() {{out[tile_index(i,slots,stride)]=value;}}
    out
}}
#[cfg(test)]
#[test]
fn tiled_genome_bits_round_trip() {{
    for n in [1,31,32,33,63,64,65,257] {{
        for stride in [1,7,2910] {{
            let src:Vec<f32>=(0..n*stride).map(|i|f32::from_bits((i as u32).wrapping_mul(2654435761))).collect();
            let tiled=tile_genomes(&src,n,stride);
            for (i,v) in src.iter().enumerate() {{assert_eq!(v.to_bits(),tiled[tile_index(i,n,stride)].to_bits());}}
        }}
    }}
}}
'''
    return s
