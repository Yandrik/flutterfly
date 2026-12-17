// Build an ordered list of original slot IDs. The same conservative bounds cover
// every optical pass. Vertex shaders still clip each periodic image precisely.
struct Cull {
    camera: vec2<f32>,
    reach: vec2<f32>,
    grid: f32,
    cap: u32,
    tiles: u32,
    blocks: u32,
};
@group(0) @binding(0) var<uniform> c: Cull;
@group(0) @binding(1) var<storage, read> projected: array<u32>;
// total, cap slot IDs, then five words per 128 slots (four masks and a base).
@group(0) @binding(2) var<storage, read_write> list: array<u32>;
@group(0) @binding(3) var<storage, read_write> args: array<u32,4>;
var<workgroup> bits: array<atomic<u32>,4>;
var<workgroup> sums: array<u32,128>;

fn block_base(i:u32) -> u32 { return 1u + c.cap + i * 5u; }

@compute @workgroup_size(128)
fn classify(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let id = group.x * 128u + lane;
    if (id < c.cap && (projected[id*16u+15u] & 0x01000000u) != 0u) {
        let pos = bitcast<vec2<f32>>(vec2<u32>(projected[id*16u],projected[id*16u+1u]));
        let d = pos-c.camera;
        if (all(abs(d-c.grid*round(d/c.grid)) <= c.reach)) {
            atomicOr(&bits[lane/32u],1u << (lane%32u));
        }
    }
    workgroupBarrier();
    if (lane < 4u) { list[block_base(group.x)+lane] = atomicLoad(&bits[lane]); }
}

fn population(b:u32) -> u32 {
    return countOneBits(list[b])+countOneBits(list[b+1u])
         + countOneBits(list[b+2u])+countOneBits(list[b+3u]);
}

// One workgroup scans contiguous ranges of blocks. Each lane processes at most
// 62 blocks for a million slots. No inter-workgroup spin waits or CPU counts.
@compute @workgroup_size(128)
fn prefix(@builtin(local_invocation_index) lane:u32) {
    let span = (c.blocks+127u)/128u;
    let start = lane*span;
    let end = min(c.blocks,start+span);
    var n = 0u;
    for (var i=start; i<end; i++) { n += population(block_base(i)); }
    sums[lane] = n;
    workgroupBarrier();
    for (var step_size=1u; step_size<128u; step_size*=2u) {
        var left = 0u;
        if (lane>=step_size) { left=sums[lane-step_size]; }
        workgroupBarrier();
        sums[lane]+=left;
        workgroupBarrier();
    }
    var base = sums[lane]-n;
    for (var i=start; i<end; i++) {
        let b=block_base(i);
        list[b+4u]=base;
        base+=population(b);
    }
    if (lane==127u) {
        list[0]=sums[127];
        args[0]=4u;
        args[1]=sums[127]*c.tiles;
        args[2]=0u;
        args[3]=0u;
    }
}

@compute @workgroup_size(128)
fn scatter(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    let b=block_base(group.x);
    let word=lane/32u;
    let bit=1u << (lane%32u);
    let mask=list[b+word];
    if ((mask & bit)==0u) { return; }
    var index=list[b+4u]+countOneBits(mask & (bit-1u));
    for (var j=0u;j<word;j++) { index+=countOneBits(list[b+j]); }
    list[1u+index]=group.x*128u+lane;
}
