// Read-only committed-state reductions. Each partial is an exact emulated u64.
struct Settings { cap:u32, fine:u32, stride:u32, banked:u32, corpse:u32, pad0:u32, pad1:u32, pad2:u32 }
@group(0) @binding(0) var<uniform> cfg:Settings;
@group(0) @binding(1) var<storage,read> cells:array<u32>;
@group(0) @binding(2) var<storage,read> fields:array<i32>;
@group(0) @binding(3) var<storage,read_write> partials:array<vec2<u32>>;
// FEED_BIND
const LANES:u32=64u;
const METRICS:u32=10u;
var<workgroup> sums:array<vec2<u32>,640>;
fn add64(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{let lo=a.x+b.x;return vec2<u32>(lo,a.y+b.y+select(0u,1u,lo<a.x));}
@compute @workgroup_size(64)
fn reduce(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) wgid:vec3<u32>){
    let i=gid.x;
    var v:array<u32,10>;
    if i<cfg.cap {
        let a=i*cfg.stride;
        let alive=cells[a+5u]!=0u;
        v[0]=select(0u,1u,alive);
        v[1]=cells[a+cfg.stride-4u];
        v[2]=cells[a+cfg.stride-3u];
        v[3]=select(cells[a+11u],0u,cfg.banked!=0u);
        v[4]=select(0u,cells[a+4u],alive);
        v[8]=select(0u,cells[a+8u],alive);
        v[9]=select(0u,cells[a+9u],alive);
    }
    if i<cfg.fine {
        let a=i*16u;
        v[5]=u32(max(0,fields[a]));
        let stored=u32(max(0,fields[a+15u]));
        v[6]=select(stored,0u,cfg.corpse!=0u);
        v[7]=select(0u,stored,cfg.corpse!=0u);
    }
    // FEED_TOTALS
    for(var k=0u;k<METRICS;k++){sums[k*LANES+lane]=vec2<u32>(v[k],0u);}
    workgroupBarrier();
    for(var step=LANES/2u;step>0u;step=step/2u){
        if lane<step {for(var k=0u;k<METRICS;k++){let a=k*LANES+lane;sums[a]=add64(sums[a],sums[a+step]);}}
        workgroupBarrier();
    }
    if lane==0u {for(var k=0u;k<METRICS;k++){partials[wgid.x*METRICS+k]=sums[k*LANES];}}
}
