// Observation-only fixed-grid map; no binding can write simulation cells.
// Inspired by the peer eval_map.wgsl; FLUTTER cell ABI and fixed-point scales.
struct MapConfig { grid:u32, slots:u32, stride:u32, width:u32 }
struct Bin {
    count:atomic<u32>, vx:atomic<i32>, vy:atomic<i32>, speed:atomic<u32>, energy:atomic<u32>, representative:atomic<u32>,
}
@group(0) @binding(0) var<uniform> cfg:MapConfig;
@group(0) @binding(1) var<storage,read> cells:array<u32>;
@group(0) @binding(2) var<storage,read_write> bins:array<Bin>;
@compute @workgroup_size(64)
fn bin_cells(@builtin(global_invocation_id) gid:vec3<u32>) {
    let id=gid.x;if id>=cfg.slots {return;}
    let a=id*cfg.stride;if cells[a+5u]==0u {return;}
    let p=vec2<f32>(bitcast<f32>(cells[a]),bitcast<f32>(cells[a+1u]));
    let v=clamp(vec2<f32>(bitcast<f32>(cells[a+2u]),bitcast<f32>(cells[a+3u])),vec2<f32>(-1.0),vec2<f32>(1.0));
    let q=vec2<u32>(clamp(floor(p*f32(cfg.width)/f32(cfg.grid)),vec2<f32>(0.0),vec2<f32>(f32(cfg.width-1u))));
    let i=q.y*cfg.width+q.x;
    // Capacity <= 1,000,000 ensures worst-case sums fit 32 bits. Energy is
    // quarter-unit quantized and the representative is NOT a modal founder.
    let en=min(cells[a+4u],8192u)/4u;
    atomicAdd(&bins[i].count,1u);
    atomicAdd(&bins[i].vx,i32(round(v.x*1024.0)));
    atomicAdd(&bins[i].vy,i32(round(v.y*1024.0)));
    atomicAdd(&bins[i].speed,u32(round(length(v)*1024.0)));
    atomicAdd(&bins[i].energy,en);
    atomicMax(&bins[i].representative,(en<<20u)|id);
}
@compute @workgroup_size(64)
fn resolve_bins(@builtin(global_invocation_id) gid:vec3<u32>) {
    let i=gid.x;if i>=cfg.width*cfg.width || atomicLoad(&bins[i].count)==0u {return;}
    let slot=atomicLoad(&bins[i].representative)&0xfffffu;
    atomicStore(&bins[i].representative,cells[slot*cfg.stride+6u]);
}
