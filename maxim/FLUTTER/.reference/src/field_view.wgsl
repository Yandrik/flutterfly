// Read-only visualization projection. Only requested planes are dispatched.
// This is not a physics or scientific readback; resolution is capped by the host.
struct Settings { grid:u32, width:u32, mask:u32, native_fields:u32, polar:u32, cic:u32, pad0:u32, pad1:u32 }
struct Texel {v:array<i32,16>}
@group(0) @binding(0) var<uniform> cfg:Settings;
@group(0) @binding(1) var<storage,read> field:array<Texel>;
@group(0) @binding(2) var<storage,read_write> output:array<f32>;
// FOOD_BIND
fn food_mean(id:vec2<u32>)->f32 {
    // FOOD_MEAN
    return 0.0;
}
fn stride(c:u32)->u32 {
    if cfg.native_fields==1u && c>=6u && c<=14u && !(cfg.polar==1u && c>=13u){return select(8u,2u,c<=10u);}
    return 1u;
}
fn wrap(v:i32,g:u32)->u32 {if v>=0{return u32(v)%g;}let r=(0u-bitcast<u32>(v))%g;return select(g-r,0u,r==0u);}
fn value(x:i32,y:i32,c:u32,st:u32)->f32 {
    let g=cfg.grid/st;let fine=cfg.grid*cfg.grid;
    var off=0u;if st==2u{off=fine;}else if st==8u{off=fine+fine/4u;}
    let v=f32(field[off+wrap(y,g)*g+wrap(x,g)].v[c]);
    if c==1u && cfg.cic==1u{return v/256.0;}
    return v/f32(st*st);
}
@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id:vec3<u32>){
    let count=cfg.width*cfg.width;
    if id.x>=count || id.y>=countOneBits(cfg.mask){return;}
    // Dispatch y is the compact channel number. The same small mask is used by all threads in a group.
    var bits=cfg.mask;for(var k=0u;k<id.y;k++){bits=bits&(bits-1u);}
    let c=firstTrailingBit(bits);
    if c==16u {output[id.y*count+id.x]=food_mean(vec2<u32>(id.x%cfg.width,id.x/cfg.width));return;}
    let st=stride(c);
    let p=vec2<f32>(f32(id.x%cfg.width),f32(id.x/cfg.width))*f32(cfg.grid)/f32(cfg.width*st);
    let base=vec2<i32>(floor(p));let f=fract(p);
    let a=value(base.x,base.y,c,st);let b=value(base.x+1,base.y,c,st);
    let d=value(base.x,base.y+1,c,st);let e=value(base.x+1,base.y+1,c,st);
    output[id.y*count+id.x]=mix(mix(a,b,f.x),mix(d,e,f.x),f.y);
}
