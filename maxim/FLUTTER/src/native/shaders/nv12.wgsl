// One invocation owns four luma samples on two rows and two UV pairs.
// Output is limited-range BT.709, from the renderer's already sRGB-coded RGB.
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output_words: array<u32>;
fn yuv(p: vec2<u32>) -> vec3<f32> {
    let rgb = textureLoad(source, vec2<i32>(p), 0).rgb;
    let l = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec3<f32>(16.0 + 219.0*l, 128.0 + 112.0*(rgb.b-l)/0.9278, 128.0 + 112.0*(rgb.r-l)/0.7874);
}
fn sample_u8(v: f32) -> u32 { return u32(round(clamp(v, 0.0, 255.0))); }
fn pack_word(v: vec4<f32>) -> u32 { return sample_u8(v.x) | (sample_u8(v.y)<<8u) | (sample_u8(v.z)<<16u) | (sample_u8(v.w)<<24u); }
@compute @workgroup_size(16, 8)
fn pack_nv12(@builtin(global_invocation_id) id: vec3<u32>) {
    let dim = textureDimensions(source, 0);
    let stride = (dim.x + 3u)/4u;
    if (id.x >= stride || id.y >= dim.y/2u) { return; }
    let x = id.x*4u; let y = id.y*2u;
    let a = yuv(vec2<u32>(x,y)); let b = yuv(vec2<u32>(min(x+1u,dim.x-1u),y));
    let c = yuv(vec2<u32>(min(x+2u,dim.x-1u),y)); let d = yuv(vec2<u32>(min(x+3u,dim.x-1u),y));
    let e = yuv(vec2<u32>(x,y+1u)); let f = yuv(vec2<u32>(min(x+1u,dim.x-1u),y+1u));
    let g = yuv(vec2<u32>(min(x+2u,dim.x-1u),y+1u)); let h = yuv(vec2<u32>(min(x+3u,dim.x-1u),y+1u));
    output_words[y*stride+id.x] = pack_word(vec4<f32>(a.x,b.x,c.x,d.x));
    output_words[(y+1u)*stride+id.x] = pack_word(vec4<f32>(e.x,f.x,g.x,h.x));
    let uv0 = (a.yz+b.yz+e.yz+f.yz)*0.25;
    let uv1 = (c.yz+d.yz+g.yz+h.yz)*0.25;
    output_words[(dim.y+id.y)*stride+id.x] = pack_word(vec4<f32>(uv0,uv1));
}
