// Read-only projection of the configured cell ABI. Word 11 remains reserved in FLV so that
// legacy observations and the live projection validator keep their established layout.
const LIVE_WORDS: u32 = 20u;
const ID_OFFSET: u32 = 12u;
const CELL_STRIDE_WORDS: u32 = 98u;
const CELL_ACTION_OFFSET: u32 = 93u;
@group(0) @binding(0) var<storage,read> cell_words: array<u32>;
@group(0) @binding(1) var<storage,read_write> live_words: array<u32>;
@compute @workgroup_size(64)
fn pack_live(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id=gid.x;
    if id>=arrayLength(&live_words)/LIVE_WORDS {return;}
    let a=id*CELL_STRIDE_WORDS;let b=id*LIVE_WORDS;
    live_words[b]=cell_words[a+5u]; // alive
    live_words[b+1u]=cell_words[a+7u]; // birth
    live_words[b+2u]=cell_words[a+6u]; // founder
    for(var k=0u;k<4u;k++){live_words[b+3u+k]=cell_words[a+k];} // xy, velocity
    live_words[b+7u]=cell_words[a+4u]; // energy
    live_words[b+8u]=cell_words[a+9u]; // age
    live_words[b+9u]=cell_words[a+8u]; // generation
    live_words[b+10u]=cell_words[a+CELL_ACTION_OFFSET];
    live_words[b+11u]=0u;
    for(var k=0u;k<8u;k++){live_words[b+12u+k]=cell_words[a+12u+k];}
    if LIVE_WORDS==24u {
        for(var k=0u;k<4u;k++){
            var word=0u;
            for(var lane=0u;lane<4u;lane++){
                let v=i32(clamp(bitcast<f32>(cell_words[a+ID_OFFSET+4u*k+lane]),-1.0,1.0)*127.0);
                word |= (bitcast<u32>(v)&255u) << (lane*8u);
            }
            live_words[b+20u+k]=word;
        }
    }
}
