// Read-only projection of the configured cell ABI. 12 words per slot.
const CELL_STRIDE_WORDS: u32 = 98u;
const CELL_ACTION_OFFSET: u32 = 93u;
@group(0) @binding(0) var<storage,read> cell_words: array<u32>;
@group(0) @binding(1) var<storage,read_write> live_words: array<u32>;
@compute @workgroup_size(64)
fn pack_live(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id=gid.x;
    if id>=arrayLength(&live_words)/12u {return;}
    let a=id*CELL_STRIDE_WORDS;let b=id*12u;
    live_words[b]=cell_words[a+5u]; // alive
    live_words[b+1u]=cell_words[a+7u]; // birth
    live_words[b+2u]=cell_words[a+6u]; // founder
    for(var k=0u;k<4u;k++){live_words[b+3u+k]=cell_words[a+k];} // xy, velocity
    live_words[b+7u]=cell_words[a+4u]; // energy
    live_words[b+8u]=cell_words[a+9u]; // age
    live_words[b+9u]=cell_words[a+8u]; // generation
    live_words[b+10u]=cell_words[a+CELL_ACTION_OFFSET];
    live_words[b+11u]=0u;
}
