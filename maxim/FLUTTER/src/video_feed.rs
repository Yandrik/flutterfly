//! Exact-tick recording is separate from the latest-only live stream. No physics writes.
use super::*;

pub(super) fn horizon(start:u32, every:u32, frames:u32)->Option<u32>{
    start.checked_add(frames.checked_sub(1)?.checked_mul(every)?)
        .filter(|&t|t<=2_147_483_647)
}
pub(super) fn due(start:u32,tick:u32,every:u32)->bool{
    every!=0 && tick>=start && (tick-start)%every==0
}

/// The manager only supplies a random hex identifier, never an arbitrary path.
/// Service on a committed boundary, including the paused control loop.
pub(super) fn checkpoint_request(o:&Opt,worlds:&[World],tick:u32,adapter:&str,mask:u32){
    let request=o.out.join("checkpoint.request");
    let Ok(id)=fs::read_to_string(&request) else{return;};
    let id=id.trim();
    if fs::remove_file(&request).is_err(){return;}
    if id.len()!=32 || !id.bytes().all(|b|b.is_ascii_hexdigit()){return;}
    let path=o.out.join(format!("capture-{id}.flcp"));
    let done=o.out.join(format!("capture-{id}.done"));
    let temp=o.out.join(format!("capture-{id}.ack.tmp"));
    let result=if worlds.len()!=1 || mask!=ALL_RUNTIME_FIELDS {
        Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,"Capture requires one world with all runtime fields enabled"))
    }else{checkpoint::save(&path,o,&worlds[0],tick,adapter)};
    let ack=match result{Ok(())=>serde_json::json!({"tick":tick}),Err(e)=>{let _=fs::remove_file(&path);serde_json::json!({"error":e.to_string()})}};
    if fs::write(&temp,ack.to_string()).is_ok(){let _=fs::rename(&temp,&done);}
}

pub(super) fn send<'a>(worlds:&'a [World],o:&Opt,tick:u32,fields:&mut field_view::Stream<'a>,stream:&mut Option<TcpStream>)->std::io::Result<()> {
    let live=live_frame(worlds,o,tick);
    // FLR1: one ordered sample containing matching-tick FLV and optional FLF.
    let projected=fields.video_packet(worlds,o,tick,o.video_fields);
    let mut packet=Vec::with_capacity(8+live.len()+projected.len());
    packet.extend_from_slice(b"FLR1");
    packet.extend_from_slice(&(live.len() as u32).to_le_bytes());
    packet.extend_from_slice(&live);packet.extend_from_slice(&projected);
    // Kind 4 is FLF1 in this version. Kind 5 is reserved for video.
    publish(stream,5,&packet)
}
#[cfg(test)]
#[test]
fn exact_video_ticks(){
    for (start,every,frames) in [(0,1,600),(73,4,91),(9000,256,1),(24,17,3)] {
        let end=horizon(start,every,frames).unwrap();
        let actual:Vec<_>=(start..=end).filter(|&t|due(start,t,every)).collect();
        assert_eq!(actual,(0..frames).map(|k|start+k*every).collect::<Vec<_>>());
    }
    assert!(horizon(2_147_483_647,1,2).is_none());
}
