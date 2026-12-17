//! Latest-only, owned-image transfer. The simulation never waits on image socket writes.
//! This is CPU staging, not GPU surface interoperability. The manager accepts FLN3 unchanged.
use crate::native::{NativeFrame,recycle_image};
use std::{env, io::{self, Write}, net::TcpStream, sync::{Arc, Condvar, Mutex}, thread::{self, JoinHandle}, time::{Duration,Instant}};

/// Independent admission clocks. No catch-up bursts or accumulated frame debt.
#[derive(Clone,Default)]
pub(super) struct Cadence { last:Option<Instant>, control:Option<u64>, pub tick:Option<u32> }
impl Cadence {
    fn period(fps:u32)->Duration { Duration::from_secs_f64(1.0/fps.max(1) as f64) }
    pub fn due(&self,now:Instant,fps:u32)->bool { self.last.map_or(true,|t| now.saturating_duration_since(t)>=Self::period(fps)) }
    pub fn changed(&self,control:u64,tick:u32)->bool {
        self.dirty(control) || self.tick != Some(tick)
    }
    pub fn remaining(&self,now:Instant,fps:u32)->Duration {
        self.last.map_or(Duration::ZERO,|at|(at+Self::period(fps)).saturating_duration_since(now))
    }
    pub fn heartbeat(&self,now:Instant)->bool { self.last.map_or(true,|t|now.saturating_duration_since(t)>=Duration::from_secs(1)) }
    pub fn dirty(&self,control:u64)->bool { self.control!=Some(control) }
    pub fn invalidate_control(&mut self){self.control=None;}
    pub fn mark(&mut self,now:Instant,fps:u32,control:u64,tick:u32,forced:bool){
        let period=Self::period(fps);let scheduled=self.last.map(|t|t+period).unwrap_or(now);
        self.last=Some(if forced || scheduled>now || now.saturating_duration_since(scheduled)>=period {now}else{scheduled});
        self.control=Some(control);self.tick=Some(tick);
    }
}
#[cfg(test)]
#[test]
fn cadence_retries_without_bursts(){
    let t=Instant::now();let mut a=Cadence::default();let mut b=Cadence::default();
    assert!(a.due(t,60));assert!(b.due(t,60));a.mark(t,60,1,1,false);
    assert!(!a.due(t+Duration::from_millis(10),60));assert!(b.due(t,60));
    let late=t+Duration::from_millis(100);assert!(a.due(late,60));a.mark(late,60,2,4,false);
    assert!(!a.due(late,60));assert!(!a.dirty(2));assert!(a.dirty(3));assert_eq!(a.tick,Some(4));
    assert!(!a.changed(2,4));
    assert!(a.changed(2,5) && a.changed(3,4));
    assert_eq!(a.remaining(late,60),Cadence::period(60));
    assert!(a.remaining(late+Duration::from_millis(17),60).is_zero());
    a.invalidate_control();assert!(a.dirty(2));
}

pub(super) fn write_frame(stream: &mut TcpStream, frame: &NativeFrame, world: usize) -> io::Result<u64> {
    let size = u32::try_from(58 + frame.rgba.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "native frame too large"))?;
    let mut h = [0u8; 63];
    h[0] = 6; h[1..5].copy_from_slice(&size.to_le_bytes()); h[5..9].copy_from_slice(b"FLN3");
    h[9..13].copy_from_slice(&frame.sequence.to_le_bytes());
    h[13..17].copy_from_slice(&frame.tick.to_le_bytes());
    h[17..21].copy_from_slice(&frame.committed_tick.to_le_bytes());
    h[21..23].copy_from_slice(&(frame.width as u16).to_le_bytes());
    h[23..25].copy_from_slice(&(frame.height as u16).to_le_bytes());
    h[25]=frame.format_code; h[26]=frame.quality;
    h[27..31].copy_from_slice(&frame.render_ms.unwrap_or(f32::NAN).to_le_bytes());
    h[31..35].copy_from_slice(&frame.host_submit_ms.to_le_bytes());
    h[35..39].copy_from_slice(&frame.readback_ms.to_le_bytes());
    h[39..43].copy_from_slice(&frame.encode_ms.to_le_bytes());
    h[43..47].copy_from_slice(&frame.dropped.to_le_bytes());
    h[47..51].copy_from_slice(&(world as u32).to_le_bytes());
    for (i,v) in [frame.camera.cx,frame.camera.cy,frame.camera.zoom].into_iter().enumerate(){
        h[51+4*i..55+4*i].copy_from_slice(&v.to_le_bytes());
    }
    stream.write_all(&h)?; stream.write_all(&frame.rgba)?;
    Ok(u64::from(size)+5)
}

struct State {
    slots: [Option<NativeFrame>;3],
    dropped: [u32;3],
    closing: bool,
    failed: bool,
}
#[derive(Default)]
pub(super) struct Stats { pub bytes:u64, pub frames:u64, pub dropped:u64 }
pub(super) struct Publisher {
    shared: Arc<(Mutex<State>,Condvar)>,
    worker: Option<JoinHandle<Stats>>,
}
impl Publisher {
    pub fn connect() -> Option<Self> {
        let port = env::var("FLUTTER_NATIVE_STREAM_PORT").ok()?.parse::<u16>().ok()?;
        let token = env::var("FLUTTER_STREAM_TOKEN").ok()?;
        let mut stream = TcpStream::connect_timeout(&std::net::SocketAddr::from(([127,0,0,1],port)),Duration::from_secs(1)).ok()?;
        stream.set_nodelay(true).ok()?; stream.set_write_timeout(Some(Duration::from_secs(1))).ok()?;
        stream.write_all(token.as_bytes()).ok()?;
        let shared=Arc::new((Mutex::new(State{slots:[None,None,None],dropped:[0;3],closing:false,failed:false}),Condvar::new()));
        let task=shared.clone();
        let worker=thread::spawn(move || {
            let (lock,cv)=&*task; let mut cursor=0; let mut stats=Stats::default();
            loop {
                let (world,frame)={
                    let mut s=lock.lock().expect("native transfer lock");
                    while !s.closing && s.slots.iter().all(Option::is_none) {s=cv.wait(s).expect("native transfer wait");}
                    let Some(i)=(0..3).map(|i|(cursor+i)%3).find(|&i|s.slots[i].is_some()) else {break};
                    cursor=(i+1)%3;
                    (i,s.slots[i].take().unwrap())
                };
                match write_frame(&mut stream,&frame,world) {
                    Ok(bytes)=>{stats.bytes+=bytes;stats.frames+=1;recycle_image(frame);},
                    Err(e)=>{
                        eprintln!("Native transfer stopped; falling back to primary socket: {e}");
                        let mut s=lock.lock().expect("native transfer lock"); s.failed=true;
                        s.dropped[world]=s.dropped[world].saturating_add(1);
                        for i in 0..3 {if s.slots[i].take().is_some(){s.dropped[i]=s.dropped[i].saturating_add(1);}}
                        break;
                    }
                }
            }
            stats.dropped=lock.lock().expect("native transfer lock").dropped.iter().map(|&n|u64::from(n)).sum();
            stats
        });
        Some(Self{shared,worker:Some(worker)})
    }
    pub fn enqueue(&self,world:usize,mut frame:NativeFrame)->Result<(),NativeFrame>{
        let (lock,cv)=&*self.shared;
        let mut s=lock.lock().expect("native transfer lock");
        if s.closing || s.failed {frame.dropped=frame.dropped.saturating_add(s.dropped[world]);return Err(frame);}
        if s.slots[world].is_some(){s.dropped[world]=s.dropped[world].saturating_add(1);}
        frame.dropped=frame.dropped.saturating_add(s.dropped[world]);
        // Drop replaced allocation outside the lock, keeping simulation admission short.
        let old=s.slots[world].replace(frame); cv.notify_one(); drop(s); if let Some(old)=old {recycle_image(old);} Ok(())
    }
    pub fn finish(&mut self)->Stats{
        let (lock,cv)=&*self.shared;
        {let mut s=lock.lock().expect("native transfer lock");s.closing=true;cv.notify_one();}
        self.worker.take().map(|worker|worker.join().unwrap_or_default()).unwrap_or_default()
    }
}
impl Drop for Publisher {fn drop(&mut self){let _=self.finish();}}

pub(super) fn publish(primary:&mut Option<TcpStream>,publisher:Option<&Publisher>,frame:NativeFrame,world:usize)->(u64,u64){
    let frame=if let Some(p)=publisher {match p.enqueue(world,frame){Ok(())=>return (0,0),Err(frame)=>frame}}else{frame};
    let bytes=if let Some(s)=primary {write_frame(s,&frame,world).expect("publish native frame")}else{0};
    recycle_image(frame);
    (bytes,if primary.is_some(){1}else{0})
}
