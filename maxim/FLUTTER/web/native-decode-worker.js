/* One decoder per worker/epoch. No raw pixel conversion or unbounded frame queue. */
'use strict';
let decoder=null;
const fail=e=>postMessage({kind:'error',message:e?.message||String(e)});
self.onmessage=async({data:m})=>{
  try {
    if(m.kind==='configure') {
      if(decoder)throw Error('Decoder already configured');
      decoder=new VideoDecoder({output:frame=>{
        try {postMessage({kind:'frame',frame,readyAt:performance.timeOrigin+performance.now()},[frame]);}
        catch(e){frame.close();fail(e);}
      },error:fail});
      decoder.configure(m.config);
    } else if(m.kind==='decode') {
      if(!decoder || decoder.state!=='configured')throw Error('Decoder not configured');
      decoder.decode(new EncodedVideoChunk({type:m.key?'key':'delta',timestamp:m.timestamp,data:m.bytes}));
    } else if(m.kind==='flush') {
      await decoder.flush();postMessage({kind:'flushed',id:m.id});
    }
  } catch(e){fail(e);}
};
