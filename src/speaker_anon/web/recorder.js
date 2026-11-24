// Capture into PCM so every supported browser submits a real WAV, not WebM renamed as WAV.
function wav(chunks, count, rate) {
  const bytes = new ArrayBuffer(44 + count * 2), v = new DataView(bytes);
  function tag(at, s) { [...s].forEach((c,i) => v.setUint8(at+i,c.charCodeAt(0))); }
  tag(0,'RIFF'); v.setUint32(4,36+count*2,true); tag(8,'WAVE'); tag(12,'fmt ');
  v.setUint32(16,16,true); v.setUint16(20,1,true); v.setUint16(22,1,true);
  v.setUint32(24,rate,true); v.setUint32(28,rate*2,true); v.setUint16(32,2,true);
  v.setUint16(34,16,true); tag(36,'data'); v.setUint32(40,count*2,true);
  let pos=44;
  for (const chunk of chunks) for (const x of chunk) {
    v.setInt16(pos,Math.round(Math.max(-1,Math.min(1,x))*(x<0?32768:32767)),true); pos+=2;
  }
  return new File([bytes], 'voice-recording.wav', {type:'audio/wav'});
}
export function recordClip() {
  const dialog=document.querySelector('#recorder');
  if (dialog.open) return Promise.resolve(null);
  return new Promise(resolve => {
    const status=dialog.querySelector('#rec-status'), timer=dialog.querySelector('#rec-time'),
          stop=dialog.querySelector('#rec-stop'), cancel=dialog.querySelector('#rec-cancel');
    let stream, ctx, source, node, done=false, count=0, chunks=[];
    function release() {
      if (node) { node.port.onmessage=null; node.disconnect(); }
      source?.disconnect();
      stream?.getTracks().forEach(t=>t.stop());
      if (ctx && ctx.state!=='closed') ctx.close().catch(()=>{});
    }
    function finish(file=null) {
      if (done) return;
      done=true; release(); chunks=[];
      window.removeEventListener('pagehide',abort); window.removeEventListener('popstate',abort);
      document.removeEventListener('visibilitychange',hidden);
      dialog.oncancel=null; stop.onclick=null; cancel.onclick=null;
      dialog.close(); resolve(file);
    }
    const abort=()=>finish(), hidden=()=>{if(document.hidden) abort();};
    function fail(message) { if (done) return; release(); status.textContent=message; stop.disabled=true; cancel.textContent='Close'; }
    stop.disabled=true; cancel.textContent='Cancel'; timer.textContent='';
    status.textContent='Allow microphone access to start recording.';
    dialog.showModal(); cancel.onclick=abort; dialog.oncancel=e=>{e.preventDefault();abort();};
    window.addEventListener('pagehide',abort); window.addEventListener('popstate',abort);
    document.addEventListener('visibilitychange',hidden);
    (async()=>{
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return fail('Microphone access requires HTTPS or localhost and a supported browser. You can still choose a WAV or FLAC file.');
      ctx=new AudioContext();
      const resumed=ctx.resume(); resumed.catch(()=>{});
      stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}});
      if (done) {stream.getTracks().forEach(t=>t.stop());return;}
      await resumed;
      if (done) return;
      await ctx.audioWorklet.addModule('/static/pcm-capture.js');
      if (done) return;
      const rate=ctx.sampleRate;
      node=new AudioWorkletNode(ctx,'pcm-capture',{channelCount:1,channelCountMode:'explicit'});
      source=ctx.createMediaStreamSource(stream);
      const save=()=>finish(wav(chunks,count,rate));
      stop.onclick=save;
      stream.getAudioTracks()[0].onended=()=>fail('The microphone disconnected. Close this window and try again.');
      node.port.onmessage=({data})=>{
        if(done) return;
        const block=data.subarray(0,Math.min(data.length,20*rate-count));
        chunks.push(block); count+=block.length;
        timer.textContent=Math.floor(count/rate)+' / 20 seconds';
        stop.disabled=count<3*rate;
        if(count===20*rate) save();
      };
      source.connect(node); node.connect(ctx.destination); // Worklet emits silence, no microphone feedback.
      status.textContent='Recording… Speak for at least 3 seconds. Stops automatically at 20.';
    })().catch(e=>fail(e.name==='NotAllowedError'?'Microphone permission was denied. Allow access in your browser or choose a file.': 'Could not start the microphone. Check your input device or choose a file.'));
  });
}
