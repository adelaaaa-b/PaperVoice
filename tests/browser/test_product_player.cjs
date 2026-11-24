// Actual Player module with deterministic media/DOM substitutes; real playback is checked separately.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.listeners={};this.attrs={};this.classList={toggle(){}};this.clientWidth=400;this.clientHeight=80;}
 append(...c){this.children.push(...c);}replaceChildren(...c){this.children=c;}setAttribute(k,v){this.attrs[k]=v;}removeAttribute(k){this[k]='';}
 addEventListener(k,fn,options){(this.listeners[k]??=[]).push({fn,once:options?.once});}removeEventListener(k,fn){this.listeners[k]=(this.listeners[k]||[]).filter(x=>x.fn!==fn);}
 emit(k){for(const item of [...(this.listeners[k]||[])]){if(item.once)this.removeEventListener(k,item.fn);item.fn({type:k});}}
 getContext(){return {scale(){},fillRect(){}};}
}
const durations={original:8.2,anonymous:6,short:3};
class Audio extends Element{
 constructor(){super();this.paused=true;this.currentTime=0;this.duration=NaN;this.volume=1;this.ended=false;}
 load(){this.duration=durations[this.src]??NaN;queueMicrotask(()=>this.emit('loadedmetadata'));}
 async play(){if(this.reject)throw Error('media failure');this.paused=false;this.emit('play');this.emit('playing');}
 pause(){this.paused=true;this.emit('pause');}
}
const context=vm.createContext({document:{createElement:t=>new Element(t)},Audio,ResizeObserver:class{observe(){}},devicePixelRatio:1,console,queueMicrotask});
vm.runInContext(fs.readFileSync('src/speaker_anon/web/player.js','utf8').replaceAll('export ',''),context);
const run=s=>vm.runInContext(s,context),tick=()=>new Promise(setImmediate);context.root=new Element();run('var p=new Player(root);var sources={original:{url:"original",peaks:[[0,.2]]},anonymous:{url:"anonymous",peaks:[[0,.4]]}};p.setSources(sources,"anonymous");');
const checks=[];function check(name,f){f();checks.push(name);}
(async()=>{
 await tick();check('Initial result is paused',()=>assert.equal(run('p.audio.paused'),true));
 run('p.seek.value="5";p.seek.oninput();p.changeMode("original");');await tick();
 check('A/B preserves five seconds and paused state',()=>{assert.equal(run('p.audio.currentTime'),5);assert.equal(run('p.audio.paused'),true);});
 await run('p.audio.play()');run('p.changeMode("anonymous")');await tick();
 check('A/B preserves playback when already playing',()=>{assert.equal(run('p.audio.currentTime'),5);assert.equal(run('p.audio.paused'),false);});
 run('p.sources.original={url:"short",peaks:[]};p.changeMode("original")');await tick();
 check('A/B clamps to shorter duration',()=>assert.equal(run('p.audio.currentTime'),3));
 run('var other=new Player(document.createElement("div"));other.setSources(sources,"original");');await tick();await run('other.audio.play()');
 check('Starting another player stops previous player',()=>assert.equal(run('p.audio.paused'),true));
 run('p.audio.currentTime=2;p.setSources(sources,"anonymous",2,false);');await tick();
 check('Take switching retains seconds but pauses',()=>{assert.equal(run('p.audio.currentTime'),2);assert.equal(run('p.audio.paused'),true);});
 run('var slider=p.root.children[0].children[2].children[2].children[0];slider.value="35";slider.oninput();');
 check('Volume control changes media volume',()=>assert.equal(run('p.audio.volume'),.35));
 run('p.audio.reject=true');await run('p.button.onclick()');
 check('Media failure exposes a local retry',()=>{assert.equal(run('p.feedback.hidden'),false);assert.equal(run('p.retry.hidden'),false);});
 run('p.audio.reject=false;p.retry.onclick();');await tick();
 check('Retry reloads audio without playing automatically',()=>{assert.equal(run('p.feedback.hidden'),true);assert.equal(run('p.audio.paused'),true);});
 run('p.audio.currentTime=6;p.audio.ended=true');await run('p.button.onclick()');
 check('Replay after ended starts from zero',()=>assert.equal(run('p.audio.currentTime'),0));
 fs.mkdirSync('reports/delivery-check',{recursive:true});
 fs.writeFileSync('reports/delivery-check/player-state.json',JSON.stringify({evidence:'isolated DOM/media substitutes',passed:checks.length,checks},null,2)+'\n');console.log(checks.length+' checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
