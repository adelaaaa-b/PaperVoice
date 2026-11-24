// State/transport tests with isolated DOM and media substitutes; not browser evidence.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),crypto=require('node:crypto');
class Element{
 constructor(){this.listeners={};this.attrs={};this.dataset={};this.children=[];this.classList={toggle(){},add(){},remove(){}};this.disabled=false;this.hidden=false;this.value='';}
 addEventListener(n,fn){(this.listeners[n]??=[]).push(fn);} append(...e){this.children.push(...e);} replaceChildren(...e){this.children=e;}
 setAttribute(k,v){this.attrs[k]=v;} querySelector(){return new Element();} focus(){} scrollIntoView(){} showModal(){} close(){} click(){}
}
class Media extends Element{constructor(){super();this.currentTime=0;this.paused=true;this.ended=false;}emit(k){for(const f of this.listeners[k]||[])f({type:k});}pause(){this.paused=true;this.emit("pause");} async play(){if(this.reject)throw Error("media");this.paused=false;this.ended=false;this.emit("playing");}}
class Player{constructor(){this.audio=new Media();}clear(){}setSources(){}static peaks(){return [[-.1,.1]];}}
const elements=new Map(),get=s=>{if(!elements.has(s))elements.set(s,new Element());return elements.get(s);};
const persisted=new Map(),tabPersisted=new Map(),calls=[],workspaces=new Map(),requests=new Map();let dropUpload=false,dropJob=false,dropDelete=false,sampleResponse;
const boot={model_version:'v1',service_state:'ready',sample:{original_url:'/sample',anonymous_url:'/preview'},capabilities:{max_bytes:10485760,min_duration_seconds:3,max_duration_seconds:20},voices:['01','02','03'].map(n=>({id:'voice-'+n,name:'Voice '+n,enabled:true,preview_available:true}))};
const response=(data,status=200)=>({ok:status<400,status,json:async()=>structuredClone(data)});
async function server(url,opts={}){
 if(url==='/sample')return sampleResponse;
 const route=url.replace('/api/v2',''),method=opts.method||'GET';calls.push({route,method});
 if(route==='/bootstrap')return response(boot);
 if(route==='/workspaces'&&method==='GET')return response({workspaces:[...workspaces.values()]});
 if(route.startsWith('/requests/'))return requests.has(route.slice(10))?response(requests.get(route.slice(10))):response({error:{code:'REQUEST_NOT_FOUND'}},404);
 if(route==='/workspaces'&&method==='POST'){
  const rid=opts.body.get('upload_request_id'),w={id:'w'+workspaces.size,revision:1,lifecycle:'active',source:{id:'s',original_filename:'file.wav'},takes:[],active_job:null,expires_at:Date.now()/1000+3600};
  workspaces.set(w.id,w);requests.set(rid,{workspace:w,kind:'upload'});if(dropUpload){dropUpload=false;throw new TypeError('lost response');}return response(w);
 }
 if(route.endsWith('/jobs')&&method==='POST'){
  const body=JSON.parse(opts.body),wid=route.split('/')[2],w=workspaces.get(wid);w.revision++;w.active_job={id:'j'+requests.size,voice_id:body.voice_id,status:'queued'};w.last_job=w.active_job;
  requests.set(body.job_request_id,{workspace:w,job_id:w.active_job.id,kind:'job'});if(dropJob){dropJob=false;throw new TypeError('lost response');}return response(w);
 }
 if(route.startsWith('/workspaces/')&&method==='GET')return response(workspaces.get(route.split('/')[2]));
 if(route.startsWith('/workspaces/')&&method==='DELETE'){const w=workspaces.get(route.split('/')[2]);w.lifecycle='deleted';w.revision+=100;w.active_job=null;w.takes=[];if(dropDelete){dropDelete=false;throw new TypeError('lost deletion response');}return response(w);}
 throw Error('Unexpected request '+method+' '+route);
}
const context=vm.createContext({Player,stopAudio(){},bindExclusive:a=>a,console,crypto,URL:{createObjectURL:f=>'blob:'+f.name,revokeObjectURL(){}},
 document:{querySelector:get,querySelectorAll:()=>[],createElement:()=>new Element(),addEventListener(){},activeElement:null},window:{addEventListener(){}},
 location:{href:'http://localhost/studio',pathname:'/studio'},history:{pushState(){},replaceState(){},back(){}},requestAnimationFrame(){},Audio:Media,
 AudioContext:class{async decodeAudioData(x){if(x.unsupported)throw Error('unsupported');return x.wait?await x.wait:{duration:x.duration,getChannelData:()=>[.1]};}async close(){}},
 File:class{constructor(parts,name){this.name=name;this.size=100;}async arrayBuffer(){return {duration:4};}},
 localStorage:{getItem:k=>persisted.get(k)||null,setItem:(k,v)=>persisted.set(k,v),removeItem:k=>persisted.delete(k)},
 sessionStorage:{getItem:k=>tabPersisted.get(k)||null,setItem:(k,v)=>tabPersisted.set(k,v),removeItem:k=>tabPersisted.delete(k)},
 fetch:server,AbortSignal:{timeout:()=>null},setTimeout:()=>1,clearTimeout(){},FormData:class extends Map{append(k,v){this.set(k,v);}},Date,structuredClone});
let source=fs.readFileSync('src/speaker_anon/web/product.js','utf8').replace(/^import[^\n]*\n/,'').replace(/initialize\(\);\s*$/,'');
vm.runInContext(source,context);const run=s=>vm.runInContext(s,context);run('var actualMountVoices=mountVoices;render=()=>{};mountVoices=()=>{};showRoute=()=>{};navigate=()=>{};');context.fixtureBoot=boot;run('S.boot=fixtureBoot;');
const file=(name='valid.wav',duration=4,size=100,extra={})=>({name,size,arrayBuffer:async()=>({duration,...extra})});
async function select(f){context.fixtureFile=f;await run('selectFile(fixtureFile)');}
const checks=[];function check(name,f){f();checks.push(name);}
(async()=>{
 await select(file());const original=run('S.file');await select(undefined);
 check('Cancel retains draft',()=>assert.equal(run('S.file'),original));
 for(const f of [file('wrong.mp3'),file('empty.wav',4,0),file('large.wav',4,10485761),file('short.wav',2.99),file('long.wav',20.01)]){
  await select(f);check('Invalid replacement preserves valid input: '+f.name,()=>assert.equal(run('S.file'),original));
 }
 for(const [n,d,z]of [['3s.wav',3,100],['20s.flac',20,10485760]]){await select(file(n,d,z));check('Inclusive boundary: '+n,()=>assert.equal(run('S.file.name'),n));}
 await select(file('unsupported.flac',4,100,{unsupported:true}));check('Unsupported browser decoder defers server validation',()=>assert.equal(run('S.meta.duration_seconds'),undefined));
 let release;const slow=select(file('old.wav',4,100,{wait:new Promise(r=>release=r)}));await select(file('new.wav'));release({duration:4});await slow;
 check('Late decoding cannot replace newer selection',()=>assert.equal(run('S.file.name'),'new.wav'));
 let resolveSample;sampleResponse=new Promise(r=>resolveSample=r);const pending=run('sample()');await select(file('latest.wav'));resolveSample({ok:true,blob:async()=>({})});await pending;
 check('Late sample cannot replace newer selection',()=>assert.equal(run('S.file.name'),'latest.wav'));
 let prevented=false;const previousFile=run('S.file');for(const handler of get('#dropzone').listeners.drop)await handler({dataTransfer:{files:[file('one.wav'),file('two.wav')]},preventDefault(){prevented=true;}});
 check('Multiple-file drop is rejected without replacing input or browser navigation',()=>{assert.equal(run('S.file'),previousFile);assert.equal(prevented,true);});
 check('Local selection never posts audio',()=>assert.equal(calls.filter(c=>c.method==='POST').length,0));
 dropUpload=true;await run('submit()');check('Lost upload response preserves reconciliation intent',()=>assert.ok(run('S.unknown&&S.intent.uploadId')));
 await run('continueSubmission()');check('Upload response loss reconciles without re-upload',()=>assert.equal(calls.filter(c=>c.method==='POST'&&c.route==='/workspaces').length,1));
 check('Exactly one accepted job after upload recovery',()=>assert.equal(calls.filter(c=>c.route.endsWith('/jobs')).length,1));
 // A second local draft has a job response lost after server acceptance.
 workspaces.forEach(w=>{w.active_job=null;w.revision++;});run('S.workspaces.clear();S.wid=null;');await select(file('second.wav'));dropJob=true;await run('submit()');
 const before=calls.filter(c=>c.route.endsWith('/jobs')).length;
 persisted.delete('pv4-intent');
 check('Another tab cannot erase this tab pending intent',()=>assert.ok(run('storage.get("intent").jobId')));
 check('Lost job response stores original request ID',()=>assert.ok(JSON.parse(tabPersisted.get('pv4-intent')).jobId));
 // Simulate a page refresh: only durable IDs remain; initialize must read intent before refresh saves state.
 run('S.intent=null;S.workspaces.clear();S.wid=null;S.file=null;S.unknown=false;');await run('initialize()');
 check('Refresh recovers accepted job without duplicate submission',()=>assert.equal(calls.filter(c=>c.route.endsWith('/jobs')).length,before));
 check('Refresh clears pending intent after successful reconciliation',()=>assert.equal(run('S.intent'),null));
 const current=run('S.wid');context.fixtureWorkspace={...workspaces.get(current),revision:20,active_job:null,takes:[{id:'take',voice_id:'voice-02',model_version:'v1'}]};run('merge(fixtureWorkspace);S.voice="voice-02";');
 const jobs=calls.length;await run('submit()');check('Existing take selection makes no HTTP request',()=>assert.equal(calls.length,jobs));
 check('Existing take becomes current result',()=>assert.equal(run('S.take'),'take'));
 context.fixtureWorkspace={...workspaces.get(current),revision:2};run('merge(fixtureWorkspace)');check('Out-of-order response cannot overwrite newer workspace',()=>assert.equal(run('w().revision'),20));
 dropDelete=true;context.deleteWid=current;run('confirmDelete(deleteWid)');await run('performDelete()');
 check('Lost deletion response does not claim success',()=>assert.equal(run('S.overlay'),'delete-unknown'));
 check('Deletion intent survives refresh',()=>assert.equal(JSON.parse(tabPersisted.get('pv4-delete-intent')),current));
 await run('recoverDeletion()');
 check('Deletion recovery queries without deleting twice',()=>assert.equal(calls.filter(x=>x.method==='DELETE').length,1));
 check('Recovered deletion revokes local workspace',()=>assert.equal(run('w().lifecycle'),'deleted'));
 run('S.voice="voice-01";actualMountVoices();var preview=previews.get("voice-02");');
 const previewCard=get('#voices').children[1],previewButton=previewCard.children[1],previewClick=previewButton.listeners.click[0];
 await previewClick();run('preview.currentTime=3.2');await previewClick();await previewClick();
 assert.equal(run('preview.currentTime'),3.2);assert.equal(run('S.voice'),'voice-01');assert.equal(previewButton.attrs['aria-pressed'],'true');
 run('preview.pause();preview.ended=true');await previewClick();assert.equal(run('preview.currentTime'),0);
 run('preview.pause();preview.reject=true');await previewClick();
 check('Preset preview pause/resume/end/error stays local and preserves selected voice',()=>{assert.equal(previewCard.children[3].hidden,false);assert.equal(previewButton.attrs['aria-pressed'],'false');assert.equal(run('S.voice'),'voice-01');});
 fs.mkdirSync('reports/delivery-check',{recursive:true});
 fs.writeFileSync('reports/delivery-check/frontend-state.json',JSON.stringify({evidence:'isolated DOM/media/transport substitutes',passed:checks.length,checks},null,2)+'\n');console.log(checks.length+' checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
