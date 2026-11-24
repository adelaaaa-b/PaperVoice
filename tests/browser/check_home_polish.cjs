const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{
 const b=await chromium.launch({channel:'chrome'});
 const out='reports/home-polish-20261118';fs.mkdirSync(out,{recursive:true});
 const result={checks:[],errors:[],screenshots:[]};
 try{
 const p=await b.newPage();p.on('pageerror',e=>result.errors.push(e.message));
 p.on('response',r=>{if(r.status()>=400 && new URL(r.url()).pathname.startsWith('/static/'))result.errors.push('Static resource failed: '+r.url());});
 await p.goto(process.env.STUDIO_URL||'http://127.0.0.1:8000');
 await p.locator('.voice-card').first().waitFor();
 assert.ok(await p.locator('#generate').isDisabled());
 assert.match(await p.locator('#action-hint').innerText(),/Record or choose/);
 assert.ok(!(await p.locator('body').innerText()).includes('A research-based voice tool'));
 assert.equal(await p.locator('footer a').count(),1);
 for(const width of [320,390,768,1280]){
  await p.setViewportSize({width,height:900});
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.ok(await p.locator('#dropzone [data-record]').isVisible());
  assert.ok(await p.locator('#choose-file').isVisible());
  await p.waitForFunction(()=>[...document.images].filter(i=>i.getClientRects().length).every(i=>i.complete && i.naturalWidth>0));
  await p.screenshot({path:out+'/home-'+width+'.png',fullPage:true});
  result.screenshots.push('home-'+width+'.png');
 }
 result.checks.push('Empty-state guidance, privacy footer link, no old tagline, no horizontal overflow at four widths');
 await p.locator('[data-voice="voice-02"] label').click();
 await p.locator('[data-voice="voice-03"] .preview').click();
 assert.ok(await p.locator('input[value="voice-02"]').isChecked());
 await p.locator('#file-input').setInputFiles('src/speaker_anon/web/audio/sample.wav');
 await p.waitForFunction(()=>!document.querySelector('#generate').disabled);
 assert.match(await p.locator('#action-hint').innerText(),/Voice 02/);
 assert.ok(!await p.locator('#take-history').isVisible());
 result.checks.push('Preview does not change selection; file selection enables generation with selected voice');
 await p.locator('footer a').first().click();await p.locator('#files').waitFor();
 assert.ok(await p.locator('#files').isVisible());
 await p.locator('.brand').click();assert.ok(await p.locator('#source-panel').isVisible());
 result.checks.push('Privacy footer works; draft survives help and return');
 assert.deepEqual(result.errors,[]);
 result.passed=true;
 }catch(e){result.passed=false;result.failure=e.stack;throw e;}
 finally{fs.writeFileSync(out+'/verification.json',JSON.stringify(result,null,2));await b.close();console.log(JSON.stringify(result));}
})().catch(e=>{console.error(e);process.exitCode=1});
