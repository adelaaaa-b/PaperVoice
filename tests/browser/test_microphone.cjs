// Opt-in browser check: run against a local PaperVoice instance. Uses the sample WAV, never the real microphone.
const { chromium }=require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const assert=require('node:assert/strict'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({channel:'chrome',args:['--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+path.resolve('src/speaker_anon/web/audio/sample.wav')]});
 try {
  const page=await browser.newPage({viewport:{width:390,height:844}});
  const errors=[],posts=[];page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()==='POST') posts.push(r.url());});
  await page.goto(process.env.STUDIO_URL || 'http://127.0.0.1:8000');
  await page.locator('#dropzone [data-record]').click();
  await page.waitForFunction(()=>!document.querySelector('#rec-stop').disabled);
  await page.locator('#rec-stop').click();
  await page.waitForFunction(()=>location.pathname==='/' && document.querySelector('#file-name').textContent==='voice-recording.wav');
  assert.equal(posts.length,0);assert.equal(await page.locator('#generate').isEnabled(),true);
  const during=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);assert.equal(during,false);
  if(process.env.TEST_MIC_GENERATE==='1'){
    const upload=page.waitForResponse(r=>r.request().method()==='POST' && r.url().endsWith('/workspaces'));
    await page.locator('#generate').click();const response=await upload;assert.ok(response.ok(),await response.text());
    await page.locator('#download-take').waitFor({state:'visible',timeout:180000});
    await page.waitForFunction(()=>!document.querySelector('#download-take').disabled);
  }
  const studio=new URL('/studio',page.url()).href;
  const fresh=await browser.newPage();await fresh.goto(studio);
  fresh.on('pageerror',e=>errors.push(e.message));
  await fresh.locator('#studio-page #dropzone [data-record]').click();await fresh.locator('#rec-cancel').click();
  assert.equal(await fresh.locator('#recorder').isVisible(),false);
  await fresh.locator('#dropzone [data-record]').click(); // wait for the full-length automatic cutoff
  await fresh.locator('#source-panel [data-record]').waitFor({timeout:35000});
  assert.match(await fresh.locator('#file-meta').innerText(),/20.0 seconds/);
  await fresh.evaluate(()=>{navigator.mediaDevices.getUserMedia=()=>Promise.reject(new DOMException('blocked','NotAllowedError'));});
  await fresh.locator('#source-panel [data-record]').click();
  await fresh.getByText(/Microphone permission was denied/).waitFor();
  await fresh.locator('#rec-cancel').click();
  assert.equal(await fresh.locator('#file-name').textContent(),'voice-recording.wav');
  assert.deepEqual(errors,[]); console.log('Microphone: Home recording, WAV preview, upload deferred, mobile width, cancel and browser errors checked; generation='+process.env.TEST_MIC_GENERATE);
 } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
