"""Real product smoke test using only the bundled public sample (no ASR/training).

Creates a separate anonymous session, generates all three presets, verifies each
download against its public preview, and deletes only this test's workspace.
Use --base-url on a deployed HTTPS instance for the same cloud acceptance.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import uuid
import numpy as np
import requests
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--report', default='reports/delivery-check/real-api.json')
    parser.add_argument('--allow-numeric-preview-parity', action='store_true',
                        help='For cross-platform inference, compare decoded samples to approved previews and report the difference.')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')
    session, other = requests.Session(), requests.Session()
    checks, results = [], []

    def get(path, client=session):
        response = client.get(base+path, timeout=30)
        response.raise_for_status()
        return response

    def verify(name, condition):
        assert condition, name
        checks.append(name)

    deadline = time.monotonic()+180
    while True:
        boot = get('/api/v2/bootstrap').json()
        if boot['service_state']=='ready': break
        if time.monotonic()>deadline: raise RuntimeError('Model did not become ready')
        time.sleep(2)
    get('/api/v2/bootstrap', other)
    verify('Separate session starts empty', not get('/api/v2/workspaces').json()['workspaces'])
    sample = get(boot['sample']['original_url']).content
    uid = uuid.uuid4().hex
    def upload():
        r = session.post(base+'/api/v2/workspaces', data={'upload_request_id':uid},
                         files={'file':('public-sample.wav',sample,'audio/wav')}, timeout=30)
        r.raise_for_status(); return r.json()
    workspace=upload();wid=workspace['id'];prefix='/api/v2/workspaces/'+wid
    expiry=workspace['expires_at']
    verify('Duplicate upload reuses source/workspace',upload()['id']==wid)
    verify('Upload reconciliation returns accepted workspace',get('/api/v2/requests/'+uid).json()['workspace']['id']==wid)
    verify('Other session cannot read workspace',other.get(base+prefix,timeout=30).status_code==404)
    verify('Other session cannot read source',other.get(base+workspace['source']['audio_url'],timeout=30).status_code==404)
    for voice in boot['voices']:
        rid=uuid.uuid4().hex
        body={'voice_id':voice['id'],'job_request_id':rid}
        def submit(payload):
            r=session.post(base+prefix+'/jobs',json=payload,timeout=30)
            r.raise_for_status(); return r.json()
        started=time.monotonic();accepted=submit(body)
        duplicate=submit(body)
        jid=get('/api/v2/requests/'+rid).json()['job_id']
        verify(voice['id']+' duplicate request has one job',duplicate['last_job']['id']==jid)
        deadline=time.monotonic()+180
        while True:
            workspace=get(prefix).json()
            if not workspace['active_job']: break
            if time.monotonic()>deadline:raise RuntimeError('Generation timed out')
            time.sleep(.5)
        verify(voice['id']+' real inference succeeded',workspace['last_job']['status']=='succeeded')
        take=workspace['takes'][-1]
        response=get(take['audio_url']+'?download=true')
        audio,sr=sf.read(io.BytesIO(response.content))
        sha=hashlib.sha256(response.content).hexdigest()
        verify(voice['id']+' audio valid',sr==16000 and audio.ndim==1 and np.isfinite(audio).all())
        preview_bytes=get(voice['preview_url']).content
        verify(voice['id']+' approved preview hash',hashlib.sha256(preview_bytes).hexdigest()==voice['audio_sha256'])
        preview,preview_sr=sf.read(io.BytesIO(preview_bytes))
        verify(voice['id']+' preview shape and rate',preview_sr==sr and preview.shape==audio.shape)
        difference=audio.astype(np.float64)-preview.astype(np.float64)
        max_abs=float(np.max(np.abs(difference)))
        rmse=float(np.sqrt(np.mean(difference*difference)))
        exact_parity=sha==voice['audio_sha256']
        if args.allow_numeric_preview_parity:
            verify(voice['id']+' numerical approved preview parity',max_abs<=1e-4 and rmse<=1e-5)
        else:
            verify(voice['id']+' exact approved preview parity',exact_parity)
        verify(voice['id']+' safe download name',take['download_filename'] in response.headers['Content-Disposition'])
        verify(voice['id']+' no-store','no-store' in response.headers['Cache-Control'])
        verify(voice['id']+' fixed expiry',workspace['expires_at']==expiry)
        verify(voice['id']+' cross-session denied',other.get(base+take['audio_url'],timeout=30).status_code==404)
        ranged=session.get(base+take['audio_url'],headers={'Range':'bytes=0-31'},timeout=30)
        verify(voice['id']+' range playback',ranged.status_code==206 and len(ranged.content)==32)
        reused=submit({**body,'job_request_id':uuid.uuid4().hex})
        verify(voice['id']+' completed configuration reused',reused['last_job']['id']==jid and len(reused['takes'])==len(workspace['takes']))
        results.append({'voice_id':voice['id'],'target_speaker':voice['target_speaker'],
                        'style':voice.get('style'),'take_id':take['id'],'job_id':jid,
                        'sha256':sha,'preview_exact_sha_match':exact_parity,
                        'preview_max_abs_difference':max_abs,'preview_rmse':rmse,
                        'seconds':len(audio)/sr,'elapsed_seconds':round(time.monotonic()-started,3)})
        print(voice['id']+' passed',flush=True)
    verify('Three distinct real outputs',len({x['sha256'] for x in results})==3)
    old_urls=[workspace['source']['audio_url']]+[t['audio_url'] for t in workspace['takes']]
    deleted=session.delete(base+prefix,timeout=30);deleted.raise_for_status()
    verify('Deletion confirmed by server',deleted.json()['lifecycle']=='deleted')
    verify('All old asset URLs revoked',all(session.get(base+u,timeout=30).status_code==410 for u in old_urls))
    verify('Deletion is idempotent',session.delete(base+prefix,timeout=30).json()['lifecycle']=='deleted')
    report={'base_url':base,'model_version':boot['model_version'],'evidence':'real model / real HTTP',
            'workspace_id':wid,'expires_at':expiry,'results':results,'checks':checks,'passed':len(checks)}
    output=Path(args.report);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(checks)} checks passed; {output}')


if __name__=='__main__':main()
