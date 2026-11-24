from types import SimpleNamespace
import io
import numpy as np
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient
from speaker_anon.config import load_config
from speaker_anon.workspaces import Workspaces
from speaker_anon.product_api import install

def test_product_http_sessions_csrf_retries_and_expiry(tmp_path):
    c=load_config();c['output_dir']=str(tmp_path);clock=[100.]
    s=Workspaces(c,SimpleNamespace(),retention=10,clock=lambda:clock[0]);s.ready=True
    app=FastAPI();app.state.workspaces=s;install(app)
    audio=io.BytesIO();sf.write(audio,.1*np.sin(np.arange(64000)*.1),16000,format='WAV')
    try:
        with TestClient(app) as a,TestClient(app) as b:
            assert a.get('/api/v2/workspaces').status_code==401
            boot=a.get('/api/v2/bootstrap');b.get('/api/v2/bootstrap')
            assert 'HttpOnly' in boot.headers['set-cookie'] and 'SameSite=strict' in boot.headers['set-cookie']
            def upload():return a.post('/api/v2/workspaces',files={'file':('a.wav',audio.getvalue())},data={'upload_request_id':'u'})
            w=upload().json();assert upload().json()['id']==w['id'];wid=w['id']
            assert a.get(w['source']['audio_url']).status_code==200
            assert b.get(w['source']['audio_url']).status_code==404
            assert b.get('/api/v2/workspaces/'+wid).status_code==404
            assert a.post('/api/v2/workspaces/'+wid+'/jobs',json={'voice_id':'voice-01','job_request_id':'j'},headers={'Origin':'https://evil.example'}).status_code==403
            body={'voice_id':'voice-01','job_request_id':'j'}
            x=a.post('/api/v2/workspaces/'+wid+'/jobs',json=body).json();y=a.post('/api/v2/workspaces/'+wid+'/jobs',json=body).json()
            assert x['active_job']['id']==y['active_job']['id']
            assert a.get('/api/v2/requests/j').json()['job_id']==x['active_job']['id']
            assert a.get('/api/jobs/old').status_code==404
            clock[0]=111
            assert a.get(w['source']['audio_url']).status_code==410
            assert a.get('/api/v2/workspaces/'+wid).json()['lifecycle']=='expired'
            assert a.delete('/api/v2/workspaces/'+wid).json()['lifecycle']=='deleted'
    finally:s.close()

def test_product_validation_and_boundary_errors(tmp_path):
    c=load_config();c['output_dir']=str(tmp_path)
    s=Workspaces(c,SimpleNamespace());app=FastAPI();app.state.workspaces=s;install(app)
    try:
        with TestClient(app) as client:
            client.get('/api/v2/bootstrap')
            for i,(fmt,seconds,expected) in enumerate([('WAV',3,201),('FLAC',20,201),('WAV',2.99,422),('FLAC',20.01,422)]):
                audio=io.BytesIO();sf.write(audio,.1*np.sin(np.arange(int(seconds*16000))*.1),16000,format=fmt)
                response=client.post('/api/v2/workspaces',files={'file':('audio.'+fmt.lower(),audio.getvalue())},data={'upload_request_id':str(i)})
                assert response.status_code==expected
                if expected==201:assert response.json()['source']['detected_format']==fmt
                else:assert response.json()['error']['code']=='DURATION_OUT_OF_RANGE'
            bad=client.post('/api/v2/workspaces',files={'file':('broken.wav',b'not an audio file')},data={'upload_request_id':'bad'})
            assert bad.status_code==422 and bad.json()['error']['code']=='INVALID_AUDIO'
            assert not s.data['jobs']
            missing=client.post('/api/v2/workspaces',data={})
            assert missing.status_code==422 and missing.json()['error']['code']=='INVALID_REQUEST'
            huge=client.post('/api/v2/workspaces',content=b'x',headers={'Content-Length':str(c['max_upload_bytes']+65537)})
            assert huge.status_code==413
            wrong_scheme=client.post('/api/v2/workspaces',headers={'Origin':'https://testserver'})
            assert wrong_scheme.status_code==403
    finally:s.close()
