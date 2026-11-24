import io
import threading
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from speaker_anon.config import load_config
from speaker_anon.workspaces import Workspaces, Problem
from speaker_anon.audio import save_audio

class FakeModel:
    def __init__(self,c):self.c=c;self.calls=0;self.fail=False;self.enter=None;self.release=None
    def warm(self):pass
    def convert(self,source,dest,voice):
        self.calls+=1
        if self.enter:self.enter.set();self.release.wait(5)
        if self.fail:raise RuntimeError('fixture')
        x,sr=sf.read(source)
        return save_audio(dest,x,self.c)

@pytest.fixture
def env(tmp_path):
    c=load_config();c['output_dir']=str(tmp_path)
    clock=[100.]
    model=FakeModel(c);s=Workspaces(c,model,retention=10,clock=lambda:clock[0]);s.ready=True
    owner,token=s.session(None,True)
    path=tmp_path/'fixture.wav';sf.write(path,.1*np.sin(np.arange(64000)*.1),16000)
    yield s,owner,model,path,clock,c,token
    s.close()

def test_idempotency_reuse_and_owner(env):
    s,o,m,p,clock,c,token=env
    w=s.accept(o,'upload',p,'recording.wav');wid=w['id']
    assert s.accept(o,'upload',p,'recording.wav')['id']==wid
    other,_=s.session(None,True)
    for action in [lambda:s.snapshot(other,wid),lambda:s.asset(other,wid,'source'),lambda:s.delete(other,wid)]:
        with pytest.raises(Problem) as error:action()
        assert error.value.status==404
    s.submit(o,wid,'job1','voice-01');s.submit(o,wid,'job1','voice-01')
    assert len(s.data['jobs'])==1
    s.run_one();s.submit(o,wid,'job2','voice-01');assert len(s.data['jobs'])==1
    s.submit(o,wid,'job3','voice-02');s.run_one()
    result=s.snapshot(o,wid);assert len(result['takes'])==2 and m.calls==2
    assert result['expires_at']==110
    assert s.request(o,'job1')['job_id']==result['takes'][0]['job_id']
    with pytest.raises(Problem):s.submit(o,wid,'job1','voice-03')

def test_failure_retains_previous_and_retry(env):
    s,o,m,p,*_=env;w=s.accept(o,'u',p,'a.wav');wid=w['id']
    s.submit(o,wid,'j1','voice-01');s.run_one();m.fail=True
    s.submit(o,wid,'j2','voice-02');s.run_one();w=s.snapshot(o,wid)
    assert len(w['takes'])==1 and w['last_job']['status']=='failed'
    m.fail=False;s.submit(o,wid,'j3','voice-02',w['last_job']['id']);s.run_one()
    assert len(s.snapshot(o,wid)['takes'])==2

def test_ttl_delete_and_race(env):
    s,o,m,p,clock,*_=env;w=s.accept(o,'u',p,'a.wav');wid=w['id']
    s.submit(o,wid,'j','voice-01')
    m.enter=threading.Event();m.release=threading.Event()
    worker=threading.Thread(target=s.run_one);worker.start();assert m.enter.wait(2)
    s.delete(o,wid);m.release.set();worker.join(5)
    assert s.snapshot(o,wid)['takes']==[] and not (s.files/wid).exists()
    with pytest.raises(Problem):s.asset(o,wid,'source')
    w=s.accept(o,'u2',p,'b.wav');clock[0]=111
    with pytest.raises(Problem) as exc:s.asset(o,w['id'],'source')
    assert exc.value.code=='WORKSPACE_EXPIRED' and not (s.files/w['id']).exists()

def test_restart_recovery_and_concurrent_intent(env):
    s,o,m,p,clock,c,token=env;w=s.accept(o,'u',p,'a.wav');wid=w['id']
    threads=[threading.Thread(target=lambda:s.submit(o,wid,'j','voice-03')) for _ in range(6)]
    for t in threads:t.start()
    for t in threads:t.join()
    assert len(s.data['jobs'])==1
    s2=Workspaces(c,m,retention=10,clock=lambda:clock[0])
    try:
        assert s2.session(token)[0]==o
        s2.ready=True;s2.run_one();assert len(s2.snapshot(o,wid)['takes'])==1
    finally:s2.close()

def test_restart_rejects_changed_model_and_removes_orphans(env):
    s,o,m,p,clock,c,token=env
    w=s.accept(o,'upload',p,'input.wav');wid=w['id']
    s.submit(o,wid,'job','voice-01')
    s.data['jobs'][s.snapshot(o,wid)['active_job']['id']]['model_version']='old-model'
    s.save()
    (s.root/'staging').mkdir();(s.root/'staging'/'abandoned.audio').write_bytes(b'private')
    (s.files/'orphan').mkdir();(s.files/'orphan'/'source.wav').write_bytes(b'private')
    recovered=Workspaces(c,m,retention=10,clock=lambda:clock[0])
    try:
        after=recovered.snapshot(o,wid)
        assert after['active_job'] is None
        assert after['last_job']['error']['code']=='CONFIG_CHANGED'
        assert not (s.root/'staging').exists() and not (s.files/'orphan').exists()
        assert recovered.asset(o,wid,'source')[0].is_file()
    finally:recovered.close()

def test_expiry_during_inference_cannot_publish(env):
    s,o,m,p,clock,*_=env
    w=s.accept(o,'u',p,'input.wav');wid=w['id'];s.submit(o,wid,'j','voice-01')
    m.enter=threading.Event();m.release=threading.Event()
    worker=threading.Thread(target=s.run_one);worker.start();assert m.enter.wait(2)
    clock[0]=111;s.cleanup();m.release.set();worker.join(5)
    assert not worker.is_alive()
    assert s.snapshot(o,wid)['lifecycle']=='expired'
    assert not s.snapshot(o,wid)['takes'] and not (s.files/wid).exists()

def test_busy_model_and_session_limit_do_not_break_saved_takes(env):
    s,o,m,p,clock,*_=env
    w=s.accept(o,'u',p,'input.wav');wid=w['id'];s.submit(o,wid,'j','voice-01');s.run_one()
    s.ready=False
    assert s.submit(o,wid,'existing','voice-01')['takes']
    assert s.asset(o,wid,s.snapshot(o,wid)['takes'][0]['id'])[0].is_file()
    with pytest.raises(Problem) as error:s.submit(o,wid,'new','voice-02')
    assert error.value.status==503
    s.ready=True;s.submit(o,wid,'new','voice-02')
    second=s.accept(o,'u2',p,'second.wav')
    with pytest.raises(Problem) as error:s.submit(o,second['id'],'j2','voice-03')
    assert error.value.code=='JOB_CONFLICT'
    before=s.snapshot(o,second['id'])
    s.delete(o,wid)
    assert s.snapshot(o,second['id'])==before
    assert s.asset(o,second['id'],'source')[0].is_file()
