"""Persistent product lifecycle. Does not alter the frozen experiment pipeline."""
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from types import SimpleNamespace
from filelock import FileLock
from core.audio import preprocess, save_audio
from core.anonymizer import Anonymizer
from core.config import ROOT, cache_key, digest
from .studio import StudioEngine, presets

ACTIVE = {'queued', 'running'}
log = logging.getLogger(__name__)

def now(): return time.time()
def ident(): return uuid.uuid4().hex

class Problem(Exception):
    def __init__(self, code, status=409, retryable=False, **extra):
        self.code, self.status, self.retryable, self.extra = code, status, retryable, extra

class ProductModel:
    def __init__(self, c):
        self.c = dict(c)
        self.base = Anonymizer(self.c)
        self.adapter = StudioEngine(SimpleNamespace(c=self.c, anon=self.base))
    def warm(self):
        with FileLock(str(Path(self.c['output_dir'])/'compute.lock')):
            resources = json.loads(Path(self.c['resource_lock']).read_text())['resources']
            for key in ('vq48', 'vq48_conf'):
                resource = resources[key]
                if digest(ROOT/resource['path']) != resource['sha256']:
                    raise ValueError('product_resource_hash_mismatch:'+key)
            self.base.load('vq48')
            for v in presets():
                if v['target_speaker'] not in self.base.model.spk: raise ValueError('preset_missing')
    def convert(self, source, dest, voice):
        with FileLock(str(Path(self.c['output_dir'])/'compute.lock')), self.adapter.lock:
            x, _ = preprocess(source, self.c)
            with self.adapter.target(voice['target_speaker']):
                y, _, _ = self.adapter.engine.anon.convert(x, 'vq48')
            return save_audio(dest, y, self.c)

class Workspaces:
    def __init__(self, c, model=None, retention=3600, clock=now):
        self.c, self.clock, self.retention = c, clock, retention
        self.root = Path(c['output_dir'])/'studio_v04'
        self.files = self.root/'files'; self.files.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.root/'state.sqlite3', check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA secure_delete=ON')
        self.db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        row = self.db.execute('SELECT payload FROM state WHERE id=1').fetchone()
        self.data = json.loads(row[0]) if row else {'sessions':{}, 'workspaces':{}, 'jobs':{}, 'requests':{}}
        self.model = model if model is not None else ProductModel(c)
        self.ready = False; self.stop = threading.Event(); self.wake = threading.Event(); self.threads = []
        sources = {name: digest(ROOT / name) for name in
                   ('core/anonymizer.py', 'core/audio.py',
                    'backend/voice_style.py', 'backend/studio.py')}
        config = {key:c[key] for key in ('sample_rate','output_subtype','seed','device','silence_rms')}
        self.version = cache_key(method='vq48-product-v1', sources=sources,
                                 resources=digest(c['resource_lock']), config=config, presets=presets())
        with self.lock:
            for j in self.data['jobs'].values():
                if j['status'] not in ACTIVE: continue
                if j['model_version'] != self.version:
                    j.update(status='failed', stage='failed', error={'code':'CONFIG_CHANGED','retryable':True})
                else:
                    j.update(status='queued', stage='queued')
                j['revision'] += 1
                self.data['workspaces'][j['workspace_id']]['revision'] += 1
            self.save()
            # A previous process may have stopped between writing a file and committing its row.
            staging = self.root/'staging'
            if staging.exists(): shutil.rmtree(staging)
            for directory in self.files.iterdir():
                if directory.is_dir() and directory.name not in self.data['workspaces']:
                    shutil.rmtree(directory)
                elif directory.is_dir():
                    workspace = self.data['workspaces'][directory.name]
                    committed = {'source.wav', *(take['id']+'.wav' for take in workspace['takes'])}
                    for artifact in directory.glob('*.wav'):
                        if artifact.name not in committed: artifact.unlink()
            self.cleanup()
    def save(self):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO state VALUES (1,?)', (json.dumps(self.data, allow_nan=False),))
    def start(self):
        for fn in [self.worker, self.cleaner]:
            t=threading.Thread(target=fn, daemon=True); self.threads.append(t); t.start()
    def close(self):
        self.stop.set(); self.wake.set()
        for t in self.threads: t.join()  # finish in-flight publication before releasing process lock
        self.db.close()
    def session(self, token, create=False):
        with self.lock:
            owner=hashlib.sha256((token or '').encode()).hexdigest()
            if owner in self.data['sessions']:
                return owner, None
            if not create: raise Problem('SESSION_EXPIRED', 401)
            token=secrets.token_urlsafe(32); owner=hashlib.sha256(token.encode()).hexdigest()
            self.data['sessions'][owner]={'created_at':self.clock()}; self.save()
            return owner, token
    def owned(self, owner, wid, live=False):
        w=self.data['workspaces'].get(wid)
        if not w or w['owner'] != owner: raise Problem('NOT_FOUND',404)
        if w['lifecycle']=='active' and self.clock()>=w['expires_at']:
            self.revoke(w,'expired')
        if live and w['lifecycle']!='active': raise Problem('WORKSPACE_'+w['lifecycle'].upper(),410)
        return w
    def revoke(self,w,lifecycle):
        w.update(lifecycle=lifecycle, revision=w['revision']+1)
        for j in self.data['jobs'].values():
            if j['workspace_id']==w['id'] and j['status'] in ACTIVE:
                j.update(status='invalidated',stage=lifecycle,revision=j['revision']+1)
        self.save() # tombstone committed before physical removal / later publication
        # Open inference may still hold source audio in memory; worker removes its outputs again.
        shutil.rmtree(self.files/w['id'], ignore_errors=False) if (self.files/w['id']).exists() else None
        w['source']['original_filename']=''; w['source']['waveform_peaks']=[]
        w['takes']=[]; self.save()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    def cleanup(self):
        with self.lock:
            for w in self.data['workspaces'].values():
                if w['lifecycle']=='active' and self.clock()>=w['expires_at']: self.revoke(w,'expired')
                elif w['lifecycle']!='active' and (self.files/w['id']).exists(): self.revoke(w,w['lifecycle'])
    def cleaner(self):
        while not self.stop.wait(2):
            try: self.cleanup()
            except OSError: pass # access already denied; retry physical cleanup next sweep
    def reqkey(self,owner,rid):
        if not rid or len(rid)>100 or not all(ch.isalnum() or ch in '-_' for ch in rid): raise Problem('INVALID_REQUEST_ID',422)
        return owner+':'+rid
    def existing(self,owner,rid,signature=None):
        r=self.data['requests'].get(self.reqkey(owner,rid))
        if r and signature is not None and r['signature']!=signature: raise Problem('IDEMPOTENCY_CONFLICT',409)
        return r
    def accept(self,owner,rid,path,filename):
        signature=cache_key(upload=digest(path),filename=filename)
        with self.lock:
            self.cleanup()
            previous=self.existing(owner,rid,signature)
            if previous: return self.snapshot(owner,previous['workspace_id'])
            if sum(w['owner']==owner and w['lifecycle']=='active' for w in self.data['workspaces'].values())>=20: raise Problem('WORKSPACE_LIMIT',429,True)
            x, meta=preprocess(path,self.c)
            wid=ident(); directory=self.files/wid; directory.mkdir()
            try: audio=save_audio(directory/'source.wav',x,self.c)
            except Exception:
                shutil.rmtree(directory); raise
            ts=self.clock()
            w={'id':wid,'owner':owner,'uploaded_at':ts,'expires_at':ts+self.retention,'lifecycle':'active','revision':1,'takes':[],
               'source':{'id':ident(),'original_filename':filename,'bytes':Path(path).stat().st_size,'detected_format':meta['source_format'],
                         'duration_seconds':audio['seconds'],'sample_rate':meta['source_sample_rate'],'channels':meta['source_channels'],
                         'waveform_peaks':audio['waveform_peaks']}}
            self.data['workspaces'][wid]=w
            self.data['requests'][self.reqkey(owner,rid)]={'kind':'upload','signature':signature,'workspace_id':wid}
            self.save(); return self.snapshot(owner,wid)
    def snapshot(self,owner,wid):
        with self.lock:
            w=self.owned(owner,wid)
            out=json.loads(json.dumps(w)); out.pop('owner')
            jobs=[j for j in self.data['jobs'].values() if j['workspace_id']==wid]
            out['active_job']=next((dict(j) for j in jobs if j['status'] in ACTIVE),None)
            out['last_job']=dict(jobs[-1]) if jobs else None
            if w['lifecycle']=='active':
                out['source']['audio_url']=f'/api/v2/workspaces/{wid}/audio/source'
                for t in out['takes']: t['audio_url']=f'/api/v2/workspaces/{wid}/audio/{t["id"]}'
            out['server_now']=self.clock()
            return out
    def listing(self,owner):
        with self.lock: return [self.snapshot(owner,w['id']) for w in reversed(list(self.data['workspaces'].values())) if w['owner']==owner]
    def request(self,owner,rid):
        with self.lock:
            r=self.existing(owner,rid)
            if not r: raise Problem('REQUEST_NOT_FOUND',404)
            return {'kind':r['kind'],'workspace':self.snapshot(owner,r['workspace_id']), 'job_id':r.get('job_id')}
    def submit(self,owner,wid,rid,voice_id,retry_of=None):
        with self.lock:
            w=self.owned(owner,wid,True)
            voice=next((v for v in presets() if v['id']==voice_id),None)
            if not voice: raise Problem('VOICE_UNAVAILABLE',422)
            signature=cache_key(workspace=wid,voice=voice_id,version=self.version,retry_of=retry_of)
            old=self.existing(owner,rid,signature)
            if old: return self.snapshot(owner,wid)
            fingerprint=cache_key(source=w['source']['id'],voice=voice,version=self.version,seed=self.c['seed'])
            matching=next((t for t in w['takes'] if t['config_fingerprint']==fingerprint),None)
            if matching:
                self.data['requests'][self.reqkey(owner,rid)]={'kind':'job','signature':signature,'workspace_id':wid,'job_id':matching['job_id']}
                self.save(); return self.snapshot(owner,wid)
            active=next((j for j in self.data['jobs'].values() if j['status'] in ACTIVE and self.data['workspaces'][j['workspace_id']]['owner']==owner),None)
            if active:
                if active['workspace_id']==wid and active['config_fingerprint']==fingerprint:
                    self.data['requests'][self.reqkey(owner,rid)]={'kind':'job','signature':signature,'workspace_id':wid,'job_id':active['id']}
                    self.save(); return self.snapshot(owner,wid)
                raise Problem('JOB_CONFLICT',409,True,workspace_id=active['workspace_id'],job_id=active['id'])
            if not self.ready: raise Problem('SERVER_UNAVAILABLE',503,True)
            if sum(j['status'] in ACTIVE for j in self.data['jobs'].values())>=self.c['queue_capacity']: raise Problem('SERVER_BUSY',429,True,retry_after_seconds=5)
            if retry_of:
                oldjob=self.data['jobs'].get(retry_of)
                if not oldjob or oldjob['workspace_id']!=wid or oldjob['voice_id']!=voice_id or oldjob['status']!='failed': raise Problem('INVALID_RETRY',409)
            jid=ident()
            j={'id':jid,'workspace_id':wid,'request_id':rid,'voice_id':voice_id,'config_fingerprint':fingerprint,
               'model_version':self.version,'status':'queued','stage':'queued','revision':1,'created_at':self.clock(),'error':None,'result_take_id':None}
            self.data['jobs'][jid]=j; w['revision']+=1
            self.data['requests'][self.reqkey(owner,rid)]={'kind':'job','signature':signature,'workspace_id':wid,'job_id':jid}
            self.save(); self.wake.set(); return self.snapshot(owner,wid)
    def delete(self,owner,wid):
        with self.lock:
            w=self.owned(owner,wid)
            if w['lifecycle']!='deleted' or (self.files/wid).exists(): self.revoke(w,'deleted')
            return self.snapshot(owner,wid)
    def asset(self,owner,wid,aid):
        with self.lock:
            w=self.owned(owner,wid,True)
            if aid=='source': return self.files/wid/'source.wav','papervoice_original.wav'
            t=next((t for t in w['takes'] if t['id']==aid),None)
            if not t: raise Problem('NOT_FOUND',404)
            return self.files/wid/(aid+'.wav'),t['download_filename']
    def run_one(self):
        with self.lock:
            self.cleanup()
            j=next((j for j in self.data['jobs'].values() if j['status']=='queued'),None)
            if not j: return False
            w=self.data['workspaces'][j['workspace_id']]
            j.update(status='running',stage='creating_voice',revision=j['revision']+1); w['revision']+=1; self.save()
            wid=w['id']; tid=ident(); temp=self.files/wid/(tid+'.wav')
            voice=next(v for v in presets() if v['id']==j['voice_id'])
        try:
            audio=self.model.convert(self.files/wid/'source.wav',temp,voice)
            with self.lock:
                self.owned(w['owner'],wid,True)
                if j['status']!='running': raise Problem('WORKSPACE_DELETED',410)
                t={'id':tid,'job_id':j['id'],'workspace_id':wid,'voice_id':j['voice_id'],'take_number':len(w['takes'])+1,
                   'config_fingerprint':j['config_fingerprint'],'model_version':j['model_version'],'created_at':self.clock(),
                   'duration_seconds':audio['seconds'],'format':'WAV','mime_type':'audio/wav','waveform_peaks':audio['waveform_peaks'],
                   'download_filename':f'papervoice_{j["voice_id"]}_take-{len(w["takes"])+1:02d}.wav'}
                w['takes'].append(t); w['revision']+=1
                j.update(status='succeeded',stage='finished',result_take_id=tid,revision=j['revision']+1); self.save()
        except Exception:
            with self.lock:
                temp.unlink(missing_ok=True)
                if j['status']=='running':
                    j.update(status='failed',stage='failed',error={'code':'GENERATION_FAILED','retryable':True},revision=j['revision']+1)
                    w['revision']+=1; self.save()
                if w['lifecycle']!='active' and (self.files/wid).exists(): shutil.rmtree(self.files/wid)
        return True
    def worker(self):
        while not self.stop.is_set():
            if not self.ready:
                try: self.model.warm(); self.ready=True
                except Exception:
                    log.exception('Product model warmup failed')
                    self.stop.wait(10); continue
            try:
                if not self.run_one(): self.wake.wait(1); self.wake.clear()
            except Exception:
                log.exception('Product worker interrupted; retrying after recovery')
                self.ready=False
                with self.lock:
                    for job in self.data['jobs'].values():
                        if job['status']=='running':
                            job.update(status='failed',stage='failed',error={'code':'GENERATION_FAILED','retryable':True},revision=job['revision']+1)
                            self.data['workspaces'][job['workspace_id']]['revision']+=1
                    self.save()
                self.stop.wait(2)
