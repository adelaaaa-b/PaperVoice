"""Frozen temporal postprocessing of existing VQ48 audio; resumable per record."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src')]
from speaker_anon.asv import ASV
from speaker_anon.asr_client import ASRClient
from speaker_anon.config import load_config,digest,write_json
from speaker_anon.metrics import wer
OLD=ROOT/'outputs/benchmarks/pitch_template_20261108_v2'
OUT=ROOT/'outputs/benchmarks/temporal_mitigations_20261118'

def compress(x):
    intervals=librosa.effects.split(x,top_db=30,frame_length=512,hop_length=160)
    if len(intervals)==0: return x.copy()
    spans=[]
    for first,last in intervals:
        first=max(0,int(first)-320);last=min(len(x),int(last)+320)
        if spans and first<=spans[-1][1]:spans[-1][1]=max(last,spans[-1][1])
        else:spans.append([first,last])
    pieces=[x[:min(spans[0][0],1280)]]
    for i,(first,last) in enumerate(spans):
        if i:
            gap=x[spans[i-1][1]:first]
            pieces.append(gap if len(gap)<=1280 else np.r_[gap[:640],gap[-640:]])
        pieces.append(x[first:last])
    pieces.append(x[spans[-1][1]:spans[-1][1]+1280])
    return np.concatenate(pieces)

def run():
    OUT.mkdir(exist_ok=True)
    data=json.loads((OLD/'data.json').read_text())
    protocol={'source_manifest_sha':digest(OLD/'data.json'),'methods':['pause','tempo'],
              'pause':'librosa split top_db30 frame512 hop160; preserve 20ms margins; cap silence80ms',
              'tempo':'pitch-preserving phase vocoder; uniform rate[0.85,1.15], uid hash and fixed seed18112030',
              'cohort':'same 24 pitch holdout speakers, exploratory reuse',
              'attacks':'matched AA and registration-only centering, k1/3/5',
              'judgment':'AA5 gain>=2pp CI lower>0 closer50; WER delta CI upper<=1pp; candidate must pass both attacks'}
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:write_json(OUT/'protocol.json',protocol)
    write_json(OUT/'data.json',data)
    config=load_config();config['asr_url']='http://127.0.0.1:8002';torch.set_num_threads(2)
    asv=ASV(config);asr=ASRClient(config)
    assert asr.ready()[0],'ASR not ready'
    for index,r in enumerate(data['holdout']):
        uid=r['utterance_id'];source=OLD/'holdout/vq48'/f'{uid}.wav'
        x,sr=sf.read(source,dtype='float32');assert sr==16000
        for method in protocol['methods']:
            record=OUT/'holdout'/method/f'{uid}.json';wav=record.with_suffix('.wav')
            if record.exists():
                old=json.loads(record.read_text())
                assert old['source_sha']==digest(source) and old['wav_sha256']==digest(wav)
                continue
            seed=int.from_bytes(hashlib.sha256(('18112030:'+uid).encode()).digest()[:8],'little')
            rate=float(np.random.default_rng(seed).uniform(.85,1.15))
            y=compress(x) if method=='pause' else librosa.effects.time_stretch(x,rate=rate)
            assert len(y)>1600 and np.isfinite(y).all()
            peak=np.max(np.abs(y))
            if peak>.99:y=y*(.99/peak)
            wav.parent.mkdir(parents=True,exist_ok=True);sf.write(wav,y,16000,subtype='FLOAT')
            hypothesis=asr.transcribe(wav) if r['role']=='test' else None
            write_json(record,{'source_sha':digest(source),'wav_sha256':digest(wav),
                              'embedding':asv.embed(wav).tolist(),'hypothesis':hypothesis,
                              'wer_counts':wer(r['reference_text'],hypothesis)['wer_counts'] if hypothesis is not None else None,
                              'input_samples':len(x),'output_samples':len(y),'rate':rate if method=='tempo' else None})
        if (index+1)%10==0:print(index+1,'/',len(data['holdout']),flush=True)
if __name__=='__main__':run()
