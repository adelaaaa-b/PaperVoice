import numpy as np
import pytest
import soundfile as sf
import struct
from speaker_anon.config import load_config
from speaker_anon.config import digest
from speaker_anon.audio import preprocess,pad_for_inference,trim_output,save_audio,AudioError

def test_real_resampling_and_saved_roundtrip(tmp_path):
    c=load_config()
    sr=22050
    x=np.sin(2*np.pi*440*np.arange(sr*4)/sr).astype(np.float32)*.2
    p=tmp_path/"disguised.bin"
    sf.write(p,np.column_stack([x,x]),sr,format="WAV",subtype="FLOAT")
    y,meta=preprocess(p,c)
    assert y.shape==(1,64000) and meta["source_channels"]==2
    assert np.argmax(np.abs(np.fft.rfft(y[0]))) / 4 == 440
    padded,n=pad_for_inference(y[:,:63001])
    assert padded.shape[-1]%1280==0
    trimmed=trim_output(padded,n,c)
    assert len(trimmed)==63001
    save_audio(tmp_path/"out.wav",trimmed,c)
    with pytest.raises(AudioError,match="output_short"):
        trim_output(trimmed[:-1],n,c)

@pytest.mark.parametrize("kind",["empty","invalid","silent","long","nan"])
def test_reject_bad_audio(tmp_path,kind):
    c=load_config(); p=tmp_path/"bad.wav"
    if kind in ("empty","invalid"):
        p.write_bytes(b"" if kind=="empty" else b"not audio")
    else:
        x=np.zeros(16000*(21 if kind=="long" else 4),dtype=np.float32)
        if kind=="nan":x[1]=np.nan
        sf.write(p,x,16000,subtype="FLOAT")
    with pytest.raises(AudioError):preprocess(p,c)

def test_float_wav_header_is_canonical_for_cache(tmp_path):
    c=load_config()
    x=.1*np.sin(np.arange(64000,dtype=np.float32)*.1)
    first,second=tmp_path/"a.wav",tmp_path/"b.wav"
    save_audio(first,x,c);save_audio(second,x,c)
    assert digest(first)==digest(second)
    with first.open('rb') as f:
        f.seek(12)
        while chunk:=f.read(8):
            tag,size=struct.unpack('<4sI',chunk)
            payload=f.read(size)
            if tag==b'PEAK':assert payload[4:8]==b'\x00'*4
            if size%2:f.read(1)
    save_audio(second,x*.9,c)
    assert digest(first)!=digest(second)

