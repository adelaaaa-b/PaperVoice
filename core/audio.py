import math
import struct
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

class AudioError(ValueError):
    pass

def validate_wave(x, c, check_duration=True):
    if not x.size:
        raise AudioError("audio_empty")
    if not np.isfinite(x).all():
        raise AudioError("audio_nonfinite")
    if check_duration and not c["min_seconds"] <= len(x)/c["sample_rate"] <= c["max_seconds"]:
        raise AudioError("audio_duration_out_of_range")
    if np.sqrt(np.mean(x.astype(np.float64)**2)) < c["silence_rms"]:
        raise AudioError("audio_near_silent")

def preprocess(path, c):
    path = Path(path)
    if path.stat().st_size > c["max_upload_bytes"]:
        raise AudioError("file_too_large")
    try:
        info = sf.info(path)
        if info.format not in c["formats"]:
            raise AudioError("unsupported_actual_format")
        if not info.frames or info.channels < 1:
            raise AudioError("audio_empty")
        if not c["min_seconds"] <= info.duration <= c["max_seconds"]:
            raise AudioError("audio_duration_out_of_range")
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except AudioError:
        raise
    except Exception as e:
        raise AudioError("audio_decode_failed") from e
    if not np.isfinite(x).all():
        raise AudioError("audio_nonfinite")
    mono = x.mean(axis=1, dtype=np.float32)
    if sr != c["sample_rate"]:
        g = math.gcd(sr, c["sample_rate"])
        mono = resample_poly(mono, c["sample_rate"]//g, sr//g).astype(np.float32)
    validate_wave(mono, c)
    return mono[None, :], {"source_sample_rate": sr, "source_channels": info.channels,
        "source_format": info.format, "mono_rule": "arithmetic_channel_mean", "sample_rate": c["sample_rate"],
        "samples": len(mono), "seconds": len(mono)/c["sample_rate"], "resampler": "scipy_resample_poly",
        "peak": float(np.max(np.abs(mono))), "samples_outside_unit": int(np.sum(np.abs(mono)>1))}

def pad_for_inference(x):
    n = x.shape[-1]
    return np.pad(x, ((0,0), (0,(-n)%1280))).astype(np.float32), n

def trim_output(x, n, c):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        raise AudioError("output_nonfinite")
    if len(x) < n:
        raise AudioError(f"output_short:{len(x)}<{n}")
    # Output can only exceed the padded input by one synthesis frame.
    if len(x) > math.ceil(n/1280)*1280 + 1280:
        raise AudioError("output_abnormal_length")
    x = x[:n]
    validate_wave(x, c)
    return x

def save_audio(path, x, c):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    validate_wave(x, c)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, x, c["sample_rate"], subtype=c["output_subtype"], format="WAV")
    # libsndfile puts wall-clock time in FLOAT WAV's PEAK chunk. Canonicalize
    # only that timestamp so identical saved samples have stable file hashes.
    # The RIFF sizes, peak amplitudes and all waveform bytes remain unchanged.
    with open(path,"r+b") as f:
        header=f.read(12)
        if header[:4]!=b"RIFF" or header[8:]!=b"WAVE":
            raise AudioError("unexpected_saved_wav_container")
        while chunk:=f.read(8):
            if len(chunk)!=8:raise AudioError("invalid_saved_wav_chunk")
            tag,size=struct.unpack("<4sI",chunk)
            position=f.tell()
            if tag==b"PEAK" and size>=8:
                f.seek(position+4)
                f.write(b"\x00"*4)
            f.seek(position+size+(size%2))
    check, sr = sf.read(path, dtype="float32")
    if len(check)!=len(x) or sr!=c["sample_rate"] or not np.array_equal(x, check):
        raise AudioError("saved_audio_roundtrip_failed")
    bins = np.array_split(x, min(160, len(x)))
    return {"samples": len(x), "seconds":len(x)/sr, "sample_rate":sr, "subtype":c["output_subtype"],
            "peak":float(np.max(np.abs(x))), "rms":float(np.sqrt(np.mean(x.astype(np.float64)**2))),
            "samples_outside_unit":int(np.sum(np.abs(x)>1)), "clipped_on_save":False,
            "waveform_peaks":[[float(b.min()),float(b.max())] for b in bins]}

