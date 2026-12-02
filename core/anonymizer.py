import gc
import os
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from .audio import pad_for_inference, trim_output

@contextmanager
def deny_upstream_downloads():
    original = torch.hub.download_url_to_file
    def denied(*args, **kwargs):
        raise RuntimeError("offline_resource_missing: upstream attempted network download")
    torch.hub.download_url_to_file = denied
    try:
        yield
    finally:
        torch.hub.download_url_to_file = original

def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)

class Anonymizer:
    def __init__(self, config):
        self.c=config
        self.model=None
        self.variant=None

    def load(self, variant):
        if self.variant == variant and self.model is not None:
            return 0.0
        self.model=None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        os.environ["SA_JIT_TWEAK"]="true"
        from satools.infer_helper import load_model
        started=time.perf_counter()
        path=Path(self.c["models_dir"])/variant/"final.pt"
        if not path.exists():
            raise FileNotFoundError(f"model_missing:{variant}")
        config_path=path.with_name("conf.pt").resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"model_config_missing:{variant}")
        with deny_upstream_downloads():
            # Keep the content-extractor configuration beside its anonymization weights.
            model=load_model(str(path),option_args={"f0_transformation":"", "asrbn_model":str(config_path)})
        model.eval()  # Upstream train() intentionally returns None.
        model.requires_grad_(False)
        model.to(self.c["device"])
        if self.c["target_speaker"] not in model.spk:
            raise ValueError("target_speaker_missing")
        if variant=="vq48":
            codebooks=[(n,list(p.shape)) for n,p in model.bn_extractor.state_dict().items() if tuple(p.shape)==(48,256)]
            if not codebooks:
                raise ValueError("vq48_codebook_shape_not_found")
        else:
            codebooks=[]
        self.model,self.variant,self.codebooks=model,variant,codebooks
        sync(self.c["device"])
        return time.perf_counter()-started

    def convert(self, x, variant, f0_transform=None):
        load_seconds=self.load(variant)
        padded,n=pad_for_inference(x)
        cpu=torch.from_numpy(padded)
        device=self.c["device"]
        sync(device)
        start=time.perf_counter()
        with torch.inference_mode():
            # Same author methods and ordering as extract_features/_forward; YAAPT stays CPU.
            f0=self.model.get_f0(cpu).unsqueeze(0).to(device)
            raw_hz=f0.detach().cpu().clone()
            bn=self.model.get_bn(cpu.to(device))
            spk=self.model.get_spk_id(cpu,[self.c["target_speaker"]]).to(device)
            if bn.shape[1]!=256:
                raise ValueError("content_channels_not_256")
            for name,t in (("f0",f0),("bn",bn)):
                if not torch.isfinite(t).all():
                    raise ValueError(f"nonfinite_{name}")
            if f0_transform is None:
                out=self.model._forward(f0,bn,spk).detach().cpu()
            else:
                # Only the experimental F0 hook changes; retain author normalization,
                # interpolation, content features, target and generator unchanged.
                f0_transform.set_voiced_mask(raw_hz.ne(0).permute(1,0,2))
                original_transform=self.model.f0_transformation
                self.model.f0_transformation=f0_transform
                try:
                    out=self.model._forward(f0,bn,spk).detach().cpu()
                finally:
                    self.model.f0_transformation=original_transform
        sync(device)
        duration=time.perf_counter()-start
        audio=trim_output(out.numpy(),n,self.c)
        trace={"input_shape":list(x.shape),"padded_shape":list(padded.shape),"f0_shape":list(raw_hz.shape),
               "bn_shape":list(bn.shape),"output_shape":list(out.shape),"trimmed_samples":len(audio),
               "all_finite":True,"target_valid":True,"vq_codebooks":self.codebooks,
               "raw_f0_hz":raw_hz.reshape(-1).tolist()}
        if f0_transform is not None:
            trace["f0_perturbation"]=f0_transform.trace
        return audio,trace,{"load_seconds":load_seconds,"anonymization_seconds":duration}

