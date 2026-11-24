from pathlib import Path
import soundfile as sf
import time
import torch
from .metrics import l2

class ASV:
    def __init__(self,c):
        self.c=c
        self.model=None

    def embed(self,path):
        self.last_load_seconds=0.0
        if self.model is None:
            started=time.perf_counter()
            self.model=torch.jit.load(str(Path(self.c["models_dir"])/"asv/resnet_v1/final.jit"),map_location=self.c["device"])
            self.model.eval()
            if self.c["device"].startswith("cuda"):torch.cuda.synchronize(self.c["device"])
            self.last_load_seconds=time.perf_counter()-started
        x,sr=sf.read(path,dtype="float32")
        if sr!=16000 or x.ndim!=1:
            raise ValueError("ASV_requires_standard_saved_audio")
        with torch.inference_mode():
            result=self.model(torch.from_numpy(x).unsqueeze(0).to(self.c["device"]))
        if not isinstance(result,(tuple,list)) or len(result)<2:
            raise ValueError("unexpected_ASV_output")
        return l2(result[1].detach().cpu().numpy())

