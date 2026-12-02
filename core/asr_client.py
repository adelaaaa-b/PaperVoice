import requests

class ASRClient:
    def __init__(self,c):
        self.url=c["asr_url"].rstrip("/")
        self.timeout=c["asr_timeout"]
        self.session=requests.Session()
        self.session.trust_env=False  # Local audio never goes through an external HTTP proxy.

    def ready(self):
        try:
            r=self.session.get(self.url+"/readyz",timeout=2)
            return r.status_code==200,r.json()
        except requests.RequestException as e:
            return False,{"error":type(e).__name__}

    def transcribe(self,path):
        with open(path,"rb") as f:
            r=self.session.post(self.url+"/transcribe",files={"file":("audio.wav",f,"audio/wav")},timeout=self.timeout)
        r.raise_for_status()
        return r.json()["transcript"]
