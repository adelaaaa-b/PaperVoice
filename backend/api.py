"""Current PaperVoice service: pages, readiness and session-scoped product API."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock

from core.config import load_config
from .product_api import install
from .studio import WEB
from .workspaces import Workspaces


@asynccontextmanager
async def lifespan(app):
    config = load_config()
    Path(config['output_dir']).mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(Path(config['output_dir'])/'api.lock'))
    lock.acquire(timeout=0)
    try:
        app.state.workspaces = Workspaces(config)
        app.state.workspaces.start()
        yield
    finally:
        if hasattr(app.state, 'workspaces'):
            app.state.workspaces.close()
        lock.release()


app = FastAPI(title='PaperVoice', version='0.4', lifespan=lifespan)
install(app)


@app.get('/healthz')
def health():
    return {'alive': True}


@app.get('/readyz')
def ready():
    loaded = app.state.workspaces.ready
    return JSONResponse({'ready': loaded, 'model_load_status': 'loaded' if loaded else 'warming'},
                        status_code=200 if loaded else 503)


@app.get('/')
@app.get('/studio')
@app.get('/how-it-works')
def page():
    return FileResponse(WEB/'index.html', media_type='text/html')


app.mount('/static', StaticFiles(directory=WEB), name='static')

# Case assets have a single owner in the experiment delivery.
app.mount('/cases', StaticFiles(directory=WEB.parent/'experiments/cases'), name='cases')
