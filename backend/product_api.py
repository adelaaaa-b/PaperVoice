import asyncio
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit
from fastapi import APIRouter, Request, Response, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from pydantic import BaseModel, Field
from core.audio import AudioError
from .studio import WEB, presets
from .workspaces import Problem

router=APIRouter(prefix='/api/v2')
COOKIE='papervoice_session'

def store(request): return request.app.state.workspaces
def owner(request): return store(request).session(request.cookies.get(COOKIE))[0]

def public_voice(v):
    return {**v,'display_name':v['name'],'portrait_key':v['id'],'enabled':True,
            'preview_available':(WEB/'audio'/(v['id']+'.wav')).is_file(),'preview_version':v['audio_sha256']}

@router.get('/bootstrap')
def bootstrap(request:Request,response:Response):
    s=store(request); _,token=s.session(request.cookies.get(COOKIE),True)
    if token: response.set_cookie(COOKIE,token,httponly=True,samesite='strict',secure=os.getenv('PAPERVOICE_SECURE_COOKIE')=='1',max_age=30*86400,path='/')
    return {'server_now':s.clock(),'service_state':'ready' if s.ready else 'warming', 'model_version':s.version,
        'capabilities':{'accepted_formats':['WAV','FLAC'],'max_bytes':s.c['max_upload_bytes'],'min_duration_seconds':s.c['min_seconds'],
            'max_duration_seconds':s.c['max_seconds'],'retention_seconds':s.retention,'max_active_jobs_per_session':1,'output_format':'WAV'},
        'voices':[public_voice(v) for v in presets()], 'sample':{'id':'sample-01','original_url':'/static/audio/sample.wav','anonymous_url':presets()[0]['preview_url']}}

@router.post('/workspaces',status_code=201)
async def upload(request:Request,file:UploadFile=File(...),upload_request_id:str=Form(...)):
    s=store(request); who=owner(request); s.reqkey(who,upload_request_id)
    directory=s.root/'staging';directory.mkdir(exist_ok=True)
    fd,path=tempfile.mkstemp(dir=directory,suffix='.audio')
    try:
        size=0
        with os.fdopen(fd,'wb') as output:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>s.c['max_upload_bytes']:raise Problem('FILE_TOO_LARGE',413)
                output.write(chunk)
        filename=(file.filename or 'recording').replace('\\','/').split('/')[-1][:180]
        try:return await asyncio.to_thread(s.accept,who,upload_request_id,Path(path),filename)
        except AudioError as e:
            code={'unsupported_actual_format':'UNSUPPORTED_FORMAT','audio_duration_out_of_range':'DURATION_OUT_OF_RANGE','file_too_large':'FILE_TOO_LARGE'}.get(str(e),'INVALID_AUDIO')
            raise Problem(code,422)
    finally:
        Path(path).unlink(missing_ok=True);await file.close()

@router.get('/workspaces')
def listing(request:Request): return {'workspaces':store(request).listing(owner(request)),'server_now':store(request).clock()}

@router.get('/workspaces/{wid}')
def get_workspace(wid:str,request:Request): return store(request).snapshot(owner(request),wid)

class Submission(BaseModel):
    voice_id:str
    job_request_id:str=Field(min_length=1,max_length=100)
    retry_of_job_id:str|None=None

@router.post('/workspaces/{wid}/jobs')
def submit(wid:str,body:Submission,request:Request):
    return store(request).submit(owner(request),wid,body.job_request_id,body.voice_id,body.retry_of_job_id)

@router.get('/requests/{rid}')
def reconcile(rid:str,request:Request): return store(request).request(owner(request),rid)

@router.delete('/workspaces/{wid}')
def delete(wid:str,request:Request): return store(request).delete(owner(request),wid)

@router.get('/workspaces/{wid}/audio/{aid}')
def asset(wid:str,aid:str,request:Request,download:bool=False):
    path,name=store(request).asset(owner(request),wid,aid)
    if not path.is_file():raise Problem('ASSET_UNAVAILABLE',404,True)
    return FileResponse(path,media_type='audio/wav',filename=name,content_disposition_type='attachment' if download else 'inline',headers={'Cache-Control':'no-store, private','X-Content-Type-Options':'nosniff'})

def install(app):
    app.include_router(router)
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request,exc):
        if request.url.path.startswith('/api/v2'):
            return JSONResponse({'error':{'code':'INVALID_REQUEST','retryable':False}},status_code=422)
        return await request_validation_exception_handler(request,exc)
    @app.exception_handler(Problem)
    async def problem(request,exc):
        return JSONResponse({'error':{'code':exc.code,'retryable':exc.retryable,**exc.extra}},status_code=exc.status,headers={'Cache-Control':'no-store'})
    @app.middleware('http')
    async def protection(request,call_next):
        path=request.url.path
        if path.startswith('/api/v2'):
            if request.method not in ('GET','HEAD','OPTIONS'):
                origin=request.headers.get('origin')
                if request.headers.get('sec-fetch-site')=='cross-site' or (origin and (urlsplit(origin).netloc!=request.url.netloc or urlsplit(origin).scheme!=request.url.scheme)):
                    return JSONResponse({'error':{'code':'UNAUTHORIZED','retryable':False}},status_code=403)
                size=request.headers.get('content-length')
                if size and size.isdigit() and int(size)>store(request).c['max_upload_bytes']+65536:
                    return JSONResponse({'error':{'code':'FILE_TOO_LARGE','retryable':False}},status_code=413)
            response=await call_next(request)
            response.headers['Cache-Control']='no-store, private'
            response.headers['Vary']='Cookie'
            return response
        return await call_next(request)
