#!/usr/bin/env python3
"""Nerial 9B: offline, one-slot AB/BA bench for b13721. No installs, writes no weights."""
import argparse, csv, ctypes as C, hashlib, http.client, json, os, re, secrets, socket, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
from contextlib import contextmanager, closing
from io import BytesIO
SHA='03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'
CLOCK=time.monotonic
SYSTEM="Tu es Nérial, un assistant local. Réponds en français et respecte exactement la consigne."
def hfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def save(p,v):
    q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8'); q.replace(p)
def sse(lines,start):
    first=None; chunks=[]; ids=[]; final=None
    for line in lines:
        if not line.startswith(b'data:'): continue
        raw=line[5:].strip()
        if raw==b'[DONE]': continue
        d=json.loads(raw)
        if 'error' in d: raise RuntimeError(str(d['error']))
        part=d.get('content','')
        if part and first is None: first=(CLOCK()-start)*1000
        chunks.append(part)
        it=d.get('tokens',[])
        if not isinstance(it,list) or not all(type(t) is int for t in it): raise ValueError('invalid native token IDs')
        ids.extend(it)
        if d.get('stop') is True: final=d; break
    if final is None: raise ValueError('incomplete SSE')
    tm=final.get('timings') or {}
    n=tm.get('predicted_n'); ms=tm.get('predicted_ms')
    if n is None or ms is None: raise ValueError('missing final b13721 timings')
    return dict(text=''.join(chunks),ids=ids,first_visible_ms=first,total_ms=(CLOCK()-start)*1000,
                predicted_n=n,decode_ms=ms,decode_tps=n*1000/ms if ms>0 else None,
                prompt_n=tm.get('prompt_n'),prompt_ms=tm.get('prompt_ms'),cached=tm.get('cache_n'),
                slot_tokens=final.get('tokens_cached'),stop=final.get('stop_type'),truncated=final.get('truncated'))
def call(port,key,path,data=None,timeout=90,stream=False):
    begin=CLOCK()
    with closing(http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)) as conn:
        conn.request('GET' if data is None else 'POST',path,None if data is None else json.dumps(data).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        with conn.getresponse() as r:
            if r.status!=200: raise RuntimeError(f'{path} HTTP {r.status}: {r.read(500)!r}')
            return sse(r,begin) if stream else json.load(r)
def stat_win(proc):
    if os.name!='nt': return {}
    from ctypes import wintypes as W
    class PMC(C.Structure):
        _fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(s,C.c_size_t) for s in ('peak_ws','ws','qpp','qp','qnpp','qnp','pagefile','peak_pagefile','private')]
    k=C.WinDLL('kernel32',use_last_error=True)
    f=k.K32GetProcessMemoryInfo; f.argtypes=[W.HANDLE,C.POINTER(PMC),W.DWORD]; f.restype=W.BOOL
    m=PMC(); m.cb=C.sizeof(m); h=W.HANDLE(int(proc._handle))
    res={}
    if f(h,C.byref(m),m.cb): res={'peak_ws_bytes':m.peak_ws,'working_set_bytes':m.ws,'private_bytes':m.private}
    times=[W.FILETIME() for _ in range(4)]; g=k.GetProcessTimes; g.argtypes=[W.HANDLE]+[C.POINTER(W.FILETIME)]*4; g.restype=W.BOOL
    if g(h,*[C.byref(t) for t in times]): res['cpu_s']=sum((t.dwHighDateTime<<32)+t.dwLowDateTime for t in times[2:])*1e-7
    return res
def gpu_sampler(pid,fn):
    # Optional WDDM per-process sample in a separate observer; use identically for A/B.
    script=("$ErrorActionPreference='Stop'; while($true){"
      "$r=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop | Where-Object {$_.Name -like 'pid_"+str(pid)+"_*'});"
      "if($r.Count){ $d=[double](($r|Measure-Object -Property DedicatedUsage -Sum).Sum);"
      "$s=[double](($r|Measure-Object -Property SharedUsage -Sum).Sum);"
      "[Console]::WriteLine(('{0},{1},{2}' -f [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(),[long]$d,[long]$s)) }; Start-Sleep -Milliseconds 750 }")
    return subprocess.Popen(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],stdout=fn,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def kill(proc):
    if proc.poll() is None:
        try: proc.terminate(); proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
    proc.wait()
@contextmanager
def engine(a,mode,run):
    cache=mode=='cache'
    with socket.socket() as sock: sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    key=secrets.token_urlsafe(24)
    args=[str(a.server),'-m',str(a.model),'--host','127.0.0.1','--port',str(port),'--offline','--no-webui','--no-context-shift','--parallel','1','--ctx-size',str(a.context),'--reasoning','auto','--reasoning-format','deepseek','--jinja','--threads',str(a.threads),'--cache-prompt' if cache else '--no-cache-prompt','--ctx-checkpoints','2' if cache else '0','--cache-ram','0','--no-warmup']
    if a.backend=='cpu': args+=['--device','none','-ngl','0']
    elif a.backend=='tuned': args+=['--device','Vulkan0','-ngl','auto','--fit','on','--fit-target','1024','-b','512','-ub','128','-fa','auto','--poll','0','--poll-batch','0']
    args+=['-lv','4']
    env={k:v for k,v in os.environ.items() if not k.startswith(('LLAMA_','GGML_'))};env['LLAMA_API_KEY']=key
    with (a.out/(run+'.server.log')).open('wb') as log:
        begin=CLOCK()
        p=subprocess.Popen(args,cwd=str(a.server.parent),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        guard=threading.Timer(a.run_timeout,lambda: p.kill() if p.poll() is None else None);guard.daemon=True;guard.start()
        gp=None; gf=None
        try:
            while True:
                if p.poll() is not None: raise RuntimeError(f'engine stopped ({p.returncode}); see {run}.server.log')
                if CLOCK()-begin>a.load_timeout: raise TimeoutError('model loading')
                try:
                    models=call(port,key,'/v1/models',timeout=2)
                    if any(a.model.stem in x.get('id','') or a.model.name in x.get('id','') for x in models.get('data',[])): break
                except (OSError,ValueError,RuntimeError,http.client.HTTPException): pass
                time.sleep(.25)
            elapsed=CLOCK()-begin
            if a.gpu_sample and os.name=='nt':
                gf=(a.out/(run+'.gpu.csv')).open('wb')
                try: gp=gpu_sampler(p.pid,gf)
                except OSError: pass
            yield p,port,key,elapsed,args
        finally:
            guard.cancel()
            if gp is not None: kill(gp)
            if gf is not None: gf.close()
            kill(p)
def chat_rows():
    m=lambda role,content:{'role':role,'content':content}
    base=[m('system',SYSTEM)]
    u=lambda s:m('user',s); b=lambda s:m('assistant',s)
    # Frozen shared input history in both conditions; don't feed one model's errors into the other's prompts.
    brief='Archives du dépôt : '+''.join(f'Lot {i} : rangée {i%7+1}, bac {i%11+1}. ' for i in range(1,33))
    q1=u(brief+'La clé de la caisse est AZUR. Quel est le code de la caisse ? Réponds seulement par le code.')
    q2=u('Correction : le code est maintenant AMBRE. Réponds seulement par le nouveau code.')
    q3=u('Quel est le dernier code de la caisse ? Réponds seulement par le code.')
    return [('cold_copy',base+[u("Réponds uniquement par le mot violet.")],'violet'),
            ('warm_generation',base+[u("Explique en français, en deux courts paragraphes, comment le gel se forme sur une fenêtre.")],None),
            ('cold_prefix',base+[q1],'AZUR'),('follow_correction',base+[q1,b('AZUR'),q2],'AMBRE'),
            ('follow_memory',base+[q1,b('AZUR'),q2,b('AMBRE'),q3],'AMBRE'),
            ('topic_switch',base+[u('Calcule 17 moins 9. Réponds uniquement par le nombre.')],'8')]
def norm(s): return s.strip().casefold()
def main(a):
    if a.selftest:
        mock=[{'content':'É','tokens':[42],'stop':False},{'stop':True,'content':'','timings':{'predicted_n':1,'predicted_ms':80,'prompt_n':7,'prompt_ms':60}}]
        r=sse(BytesIO(b''.join(b'data: '+json.dumps(x).encode()+b'\n\n' for x in mock)),CLOCK());assert r['ids']==[42] and r['text']=='É' and r['decode_tps']==12.5
        try: sse(BytesIO(b''),CLOCK())
        except ValueError: pass
        else: raise AssertionError('truncated SSE accepted')
        assert len(chat_rows())==6;print('Self-test OK: parser, loss of stream, FR fixtures; no model executed.');return
    if not a.server or not a.model or not a.out: raise ValueError('--server --model --out required')
    a.server=a.server.resolve(strict=True);a.model=a.model.resolve(strict=True)
    if a.out.exists(): raise ValueError('--out must be a NEW path')
    if a.rounds<1 or a.context<4096 or a.tokens<8 or a.threads<1: raise ValueError('invalid size')
    sha=hfile(a.model)
    if sha!=SHA: raise ValueError('checkpoint is not the verified local GGUF (hash mismatch)')
    a.out.mkdir(parents=True)
    rep={'model_sha256':sha,'model_bytes':a.model.stat().st_size,'exe_sha256':hfile(a.server),'backend_requested':a.backend,'ctx':a.context,'threads':a.threads,'rows':[],'runs':[],'comparison':[],'note':'No power sensor. Working set includes shared mappings. Q&A is a smoke test, not a held-out evaluation. Cold means process cold, not OS file cache cold.'}
    try:
        for pair in range(a.rounds):
            order=(['cache','reference'] if pair%2==0 else ['reference','cache']) if a.mode=='both' else [a.mode]
            for mode in order:
                run=f'{pair+1:02d}-{mode}';print('Launching '+run,flush=True)
                with engine(a,mode,run) as (proc,port,key,elapsed,args):
                    rec={'id':run,'load_s':elapsed,'ready_memory':stat_win(proc),'flags':args[3:]};rep['runs'].append(rec)
                    for name,turns,expected in chat_rows():
                        rendered=call(port,key,'/apply-template',{'messages':turns,'chat_template_kwargs':{'enable_thinking':False}},a.request_timeout)['prompt']
                        inp=call(port,key,'/tokenize',{'content':rendered,'add_special':True,'parse_special':True},a.request_timeout)['tokens']
                        t=CLOCK()
                        old=len(call(port,key,'/tokenize',{'content':rendered,'parse_special':True},a.request_timeout)['tokens'])
                        old_ms=(CLOCK()-t)*1000
                        t=CLOCK()
                        try:
                            fast=call(port,key,'/v1/chat/completions/input_tokens',{'messages':turns,'chat_template_kwargs':{'enable_thinking':False}},a.request_timeout)['input_tokens']
                        except (RuntimeError,KeyError): fast=None
                        fast_ms=(CLOCK()-t)*1000
                        payload={'prompt':inp,'temperature':0,'seed':42,'stream':True,'n_predict':a.tokens,'return_tokens':True,'cache_prompt':mode=='cache','id_slot':0}
                        st=stat_win(proc);r=call(port,key,'/completion',payload,a.request_timeout,True);end=stat_win(proc)
                        r.update(count_old=old,count_fast=fast,count_old_tokenize_ms=old_ms,count_fast_ms=fast_ms,pair=pair+1,mode=mode,case=name,logical_input_n=len(inp),input_sha256=hashlib.sha256(json.dumps(inp).encode()).hexdigest(),cpu_s=(end['cpu_s']-st['cpu_s']) if 'cpu_s' in st and 'cpu_s' in end else None,**{k:v for k,v in end.items() if k!='cpu_s'})
                        r['correct']=norm(r['text'])==norm(expected) if expected is not None else None
                        rep['rows'].append(r);save(a.out/'report.json',rep);print(f"{name}: {r['predicted_n']} tokens, {r['decode_tps']} tok/s; {r['first_visible_ms']} ms; correctness {r['correct']}",flush=True)
                    rec['end']=stat_win(proc)
                gp=a.out/(run+'.gpu.csv')
                if gp.is_file():
                    samples=[list(map(int,l.split(','))) for l in gp.read_text(encoding='ascii').splitlines() if re.fullmatch(r'\d+,\d+,\d+',l)]
                    rec['gpu_samples']=len(samples);rec['sampled_gpu_dedicated_peak_bytes']=max((v[1] for v in samples),default=None);rec['sampled_gpu_shared_peak_bytes']=max((v[2] for v in samples),default=None)
            if a.mode=='both':
                for name,_,_ in chat_rows():
                    aa,bb=[next(r for r in rep['rows'] if r['pair']==pair+1 and r['case']==name and r['mode']==m) for m in ['reference','cache']]
                    rep['comparison'].append(dict(pair=pair+1,case=name,identical_input=aa['input_sha256']==bb['input_sha256'],identical_visible=aa['text']==bb['text'],identical_emitted_ids=aa['ids']==bb['ids'] if aa['ids'] and bb['ids'] else None,identical_stop=aa['stop']==bb['stop'],ttft_before_ms=aa['first_visible_ms'],ttft_after_ms=bb['first_visible_ms']))
    except BaseException as e:
        rep['failed']=type(e).__name__+': '+str(e);raise
    finally:
        save(a.out/'report.json',rep)
        if rep['rows']:
            rows=[{k:v for k,v in r.items() if k not in ('ids','text')} for r in rep['rows']]
            with (a.out/'measurements.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=sorted({k for r in rows for k in r}));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--server',type=Path);p.add_argument('--model',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--context',type=int,default=16384);p.add_argument('--threads',type=int,default=6);p.add_argument('--tokens',type=int,default=48)
    p.add_argument('--rounds',type=int,default=2);p.add_argument('--mode',choices=['both','reference','cache'],default='both');p.add_argument('--backend',choices=['auto','cpu','tuned'],default='auto')
    p.add_argument('--gpu-sample',action='store_true');p.add_argument('--load-timeout',type=int,default=150);p.add_argument('--request-timeout',type=int,default=120);p.add_argument('--run-timeout',type=int,default=360)
    p.add_argument('--selftest',action='store_true');main(p.parse_args())
