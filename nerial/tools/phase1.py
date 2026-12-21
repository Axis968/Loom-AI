"""Fixed Sanity smoke protocol. Run from the repository root."""
import argparse
import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import time
import torch
from ..architecture import Config, LM, ROOT
from ..distributed import sha, source_sha
from ..tokenizer import ByteCodec, SPEC
from ..training import window, save, restore, update
from ..evaluation import check


def git(*args):
    try:
        return subprocess.check_output(["git",*args],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return None


def peak():
    if platform.system() == "Windows":
        class Counters(ctypes.Structure):
            _fields_ = [("size",ctypes.c_uint32),("faults",ctypes.c_uint32),("rss",ctypes.c_size_t),
                        ("rest",ctypes.c_size_t*7)]
        c = Counters()
        c.size = ctypes.sizeof(c)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),c.size):
            return c.rss
    return None


def dump(path, obj):
    with path.open("x", encoding="utf8") as file:
        json.dump(obj,file,allow_nan=False,indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda","xpu"],required=True)
    parser.add_argument("--precision",choices=["float32","bfloat16","float16"],default="float32")
    parser.add_argument("--shared",type=Path)
    parser.add_argument("--sha")
    a = parser.parse_args()
    if bool(a.shared)!=bool(a.sha):
        parser.error("--shared and --sha go together")
    out,d,p = a.out,a.device,a.precision
    from .checkpoint import verify
    if not a.shared:
        parser.error("official runs require --shared and --sha")
    verify(a.shared)
    commit = git("rev-parse","HEAD")
    if not commit or git("status","--porcelain") != "":
        parser.error("official runs require a clean Git checkout")
    out.mkdir(parents=True,exist_ok=False)
    c = Config.load("Sanity")
    data = ROOT/"data/smoke.jsonl"
    tok = sha(SPEC)
    seed = 73
    status = git("status","--porcelain")
    r = dict(schema=1,model=c.name,config=asdict(c),seed=seed,commit=commit,
             dirty=None if status is None else bool(status),source_sha256=source_sha(),
             tokenizer_sha256=tok,dataset_sha256=sha(data),initial_sha256=a.sha,
             python=platform.python_version(),torch=str(torch.__version__),os=platform.platform(),
             cuda=torch.version.cuda,xpu=getattr(torch.version,"xpu",None),device=d,precision=p,
             threads=4,optimizer="AdamW",lr=0.0003,batch=1,tokens=0,seconds=0,
             tokens_per_second=None,peak_device_bytes=None,loss=[],errors=[],verified=False)
    acc = None
    try:
        torch.set_num_threads(r["threads"])
        torch.manual_seed(seed)
        if d!="cpu":
            backend = getattr(torch,d)
            if not backend.is_available():
                backend.init()
                raise RuntimeError("unavailable "+d)
            acc = backend
            r["gpu"] = acc.get_device_name(0)
            r["total_bytes"] = acc.get_device_properties(0).total_memory
            if hasattr(acc,"mem_get_info"):
                try:
                    r["free_bytes"] = acc.mem_get_info()[0]
                except Exception as e:
                    r["memory_query_error"] = str(e)
            acc.reset_peak_memory_stats()
        codec = ByteCodec()
        if codec.vocab!=c.vocab or c.name!="Nerial-Sanity" or c.count()!=15099264:
            raise ValueError("fixed Sanity protocol")
        batch = window(data,codec,c.context).to(d)
        path = a.shared
        loaded = LM(c)
        restore(path,r["initial_sha256"],loaded,tok,seed)
        model = loaded.to(d)
        def setup(net):
            return (torch.optim.AdamW(net.parameters(),lr=r["lr"],foreach=False),
                    torch.amp.GradScaler(d,enabled=p=="float16",init_scale=128))
        opt, scaler = setup(model)
        for i in range(3):
            before = model.embed.weight.detach().clone()
            if acc:
                acc.synchronize()
            start = time.perf_counter()
            loss, norm = update(model,batch,opt,scaler,p)
            if acc:
                acc.synchronize()
            dt = time.perf_counter()-start
            r["seconds"] += dt
            r["tokens"] += c.context
            r["loss"].append(loss)
            r["tokens_per_second"] = r["tokens"]/r["seconds"]
            if torch.equal(before,model.embed.weight) or not all(torch.isfinite(w).all() for w in model.parameters()):
                raise ArithmeticError("unchanged or invalid parameters")
            with (out/"train.jsonl").open("a") as log:
                print(json.dumps(dict(step=i+1,tokens=r["tokens"],loss=loss,grad_norm=norm,
                                      seconds=dt,resumed=i==2)),file=log)
            if i==1:
                resume = out/"resume.pt"
                save(resume,model,tok,seed,2,opt,scaler)
                r["resume_sha256"] = sha(resume)
                del model,opt,scaler,loaded
                model = LM(c).to(d)
                opt,scaler = setup(model)
                if restore(resume,r["resume_sha256"],model,tok,seed,opt,scaler)!=2:
                    raise ValueError("step")
        dump(out/"evaluation.json",check(model,batch[:,:12]))
        if sha(path)!=r["initial_sha256"]:
            raise ValueError("changed checkpoint")
        r["verified"] = True
    except Exception as exc:
        r["errors"].append(repr(exc))
        raise
    finally:
        r["peak_process_bytes"] = peak()
        if acc:
            r["peak_device_bytes"] = acc.max_memory_allocated()
        dump(out/"benchmark.json",r)
        print(json.dumps(r))


if __name__=="__main__":
    main()
