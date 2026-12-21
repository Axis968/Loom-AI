"""Loom Distributed Engine v0: offline jobs, no network service or weight merging."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import uuid
from . import source_sha
from ..tools.checkpoint import TARGET, ASSET, verify

DEVICES = {"lead": ("cpu","xpu"), "django": ("cuda",), "simao": ("cuda",)}
MODES = ("float32","bfloat16","float16")


def revision():
    def git(*args):
        return subprocess.check_output(["git",*args],text=True).strip()
    if git("status","--porcelain"):
        raise ValueError("use a clean checkout")
    return git("rev-parse","HEAD")


def validate(r, role, commit, source):
    expected = dict(schema=1, model=ASSET["model"], seed=ASSET["seed"], config=ASSET["config"],
                    initial_sha256=ASSET["sha256"], dataset_sha256=ASSET["dataset_sha256"],
                    tokenizer_sha256=ASSET["tokenizer_sha256"], source_sha256=source,
                    commit=commit, dirty=False, verified=True, tokens=384, batch=1,
                    optimizer="AdamW", lr=0.0003, errors=[])
    for key,value in expected.items():
        if r.get(key)!=value or type(r.get(key)) is not type(value):
            raise ValueError(f"{role}: mismatch {key}")
    if r["device"] not in DEVICES[role] or r["precision"] not in MODES:
        raise ValueError("unexpected backend or precision")
    if len(r["loss"])!=3 or not all(math.isfinite(x) for x in r["loss"]):
        raise ValueError("invalid loss")
    if not (0 < r["seconds"] < math.inf and math.isclose(r["tokens_per_second"],384/r["seconds"])):
        raise ValueError("invalid throughput")


def collect(paths):
    commit, source = revision(), source_sha()
    rows = {}
    for folder in paths:
        job = json.loads((folder/"job.json").read_text())
        r = json.loads((folder/"benchmark.json").read_text())
        role = job["role"]
        validate(r,role,commit,source)
        if (job["commit"],job["precision"],job["device"])!=(commit,r["precision"],r["device"]):
            raise ValueError("job mismatch")
        if len(json.loads((folder/"evaluation.json").read_text())["generated"])!=8:
            raise ValueError("generation")
        steps = [json.loads(line) for line in (folder/"train.jsonl").read_text().splitlines()]
        if [x["step"] for x in steps]!=[1,2,3] or not steps[-1]["resumed"] or [x["loss"] for x in steps]!=r["loss"]:
            raise ValueError("invalid training log")
        key = (role,r["device"],r["precision"])
        if key in rows:
            raise ValueError("duplicate role/device/precision")
        rows[key] = {k:r[k] for k in ("device","precision","tokens_per_second","peak_device_bytes","loss")}
        rows[key]["role"] = role
    return dict(commit=commit,source_sha256=source,results=list(rows.values()),
                missing_fp32=[k for k in DEVICES if not any(a==k and p=="float32" for a,_,p in rows)])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action",required=True)
    job = sub.add_parser("run")
    job.add_argument("role",choices=DEVICES)
    job.add_argument("--device",required=True)
    job.add_argument("--precision",choices=MODES,default="float32")
    job.add_argument("--checkpoint",type=Path,default=TARGET)
    sub.add_parser("collect").add_argument("folders",nargs="+",type=Path)
    a = parser.parse_args()
    if a.action=="collect":
        print(json.dumps(collect(a.folders),indent=2))
        return
    if a.device not in DEVICES[a.role]:
        parser.error("device forbidden for role")
    commit = revision()
    verify(a.checkpoint)
    dest = Path("runs")/f"{a.role}-{a.device}-{a.precision}-{uuid.uuid4().hex[:12]}"
    print(dest,flush=True)
    result = subprocess.run([sys.executable,"-m","nerial.tools.phase1",str(dest),
                             "--device",a.device,"--precision",a.precision,
                             "--shared",str(a.checkpoint),"--sha",ASSET["sha256"]])
    if dest.exists():
        with (dest/"job.json").open("x") as f:
            json.dump(dict(role=a.role,commit=commit,precision=a.precision,device=a.device),f)
    result.check_returncode()
    print(json.dumps(collect([dest]),indent=2))


if __name__=="__main__":
    main()
