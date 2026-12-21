#!/usr/bin/env python3
"""Run the historical training recipe using only explicitly provided local assets."""
from pathlib import Path
import argparse
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True,help="Local Dialogue B (directory with meta.json/weights.bin)")
    p.add_argument("--train",nargs="+",type=Path,required=True,help="Stage one training JSONL files, ordered")
    p.add_argument("--replay",type=Path,required=True,help="Explicit local rehearsal set")
    p.add_argument("--scope",type=Path,required=True,help="Additional stage two training JSONL")
    p.add_argument("--specialize",type=Path,required=True,help="Stage two context-specialization JSONL")
    p.add_argument("--dev",type=Path,help="Optional local development JSONL; never provide the blind test")
    p.add_argument("--output",type=Path,required=True,help="New directory for all results")
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    for source in [*a.train, a.replay, a.scope, a.specialize, *([a.dev] if a.dev else [])]:
        if not source.is_file():
            raise SystemExit(f"Missing local dataset: {source.name}")
    dest = a.output
    dest.mkdir(parents=True,exist_ok=False)
    report = ["--dev", a.dev] if a.dev else []

    def run(knobs):
        subprocess.run([sys.executable,"-B",str(here/"train.py"),*map(str,knobs)],check=True)

    run(["--base",a.base,"--new",*a.train,"--replay",a.replay,*report,
         "--out",dest/"robust","--extend-vocab",1000,"--extend-input",440,"--steps",6300,"--save-every",2100,
         "--threads",3,"--batch",36,"--lr",.00115,"--replay-pct",30,"--copy-safe","--task-balance",.55])
    run(["--base",a.base,"--resume",dest/"robust"/"step-2100","--new",*a.train,a.scope,
         "--replay",a.replay,"--specialize",a.specialize,"--specialize-pct",35,*report,
         "--out",dest/"union","--steps",1700,"--save-every",850,"--threads",2,
         "--batch",32,"--lr",.00049,"--replay-pct",25,"--task-balance",.55])
    print("Selected recipe boundary: union/step-850, not union/final")

if __name__=="__main__":
    main()
