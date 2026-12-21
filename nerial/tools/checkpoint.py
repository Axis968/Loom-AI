"""Fetch the official asset, or validate an existing local copy."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT/"checkpoints.json").read_text())
ASSET = INDEX["assets"][0]
TARGET = ROOT.parent/"runs"/"official"/"initial.pt"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path):
    if path.stat().st_size != ASSET["bytes"] or digest(path) != ASSET["sha256"]:
        raise ValueError("initial.pt size or SHA-256 mismatch")
    for file, key in [("tokenizer/byte.json","tokenizer_sha256"),("data/smoke.jsonl","dataset_sha256")]:
        if digest(ROOT/file) != ASSET[key]:
            raise ValueError("input mismatch: "+file)
    if json.loads((ROOT/"configs/Sanity.json").read_text()) != ASSET["config"]:
        raise ValueError("configuration mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",type=Path)
    args = parser.parse_args()
    path = args.verify or TARGET
    if not args.verify and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            subprocess.run(["gh","release","download",INDEX["tag"],"--repo",INDEX["repo"],
                            "--pattern",ASSET["file"],"--dir",temp],check=True)
            candidate = Path(temp)/ASSET["file"]
            verify(candidate)
            path.hardlink_to(candidate)
    verify(path)
    print(path,ASSET["sha256"])


if __name__=="__main__":
    main()
