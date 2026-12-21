"""Offline exchange only. Never average checkpoints."""
import hashlib
from pathlib import Path
from ..architecture import ROOT


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_sha():
    digest = hashlib.sha256()
    for folder in ("architecture","training","inference","tokenizer","evaluation",
                   "distributed","configs","data","tests","tools"):
        for p in sorted((ROOT/folder).glob("*")):
            if p.suffix in (".py",".json",".jsonl"):
                digest.update(p.relative_to(ROOT).as_posix().encode()+b"\0"+sha(p).encode())
    return digest.hexdigest()
