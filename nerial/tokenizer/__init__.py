from typing import Protocol
import json
from ..architecture import ROOT

SPEC = ROOT/"tokenizer/byte.json"


class Codec(Protocol):
    vocab: int
    bos: int
    eos: int
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class ByteCodec:
    def __init__(self):
        cfg = json.loads(SPEC.read_text())
        if cfg.pop("codec") != "utf8-v1" or [cfg[k] for k in ("bos","sep","eos","pad","vocab")] != list(range(256,261)):
            raise ValueError("invalid byte spec")
        self.vocab, self.bos, self.eos = cfg["vocab"], cfg["bos"], cfg["eos"]

    def encode(self, text):
        return list(text.encode("utf8"))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf8",errors="replace")
