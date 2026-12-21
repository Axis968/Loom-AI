import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from nerial.distributed.engine import validate
from nerial.tools.checkpoint import verify, ASSET, ROOT, digest


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.r = dict(schema=1,model=ASSET["model"],seed=73,config=ASSET["config"],
                      initial_sha256=ASSET["sha256"],dataset_sha256=ASSET["dataset_sha256"],
                      tokenizer_sha256=ASSET["tokenizer_sha256"],source_sha256="s",
                      commit="c",dirty=False,verified=True,tokens=384,batch=1,optimizer="AdamW",
                      lr=0.0003,errors=[],device="cpu",precision="float32",
                      loss=[5.,4.,3.],seconds=2,tokens_per_second=192.)

    def test_contract(self):
        validate(self.r,"lead","c","s")
        for key,bad in (("commit","x"),("dirty",True),("source_sha256","x"),
                        ("tokens",128),("initial_sha256","x"),("verified",False),
                        ("seconds",0),("loss",[1.,float("nan"),1.])):
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate({**self.r,key:bad},"lead","c","s")

    def test_no_cpu_as_cuda(self):
        with self.assertRaises(ValueError):
            validate(self.r,"django","c","s")

    def test_frozen_bytes(self):
        self.assertEqual(digest(ROOT/"data/smoke.jsonl"),ASSET["dataset_sha256"])
        self.assertEqual(digest(ROOT/"tokenizer/byte.json"),ASSET["tokenizer_sha256"])

    def test_invalid_asset(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"initial.pt"
            p.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                verify(p)
