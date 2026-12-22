"""Public smoke tests using only synthetic generated data and temporary weights."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import train


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.vocab={s:i for i,s in enumerate([*train.MARKERS, "Exemple", "test", ".", "Oui", "Non"])}
        self.model=train.Model(len(self.vocab)+train.DYNAMIC)
        self.dir=tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root=Path(self.dir.name)
        self.base=self.root/"base"
        self.sha=train.save(self.base,self.model,self.vocab,{"schema":1,"weights_sha256":"synthetic"},{})

    def write_jsonl(self,name,records):
        file=self.root/name
        file.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
        return file

    def test_roundtrip_known_architecture_and_float_bytes(self):
        self.assertEqual(sum(p.numel() for p in train.Model(173+64).parameters()),164077)
        loaded,vocab,meta=train.load_model(self.base)
        self.assertEqual(vocab,self.vocab)
        self.assertEqual(meta["weights_sha256"],self.sha)
        for k,t in self.model.state_dict().items():
            self.assertTrue(torch.equal(t,loaded.state_dict()[k]))
        self.assertEqual(train.generate(self.model,self.vocab,["test"],5),
                         train.generate(loaded,vocab,["test"],5))
        with self.assertRaises(ValueError):
            train.load_model(self.base,release=True)

    def test_bad_checkpoint_is_rejected(self):
        weights=self.base/"weights.bin"
        data=weights.read_bytes()
        weights.write_bytes(data[:-4])
        with self.assertRaises(ValueError):
            train.load_model(self.base)
        weights.write_bytes(data)
        meta=self.base/"meta.json"
        m=json.loads(meta.read_text())
        m["tensors"][0]["offset"]=1
        meta.write_text(json.dumps(m))
        with self.assertRaises(ValueError):
            train.load_model(self.base)

    def test_causal_prefix_is_invariant(self):
        small=torch.tensor([[1,5,2]])
        big=torch.tensor([[1,5,2,6,7]])
        def hidden(ids):
            return self.model.blocks(self.model.emb(ids)+self.model.pos[:,:ids.shape[1]])
        torch.testing.assert_close(hidden(small), hidden(big)[:,:3], atol=1e-5, rtol=1e-5)

    def test_copy_only_terms_stay_dynamic_on_extension(self):
        dataset=[(["Exemple quartz"],"quartz","copie","1"),
                 (["Exemple origine"],"Oui nouveau.","explication","2")]
        model,vocab=train.extend(self.model,self.vocab,dataset,16,167,16,True)
        self.assertIn("nouveau",vocab)
        self.assertNotIn("quartz",vocab)
        old=self.model.emb.weight.detach()
        grown=model.emb.weight.detach()
        self.assertTrue(torch.equal(grown[:len(self.vocab)],old[:len(self.vocab)]))
        self.assertTrue(torch.equal(grown[len(vocab):],old[len(self.vocab):]))
        self.assertEqual(train.prompt(["Exemple quartz"],vocab)[1],{"quartz":len(vocab)})

    def test_overlap_guard_and_jsonl_parser(self):
        with self.assertRaisesRegex(ValueError,"duplicate"):
            train.require_disjoint([(["Écris un test."],"Oui","x","1")],
                                   [(["Écris un TEST ?"],"Non","x","2")])
        invalid=self.write_jsonl("bad.jsonl",[{"history":"bad","answer":"Oui"}])
        with self.assertRaisesRegex(ValueError,"invalid JSONL"):
            train.collect([invalid])

    def test_actual_gradient_updates_and_reopen(self):
        data=self.write_jsonl("fixture.jsonl",[
            {"history":["Exemple"],"answer":"Oui.","task":"reply","id":"a"},
            {"history":["test"],"answer":"Non.","task":"reply","id":"b"},
        ])
        out=self.root/"experiment"
        cli=["--base",str(self.base),"--new",str(data),"--out",str(out),
             "--steps","4","--batch","2","--threads","1"]
        # Synthetic weights are never passed off as the historical origin.
        with patch.object(train,"RELEASE_SHA",self.sha),contextlib.redirect_stdout(io.StringIO()):
            train.main(cli)
        m,v,meta=train.load_model(out/"final")
        self.assertGreater(meta["training"]["updated_weights"],0)
        self.assertNotEqual(meta["weights_sha256"],self.sha)
        self.assertEqual(meta["base_weights_sha256"],self.sha)
        self.assertEqual(list(meta["training"]["sources"]),["train:1"])
        self.assertTrue(all(math.isfinite(x["grad_norm"]) for x in json.loads((out/"curve.json").read_text())))
        self.assertEqual(hashlib.sha256((self.base/"weights.bin").read_bytes()).hexdigest(),self.sha)

if __name__=="__main__":
    unittest.main()
