import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from dataclasses import replace
import torch
from nerial.architecture import Config, LM, rope, ROOT
from nerial.tokenizer import ByteCodec
from nerial.training import save, restore, update, window
from nerial.distributed import sha
from nerial.inference import generate


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(73)
        self.c = Config("tiny",32,2,4,2,64)
        self.m = LM(self.c)
        self.x = torch.randint(0,260,(2,13))

    def test_counts(self):
        for name,n in zip(("Sanity","Validation","Base"),(15099264,126060288,504052480)):
            c = Config.load(name)
            with torch.device("meta"):
                model = LM(c)
            self.assertEqual(sum(p.numel() for p in model.parameters()),n)
            self.assertEqual(c.count(),n)
            self.assertIs(model.head.weight,model.embed.weight)

    def test_dimensions(self):
        self.assertEqual(self.m(self.x).shape,(2,13,260))
        with self.assertRaises(ValueError):
            self.m(self.x.repeat(1,10))

    def test_config(self):
        for kwargs in (dict(h=3),dict(k=3),dict(context=127),dict(context=8193)):
            with self.assertRaises(ValueError):
                replace(self.c,**kwargs)
        c = replace(self.c,context=8192,tie=False,vocab=300)
        self.assertEqual(c.count(),sum(p.numel() for p in LM(c).parameters()))

    def test_causal(self):
        other = self.x.clone()
        other[:,6:] = 0
        torch.testing.assert_close(self.m(self.x)[:,:6],self.m(other)[:,:6])

    def test_rope(self):
        x = torch.randn(2,4,13,8)
        y = rope(x,self.m.rotation(torch.arange(13)))
        torch.testing.assert_close(x[:,:,0],y[:,:,0])
        torch.testing.assert_close(x.norm(dim=-1),y.norm(dim=-1))
        self.assertFalse(torch.equal(x,y))

    def test_attention(self):
        ref = LM(replace(self.c,attention="math"))
        ref.load_state_dict(self.m.state_dict())
        torch.testing.assert_close(ref(self.x),self.m(self.x))

    def test_cache(self):
        self.m.eval()
        _,past = self.m(self.x[:,:8],cache=True)
        self.assertEqual(past[0][0].shape,(2,2,8,8))
        y,_ = self.m(self.x[:,8:],past,cache=True)
        torch.testing.assert_close(y,self.m(self.x)[:,8:])

    def test_generation(self):
        self.m.eval()
        y = self.x
        for _ in range(4):
            y = torch.cat((y,self.m(y)[:,-1].argmax(-1,True)),1)
        self.assertTrue(torch.equal(y,generate(self.m,self.x,4)))

    def test_seed(self):
        torch.manual_seed(73)
        self.assertTrue(torch.equal(self.m(self.x),LM(self.c)(self.x)))

    def test_checkpoint_grad(self):
        other = LM(replace(self.c,checkpoint=True))
        other.load_state_dict(self.m.state_dict())
        for m in (other,self.m):
            m(self.x).sum().backward()
        for a,b in zip(other.parameters(),self.m.parameters()):
            torch.testing.assert_close(a.grad,b.grad)

    def test_resume(self):
        def setup(m):
            return torch.optim.AdamW(m.parameters()),torch.amp.GradScaler("cpu",enabled=False)
        opt,s = setup(self.m)
        update(self.m,self.x,opt,s,"float32")
        with TemporaryDirectory() as td:
            p = Path(td)/"resume.pt"
            save(p,self.m,"tok",73,1,opt,s)
            other = LM(self.c)
            o,t = setup(other)
            with self.assertRaises(ValueError):
                restore(p,"bad",other,"tok",73,o,t)
            with self.assertRaises(ValueError):
                restore(p,sha(p),other,"wrong",73,o,t)
            self.assertEqual(restore(p,sha(p),other,"tok",73,o,t),1)
            for m,op,sc in ((self.m,opt,s),(other,o,t)):
                update(m,self.x,op,sc,"float32")
            for a,b in zip(other.parameters(),self.m.parameters()):
                self.assertTrue(torch.equal(a,b))

    def test_data(self):
        codec = ByteCodec()
        self.assertEqual(codec.decode(codec.encode("Nérial")), "Nérial")
        self.assertEqual(window(ROOT/"data/smoke.jsonl",codec,128).shape,(1,129))
