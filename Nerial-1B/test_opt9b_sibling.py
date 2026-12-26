"""Run: python -m unittest -v test_opt9b.py (standard library; no GGUF needed)."""
from contextlib import contextmanager, ExitStack, redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import io
import os
import sys
from types import ModuleType
import unittest
from unittest.mock import patch
import moteur_9b_opti as m


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.native = 40
        self.legacy = 40
        def post(path, body):
            self.events.append(path)
            if path.endswith("input_tokens"):
                if isinstance(self.native, Exception): raise self.native
                return dict(input_tokens=self.native)
            return dict(prompt="test") if path == "/apply-template" else dict(tokens=[0]*self.legacy)
        self.counter = m._TokenCount(post, True)
        self.payload = dict(chat_template_kwargs=dict(enable_thinking=False),
                            messages=[{}, {}], max_tokens=384)

    def test_validate_shape_before_one_call(self):
        self.assertEqual(self.counter(self.payload, 16384), 40)
        self.assertEqual(self.events, ["/v1/chat/completions/input_tokens", "/apply-template", "/tokenize"])
        self.events.clear()
        self.assertEqual(self.counter(self.payload, 16384), 40)
        self.assertEqual(self.events, ["/v1/chat/completions/input_tokens"])
        self.payload["messages"].append({})
        self.events.clear()
        self.assertEqual(self.counter(self.payload, 16384), 40)
        self.assertIn("/tokenize", self.events)

    def test_wrong_count_or_shape_disables_candidate(self):
        for result in (41, 0, "40", True, None, ValueError("unavailable")):
            with self.subTest(result=result):
                self.setUp()
                self.native = result
                self.assertEqual(self.counter(self.payload,16384), 40)
                self.assertFalse(self.counter.enabled)
                self.events.clear()
                self.assertEqual(self.counter(self.payload,16384), 40)
                self.assertEqual(self.events, ["/apply-template","/tokenize"])

    def test_near_boundary_counts_exactly(self):
        self.counter(self.payload,16384)
        self.events.clear()
        self.native = 41
        self.assertEqual(self.counter(self.payload,500),40)
        self.assertFalse(self.counter.enabled)
        self.assertIn("/tokenize", self.events)

    def test_periodic_revalidation(self):
        for i in range(15): self.counter(self.payload,16384)
        self.native=42
        self.assertEqual(self.counter(self.payload,16384),40)
        self.assertFalse(self.counter.enabled)


class FakeServer(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply(b'{"data":[{"id":"test-model"}]}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.captured.append((self.path, body))
        if self.path == "/slots/0?action=erase":
            if self.server.slot_dir is None:
                self.send_error(501,"Start with --slot-save-path")
                return
            response = {"id_slot":0, "n_erased":20} if not self.server.bad_erase else {"erreur":"invalide"}
        elif self.path.endswith("/input_tokens"): response={"input_tokens":20}
        elif self.path=="/apply-template": response={"prompt":"plain"}
        elif self.path=="/tokenize": response={"tokens":[0]*20}
        else:
            assert self.path=="/v1/chat/completions"
            chunk={"choices":[{"delta":{"content":"test answer"},"finish_reason":"stop"}]}
            return self.reply(b"data: "+json.dumps(chunk).encode()+b"\n\ndata: [DONE]\n\n")
        self.reply(json.dumps(response).encode())

@contextmanager
def process_fixture(prefix_cache=False, fast_count=False, checkpoints=0, bad_erase=False):
    captured=[]
    cli=[]
    class Process:
        def __init__(self, args, **kw):
            cli.extend(args)
            port=int(args[args.index("--port")+1])
            self.httpd=ThreadingHTTPServer(("127.0.0.1",port),FakeServer)
            self.httpd.captured=captured
            self.httpd.bad_erase=bad_erase
            self.httpd.slot_dir = args[args.index("--slot-save-path")+1] if "--slot-save-path" in args else None
            self.shell=threading.Thread(target=self.httpd.serve_forever,
                                        kwargs={"poll_interval":.01}, daemon=True)
            self.shell.start(); self.stopped=False
        def poll(self): return 0 if self.stopped else None
        def kill(self):
            self.httpd.shutdown(); self.httpd.server_close(); self.stopped=True
        def wait(self): self.shell.join(timeout=3)
    @contextmanager
    def job(): yield lambda p: None
    with tempfile.TemporaryDirectory() as d, ExitStack() as st:
        f=Path(d)/"test-model.gguf"; f.write_bytes(b"fixture")
        for a,b in (("MODEL", f),("SHA",hashlib.sha256(b"fixture").hexdigest()),("job_windows",job)):
            st.enter_context(patch.object(m,a,b))
        st.enter_context(patch.object(m.subprocess,"Popen",Process))
        st.enter_context(patch.object(m.subprocess,"CREATE_NO_WINDOW",0,create=True))
        gen=st.enter_context(m.moteur(context=16384,prefix_cache=prefix_cache,fast_count=fast_count,checkpoints=checkpoints))
        yield gen,captured,cli

class RoundTripTests(unittest.TestCase):
    def test_reference_no_cache(self):
        with process_fixture() as (gen,calls,args):
            self.assertIn("--no-cache-prompt",args)
            self.assertNotIn("--slot-save-path",args)
            answer,status=gen([],"Bonjour",32,fit=True)
            self.assertEqual((answer,status), ("test answer",-1))
            self.assertEqual([x for x,y in calls],["/apply-template","/tokenize","/v1/chat/completions"])
            self.assertFalse(calls[-1][1]["cache_prompt"])

    def test_only_exact_same_session_continuation_can_reuse(self):
        with process_fixture(True,True,checkpoints=2) as (gen,calls,args):
            self.assertIn("--cache-prompt",args)
            self.assertEqual(args[args.index("--ctx-checkpoints")+1],"2")
            self.assertEqual(args[args.index("--cache-ram")+1],"0")
            history=[]
            for key,question,reuse in (("one","q1",False),("one","q2",True),
                                       ("two","q3",False),(None,"q4",False)):
                a,_=gen(history,question,32,session_key=key,fit=True)
                self.assertEqual(calls[-1][1]["cache_prompt"],reuse)
                history.append((question,a))
            gen([],"reset",32,session_key="one",fit=True)
            self.assertFalse(calls[-1][1]["cache_prompt"])
            self.assertEqual(sum(p == "/slots/0?action=erase" for p,_ in calls),3)

    def test_explicit_reset_clears_slot_and_disables_reuse(self):
        with process_fixture(True,checkpoints=2) as (gen,calls,args):
            answer,_=gen([],"start",32,session_key="s")
            gen.reset_cache()
            self.assertEqual(calls[-1][0],"/slots/0?action=erase")
            before=len(calls)
            gen.reset_cache()
            self.assertEqual(len(calls),before)
            gen([("start",answer)],"continue",32,session_key="s")
            self.assertFalse(calls[-1][1]["cache_prompt"])

    def test_ephemeral_slot_directory_empty_and_removed(self):
        with process_fixture(True,checkpoints=2) as (gen,calls,args):
            slot_dir=Path(args[args.index("--slot-save-path")+1])
            self.assertTrue(slot_dir.is_dir())
            self.assertEqual(list(slot_dir.iterdir()),[])
            gen([],"start",32,session_key="s")
            gen.reset_cache()
            self.assertEqual(list(slot_dir.iterdir()),[])
            self.assertEqual(calls[-1][0],"/slots/0?action=erase")
            self.assertTrue(all("?action=save" not in p and "?action=restore" not in p for p,_ in calls))
        self.assertFalse(slot_dir.exists())

    def test_unexpected_slot_files_fail_closed(self):
        with process_fixture(True,checkpoints=2) as (gen,calls,args):
            slot_dir=Path(args[args.index("--slot-save-path")+1])
            gen([],"start",32,session_key="s")
            # Deliberately create a fixture, never a real transcript.
            (slot_dir/"unexpected.fixture").write_text("no data")
            before=len(calls)
            with self.assertRaises(RuntimeError):
                gen.reset_cache()
            self.assertEqual(len(calls),before)
        self.assertFalse(slot_dir.exists())

    def test_bad_erase_stops_before_generation(self):
        with process_fixture(True,checkpoints=2,bad_erase=True) as (gen,calls,args):
            gen([],"start",32,session_key="a")
            with self.assertRaises(RuntimeError):
                gen([],"new",32,session_key="b")
            self.assertEqual(calls[-1][0],"/slots/0?action=erase")
            self.assertEqual(sum(p=="/v1/chat/completions" for p,_ in calls),1)

    def test_checkpoint_bounds(self):
        for enabled,count in [(True,3),(True,-1),(True,True),(True,1.0),(False,2)]:
            with self.subTest(enabled=enabled,count=count):
                with self.assertRaises(ValueError):
                    with m.moteur(prefix_cache=enabled,checkpoints=count): pass

    def test_branch_and_changed_prompt_disable_reuse(self):
        with process_fixture(True) as (gen,calls,args):
            a,_=gen([],"a",32,session_key="s")
            gen([("a",a)],"b",32,session_key="s",instruction="instruction modifiée")
            self.assertFalse(calls[-1][1]["cache_prompt"])
            gen([("a",a)],"different on other branch",32,session_key="s")
            self.assertFalse(calls[-1][1]["cache_prompt"])

    def test_guard_does_not_commit_on_failed_request(self):
        g=m._PrefixGuard(); turns=[{"role":"system","content":"s"},{"role":"user","content":"q"}]
        tail=turns+[{"role":"assistant","content":"a"},{"role":"user","content":"q2"}]
        g.commit("id",1,turns,"a")
        self.assertTrue(g.begin("id",1,tail))
        self.assertFalse(g.begin("id",1,tail))

class CLIWiringTests(unittest.TestCase):
    def run_console(self, cache, device="cpu"):
        # Stub the non-model helpers only. Execute the real argument parser,
        # launcher, dialogue loop and reset handler with an injected engine.
        helpers = {}
        for name,attrs in (
            ("outils",{"calcul":lambda _:"0","verifier":lambda *args:None}),
            ("voix",{"lire":lambda _ : None}),
            ("atelier_code",{"instruction":lambda *args : ""}),
        ):
            module = ModuleType(name)
            module.__dict__.update(attrs)
            helpers[name]=module
        startup=[]
        generations=[]
        resets=[]
        argv=["nerial_chat_opti.py","--modele","9b","--device",device]
        if cache: argv.append("--cache-prefixe")
        @contextmanager
        def fake_engine(**options):
            startup.append(options)
            def generate(history, q, *args, **kw):
                generations.append((len(history),q,kw))
                if args and callable(args[-1]): args[-1]("test answer")
                return "test answer",-1
            generate.reset_cache=lambda: resets.append(True)
            yield generate
        with patch.dict(sys.modules, helpers), patch.object(m,"moteur",fake_engine), \
                patch.object(sys,"argv",argv), patch("builtins.input",side_effect=["q1","q2","/neuf","q3","q4","/quitter"]), \
                redirect_stdout(io.StringIO()):
            import importlib.util
            spec=importlib.util.spec_from_file_location("cli_test_module","nerial_chat_opti.py")
            module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            self.assertEqual(module.main(),0)
        return startup,generations,resets

    def test_console_explicit_eco_and_reset_identity(self):
        startup,generations,resets=self.run_console(True)
        self.assertEqual(startup,[{"cpu":True,"context":16384,"prefix_cache":True,"checkpoints":2}])
        self.assertEqual(resets,[True])
        self.assertEqual([x[0] for x in generations],[0,1,0,1])
        ids=[x[2]["session_key"] for x in generations]
        self.assertTrue(ids[0]); self.assertEqual(ids[0],ids[1])
        self.assertTrue(ids[2]); self.assertEqual(ids[2],ids[3])
        self.assertNotEqual(ids[0],ids[2])
        self.assertTrue(all(x[2]["fit"] for x in generations))

    def test_console_default_is_unchanged(self):
        startup,generations,resets=self.run_console(False)
        self.assertEqual(startup,[{"cpu":True,"context":16384}])
        self.assertEqual(resets,[])
        self.assertTrue(all("session_key" not in x[2] for x in generations))

    def test_console_auto_default_and_explicit_cache(self):
        startup,generations,resets=self.run_console(True,"auto")
        self.assertEqual(startup,[{"cpu":False,"context":16384,"prefix_cache":True,"checkpoints":2}])
        self.assertEqual(resets,[True])
        self.assertNotEqual(generations[0][2]["session_key"],generations[-1][2]["session_key"])

    def test_sibling_engine_paths(self):
        self.assertEqual(m.__name__,"moteur_9b_opti")
        self.assertEqual(m.SERVER,m.ROOT/".llama"/"llama-server.exe")
        self.assertEqual(m.MODEL,m.ROOT/"poids"/"Qwen3.5-9B-Q4_K_M.gguf")
        self.assertEqual(Path(m.__file__).name,"moteur_9b_opti.py")

if __name__=="__main__": unittest.main()
