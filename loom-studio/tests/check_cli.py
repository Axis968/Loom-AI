"""Non-destructive check of a locally built embedded-model executable (Python 3 standard library).
    python check_cli.py path/to/LoomStudio.exe
    python check_cli.py path/to/LinuxBuild --trace  # optional independent syscall evidence
The application itself must NOT need Python, a model file or an active server.
"""
import argparse, concurrent.futures, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

def check(ok, label):
    if not ok: raise AssertionError(label)
    print("PASS " + label, flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    exe = args.executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="loom06-isolated-cli-") as t:
        ref = Path(t)
        appdir, profile, shadow, home = [ref / v for v in ("portable", "profil isolé", "appdata", "home")]
        for d in (appdir, profile, shadow, home): d.mkdir()
        # A standalone executable must work outside of source and without its author's machine.
        shipped = appdir / exe.name; shutil.copy2(exe, shipped)
        history = profile / "studio-v04.json"
        fixture = {"chats":[{"title":"Présent avant 0.6","messages":[{"role":"user","content":"un brouillon reste local"}],"draft":"pas envoyé"}],"settings":{"model":"ancien", "endpoint":"http://127.0.0.1:9", "instruction":"Test"},"active":0,"still":True}
        original = json.dumps(fixture, ensure_ascii=False).encode("utf-8")
        history.write_bytes(original)
        env = dict(os.environ, LOOM_STUDIO_PROFILE_DIR=str(profile), LOCALAPPDATA=str(shadow),
                   APPDATA=str(shadow), XDG_DATA_HOME=str(shadow), XDG_CONFIG_HOME=str(shadow),
                   HOME=str(home), USERPROFILE=str(home), PATH=str(appdir))
        for key in ("LOOM_NATIVE_URL","LOOM_NATIVE_TOKEN","PYTHONPATH","PYTHONHOME"):
            env.pop(key, None)
        def run(*extra, tracefile=None):
            cmd = [str(shipped), *map(str,extra)]
            if tracefile is not None:
                tracer = shutil.which("strace")
                if tracer is None: raise RuntimeError("strace unavailable")
                cmd = [tracer,"-f","-e","trace=network,execve","-o",str(tracefile),*cmd]
            return subprocess.run(cmd, check=False, cwd=appdir, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=30, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        report = ref / "résultat.json"
        tracefile = ref / "calls.log" if args.trace else None
        r = run("--self-test", report, tracefile=tracefile)
        check(r.returncode == 0, "offline standalone process exits 0: "+str((r.returncode,r.stderr[:150])))
        raw = report.read_bytes()
        out = json.loads(raw)
        check(out.get("model") == "nerial-dialogue-b" and out.get("backend") == "embedded-rust-cpu"
              and str(out.get("version","")).startswith("0.6."), "embedded Dialogue B identity")
        check(out.get("ok") is True and out.get("gui_messages")==2 and out.get("answer")=="Une boucle répète des instructions."
              and out.get("token_ids")==[32,45,143,61,87,9,4] and out.get("stop_reason")=="eos", "GUI send/done and independent PyTorch golden IDs")
        check(out.get("checkpoint_sha256")=="aa4d8339314073c618801c9299b84dd241d3ee9f6d257055b2f3ba95da24da76",
              "trained project checkpoint provenance")
        check(out.get("external_process") is False and out.get("http") is False, "backend reports no external process or HTTP")
        if tracefile:
            syscalls=tracefile.read_text()
            check(syscalls.count("execve(")==1 and "AF_INET" not in syscalls, "process trace: exactly one execve, no INET/INET6 socket")
        r = run("--self-test", report)
        check(r.returncode != 0 and report.read_bytes()==raw, "existing output cannot be overwritten")
        def stable(data):
            # Real measured latency varies across runs; generation and provenance must not.
            return {k:v for k,v in data.items() if k not in ("duration_ms","first_token_ms","tokens_per_second")}
        check(0 <= out.get("first_token_ms", -1) <= out.get("duration_ms", -1), "measured first-token and total latency ordered")
        replay=ref / "bis.json"; r = run("--self-test",replay)
        check(r.returncode==0 and stable(json.loads(replay.read_bytes()))==stable(out), "fresh process reproduces same token IDs and report")
        # Only one competing invocation may own the report. Never share a final location outside the temporary dir.
        race=ref / "simultané.json"
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            codes=sorted(pool.map(lambda _:run("--self-test",race).returncode, range(2)))
        check(codes[0]==0 and codes[1]!=0 and stable(json.loads(race.read_bytes()))==stable(out), "exclusive-create survives concurrent writers")
        r=run("--self-test","relative.json")
        check(r.returncode!=0 and not (appdir/"relative.json").exists(), "relative output path rejected without write")
        for argv in [("--self-test",),("--self-test",report,"extra")]:
            r=run(*argv)
            check(r.returncode!=0, "malformed arguments exit, without opening GUI: "+str(len(argv)))
        check(history.read_bytes()==original and [p.name for p in profile.iterdir()]==["studio-v04.json"]
              and not any(shadow.iterdir()), "original history unchanged; no real user data accessed via default locations")
        check(sorted(x.name for x in appdir.iterdir())==[shipped.name], "standalone binary never unpacked model or runtime alongside itself")
if __name__=="__main__":
    try: main()
    except Exception as err:
        print("FAIL: "+str(err), file=sys.stderr); sys.exit(1)
