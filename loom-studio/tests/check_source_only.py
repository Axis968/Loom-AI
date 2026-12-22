"""Non-destructive smoke test for the public binary: no weights, no fabricated replies."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    exe = parser.parse_args().executable.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="loom-public-smoke-") as work:
        root = Path(work)
        profile = root / "profile"
        profile.mkdir()
        report = root / "self-test.json"
        env = dict(os.environ, LOOM_STUDIO_PROFILE_DIR=str(profile))
        output = subprocess.run(
            [str(exe), "--self-test", str(report)],
            cwd=root, env=env, capture_output=True, timeout=15, check=False,
        )
        assert output.returncode == 2, output
        assert b"build sans poids" in output.stderr, output
        assert not report.exists(), "must not create a success report without inference"
        assert not any(profile.iterdir()), "must not change the isolated profile"
    print("PASS: missing model is reported, no response, report or profile write.")


if __name__ == "__main__":
    main()
