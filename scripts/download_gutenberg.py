#!/usr/bin/env python
"""Download the public-domain Project Gutenberg corpus used for LOOM Micro v0.1.

Books (French, public domain):
  5097  Jules Verne    - Vingt mille lieues sous les mers
  13951 Alexandre Dumas - Les trois mousquetaires
  17489 Victor Hugo    - Les Misérables, Tome I: Fantine
  14155 Gustave Flaubert - Madame Bovary
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BOOKS = {
    5097: "verne_20000_lieues.txt",
    13951: "trois_mousquetaires.txt",
    17489: "les_miserables_t1.txt",
    14155: "madame_bovary.txt",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for book_id, name in BOOKS.items():
        path = out_dir / name
        if path.exists() and path.stat().st_size > 10_000:
            print(f"skip {path} ({path.stat().st_size} bytes)")
            continue
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        print(f"download {url} -> {path}")
        request = urllib.request.Request(url, headers={"User-Agent": "loom-ai-corpus/0.1"})
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            path.write_bytes(response.read())
        print(f"  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
