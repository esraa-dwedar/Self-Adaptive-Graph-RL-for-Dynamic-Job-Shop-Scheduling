#!/usr/bin/env python
"""Download classic JSSP benchmarks (ft/la/abz/orb/swv/yn/ta/dmu) from the public JSPLIB repository
(https://github.com/tamy0612/JSPLIB) into data/benchmarks/. Check the repository's license/terms first.

    python scripts/download_benchmarks.py --names ft10 la16 abz5 ta01 ta11
Also writes data/benchmarks/bounds.json with the optimum / best-known bounds listed by JSPLIB."""
import argparse
import json
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/tamy0612/JSPLIB/master/"


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["ft10", "la16", "la21", "abz5", "ta01", "ta11"])
    ap.add_argument("--out", default="data/benchmarks")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = {e["name"]: e for e in json.loads(fetch(BASE + "instances.json"))}
    bounds = {}
    for n in a.names:
        (out / f"{n}.txt").write_text(fetch(BASE + f"instances/{n}"))
        e = meta.get(n, {})
        bounds[n] = e.get("optimum") or e.get("bounds")
        print(f"{n}: saved, reference = {bounds[n]}")
    (out / "bounds.json").write_text(json.dumps(bounds, indent=1))


if __name__ == "__main__":
    main()
