import json, glob
for f in sorted(glob.glob("results/*.json")):
    rows = json.load(open(f))
    slow = sorted(((r["runtime"], r["method"], r.get("seed")) for r in rows), reverse=True)[:3]
    cp = [r for r in rows if r["method"] == "cpsat"]
    opt = f"{sum(bool(r.get('optimal')) for r in cp)}/{len(cp)} CP-SAT proven optimal" if cp else "no CP-SAT"
    print(f, "|", opt, "| slowest:", [(round(a, 1), m, s) for a, m, s in slow])