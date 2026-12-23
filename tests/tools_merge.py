# tools_merge.py CHECK CUR.json[,CUR2.json ...] PREV (a count, or PREV.json[,PREV2.json ...]): adds up the parts of one tools.py run
# (tools.py --part) and judges the whole: every request answered once, no more failures than the previous release.
import json, sys
c, cur, prev = sys.argv[1:4]
K = lambda r: (r["kind"], r["case"], r["temp"], r["seed"], r["think"], r["stream"])
def load(a): return [r for f in a.split(",") for r in json.load(open(f))]
N = 284   # requests of a whole run, at least (286 with no "same" rows; a loop is one row)
try:
    A = load(cur); fp = int(prev) if prev.isdigit() else sum(bool(r["probs"]) for r in load(prev))
    dup = len(A) - len({K(r) for r in A if r["kind"] != "same"}) - sum(r["kind"] == "same" for r in A)
    fa = sum(bool(r["probs"]) for r in A)
    ok = len(A) >= N and dup == 0 and fa <= fp
    print("%s %s %d requests in %d parts, %d failed (the previous release: %d)%s" % ("PASS" if ok else "FAIL", c, len(A), cur.count(",") + 1, fa, fp,
          "" if len(A) >= N and not dup else "; %d rows, %d twice: a part is missing or ran twice" % (len(A), dup)))
except Exception as e: print("FAIL %s no result: %s" % (c, e))
