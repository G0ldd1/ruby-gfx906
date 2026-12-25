#!/usr/bin/env python3
"""BL-127 qualification gate: one admitted pair, trusted receipts, fail-closed evidence.

Decides whether ONE named target variant plus its drafter may be qualified, from evidence files
handed in on the command line. It reads no live repository, model, base or service, and it writes
nothing. Every check prints PASS, FAIL or BLOCKED with a reason; BLOCKED never PASSes.

Usage
-----
    python tests/bl127_qualify.py --check {identity,kld,decode,pp8192,inventory,all} \
        --pair <variant> --draft <drafter-variant> \
        --manifest <TSV> --records <kld.records.json> --repo <repo root> \
        --trusted-pin <TSV> [--receipt <verification.json>] [--kld-obs <scores.json>] \
        [--decode-obs <obs.json>] [--pp-obs <obs.json>]

Paths are ordinary filesystem paths and may contain spaces; the working directory is irrelevant.
Only the Python standard library is imported. Exit status is 0 only when every selected check
PASSed; anything else, including any BLOCKED check, exits 1.

Inputs
------
--manifest / --trusted-pin   TSV rows variant<TAB>file<TAB>bytes<TAB>sha256. The manifest accepts
    PENDING-* placeholders; the trusted pin demands an exact 64-hex digest. A base pin is the row
    "<pair>-base".
--records                    JSON object with a non-empty "records" list; every entry a JSON object
    with a non-blank string "row". Duplicate row names are refused, never last-wins, and any
    malformed shape returns no records at all rather than a partial set.
--repo                       must hold tests/gate.conf. A tests/gate.local or tests/models.local
    override is refused on presence alone and named in the reason; gate.local is named first.
--receipt                    verification.json: verifier_exit 0, a verifier PASS line for the row,
    and the model and base identity. Record metadata alone is not a receipt.
--kld-obs                    {"kld-mean-kld": {"<row>": <mean>}}.
--decode-obs / --pp-obs      per-variant observations; synthetic=true is always refused.

Fail-closed contract
--------------------
Missing, duplicate, malformed or contradictory evidence -> FAIL with the specific reason and a
nonzero exit. A pair or drafter with no admitted digest -> BLOCKED before any identity comparison.
Zero duration, zero tokens, nonpositive, nonfinite or contradictory rates -> FAIL before division.
identity/kld/decode/pp8192 qualify ONLY the named --pair/--draft; unrelated variants are never
required. inventory is its own check and reports presence only, never qualification.

BLOCKED by design, not implemented here
---------------------------------------
prefix, longctx, behavior, cliapi, rollback and results.csv carry the reason in BLOCKED_CHECKS.
--check all prints them and exits nonzero regardless of the four scored checks, so an aggregate
PASS is unreachable while any of them is unimplemented.

Provenance
----------
Derived from the accepted M176-R05 revision, SHA256
0859C221B07713C6C308A066A926606229C0BCA9FF65A7739FF471E862E7104C, which carries the M176-R04
identity correction on top of the v5 strict-gate baseline, SHA256
ACD3AC84123DD5E727454C625BCCD1E416335D73AC02DEB9D9665A229AA98EC3. M176-R06 changes only loader
file-handle hygiene, the unimplemented-check label and this docstring. No verdict, reason, exit
status, pin, bound, variant, admission or release changed.
"""
import argparse
import json
import math
import os
import re
import sys

TARGETS = {
    "UD-IQ2_XXS": {"decode": (95, 120), "pp8192": (450, 650)},
    "GSQ-RCO-IQ2_XS": {"decode": (85, 110), "pp8192": (450, 650)},
    "GSQ-RCO-IQ2_S": {"decode": (80, 100), "pp8192": (430, 620)},
    "GSQ-RCO-IQ3_XXS": {"decode": (72, 90), "pp8192": (400, 600)},
    "GSQ-RCO-IQ3_S": {"decode": (64, 80), "pp8192": (380, 580)},
    "INT4-Q4_K": {"decode": (48, 64), "pp8192": (420, 620)},
}

EXPECTED = {
    "UD-IQ2_XXS": ("Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", 10740580128,
                   "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339", "kld.records.json"),
    "INT4-Q4_K": ("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440,
                  "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91", "kld.records.json"),
    "META-DRAFT": ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192,
                   "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2", "tests/gguf_scan.py CORPUS_EXPECT (=approved.tsv)"),
    "GSQ-DRAFT": ("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", 1645665280, None, "PENDING-BL50 (declared c3e5501f... unverified)"),
    "GSQ-RCO-IQ3_XXS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 12627774976,
                        "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762",
                        "approved.tsv ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF rev 50d3ef7c (M176-R04)"),
    "GSQ-RCO-IQ2_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf", 11805729024, None, "PENDING-BL50"),
    "GSQ-RCO-IQ2_XS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", 10989277440, None, "PENDING-BL50"),
    "GSQ-RCO-IQ3_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", 13442362880, None, "PENDING-BL50"),
}
EXCLUDED = {"mmproj-Muse-Glimmer-1.5-30B-BF16.gguf": 3852786720,
            "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf": 2055298080,
            "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf": 1664293760}
RETAINED = [
    "kld.records.json muse-glimmer-ud-iq2xxs (e47bd96a...) + muse-glimmer-int4-q4k (ded20b3b...): inventoried, unbound, no scores",
    "v4 expected-target KLD measurements (apart from selector parity; retained target-KLD work, not scored here)",
    "v4 selector parity: 3000 decisions exact, worst rel conf 3.606e-07 (BL-118 track, not BL-127 PASS evidence)",
    "Review 173 BL-53: 425984 mask entries correct; Stage-3 norm checks; no parity band, no all-layer claim",
    "Review 155 M2: 92/96 is smoke only; independent parity still required per file",
]
BLOCKED_CHECKS = {
    "prefix": "prefix-hit separation needs pp8192/prefix split runs; blocked until BL-125 prefix sharing is wired",
    "longctx": ">=32K/512K acceptance needs fit + one-card load/gen; blocked (g9-info --fit exits 2)",
    "behavior": "languages-benchmark + structured suite need server runs; blocked",
    "cliapi": "shipped CLI/API acceptance needs BL-114 readiness; blocked",
    "rollback": "versioned package + rollback smoke need release commit; blocked",
    "results.csv": "bench/results.csv Muse rows need measured decode/pp8192/KLD per variant; blocked (no Muse rows at base)",
}

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
ROW_FOR = {"UD-IQ2_XXS": "muse-glimmer-ud-iq2xxs", "INT4-Q4_K": "muse-glimmer-int4-q4k",
           "GSQ-RCO-IQ3_XXS": "muse-glimmer-ista-gsq-rco-iq3xxs", "GSQ-RCO-IQ2_S": "muse-glimmer-gsqrco-iq2s",
           "GSQ-RCO-IQ2_XS": "muse-glimmer-gsqrco-iq2xs", "GSQ-RCO-IQ3_S": "muse-glimmer-gsqrco-iq3s"}


def _read_json(path):
    """Load one JSON document, closing the handle. Callers own the reason wording; this only
    guarantees the descriptor is released whether the document parses or not."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_tsv(path):
    errs, rows, seen = [], [], {}
    if not os.path.isfile(path):
        return None, ["manifest missing: " + path]
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 4:
                errs.append("line %d: want >=4 TAB fields, got %d" % (ln, len(p)))
                continue
            variant, fn, nbytes, sha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
            if not variant or not fn:
                errs.append("line %d: empty variant/file" % ln)
                continue
            if variant in seen:
                errs.append("line %d: duplicate variant %s (first at line %d)" % (ln, variant, seen[variant]))
                continue
            seen[variant] = ln
            if not nbytes.isdigit() or int(nbytes) <= 0:
                errs.append("line %d: bytes not positive int: %r" % (ln, nbytes))
                continue
            if sha not in ("PENDING-BL50", "PENDING-SELECTOR-ADMISSION", "EXCLUDED-text-only") and not SHA_RE.match(sha):
                errs.append("line %d: sha invalid (want 64-hex or PENDING-*): %r" % (ln, sha[:32]))
                continue
            rows.append((variant, fn, int(nbytes), sha, ln))
    return rows, errs


def load_records(path):
    """Strict records loader. Refuses duplicate row names (never last-wins) and shape-checks the
    whole file before any mapping is built: JSON object top level, a "records" key holding a
    non-empty list, dict entries, and a non-blank string row name on every entry. Any defect
    returns no records at all, so no partial set can be graded. Returns ({row: record}, [errors])."""
    if not os.path.isfile(path):
        return None, ["records missing: " + path]
    try:
        rec = _read_json(path)
    except Exception as e:
        return None, ["records unreadable: %s" % e]
    if not isinstance(rec, dict):
        return None, ["records top level is %s (want a JSON object)" % type(rec).__name__]
    if "records" not in rec:
        return None, ['records has no "records" key (want a non-empty list of row objects)']
    rows = rec["records"]
    if not isinstance(rows, list):
        return None, ["records is %s (want a JSON list)" % type(rows).__name__]
    if not rows:
        return None, ["records has zero managed rows"]
    out, errs, seen = {}, [], {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            errs.append("records[%d] is %s (want a JSON object)" % (i, type(r).__name__))
            continue
        if "row" not in r:
            errs.append('records[%d] has no "row" name' % i)
            continue
        name = r["row"]
        if name is None:
            errs.append("records[%d] row name is null (want a non-blank string)" % i)
            continue
        if not isinstance(name, str):
            errs.append("records[%d] row name %r is %s (want a non-blank string)"
                        % (i, name, type(name).__name__))
            continue
        if not name.strip():
            errs.append("records[%d] row name is blank" % i)
            continue
        if name in seen:
            errs.append("records[%d] duplicate row %s (first at records[%d]; rows are never last-wins)"
                        % (i, name, seen[name]))
            continue
        seen[name] = i
        out[name] = r
    if errs:
        return None, errs
    return out, []


def load_gate(repo):
    """Strict gate loader: local override files are refused explicitly and named (never silently
    chosen, mirroring tests/full.sh which otherwise replaces gate.conf); gate.local keeps first
    priority when both are present; duplicate rows refused (never last-wins). An override is
    refused on presence alone, so an identical or empty override file is never selected.
    Returns ({row: (base, bound)}, [errors])."""
    p = os.path.join(repo, "tests", "gate.conf")
    local = os.path.join(repo, "tests", "gate.local")
    models_local = os.path.join(repo, "tests", "models.local")
    overrides = []
    if os.path.isfile(local):
        overrides.append("gate.local override present at %s: refused (harness reads gate.conf only; full.sh would replace it)" % local)
    if os.path.isfile(models_local):
        overrides.append("models.local override present at %s: refused (harness reads the admitted pins only; a local model table is not a pin)" % models_local)
    if overrides:
        return None, ["; ".join(overrides)]
    if not os.path.isfile(p):
        return None, ["gate.conf missing: " + p]
    out = {}
    with open(p, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p2 = line.split()
            if len(p2) < 4:
                return None, ["gate line %d: want >=4 fields" % ln]
            if p2[0] in out:
                return None, ["gate line %d: duplicate row %s (gate rows are never last-wins)" % (ln, p2[0])]
            out[p2[0]] = (p2[2], p2[3])
    return out, []


def load_json(path, what):
    if not path:
        return None, ["%s file not given" % what]
    if not os.path.isfile(path):
        return None, ["%s missing: %s" % (what, path)]
    try:
        return _read_json(path), []
    except Exception as e:
        return None, ["%s unreadable: %s" % (what, e)]


def load_pin(path):
    """Trusted pin: TSV variant<TAB>file<TAB>bytes<TAB>sha256 (64-hex only, no PENDING accepted as pin)."""
    if not path:
        return None, ["trusted pin file not given (--trusted-pin)"]
    if not os.path.isfile(path):
        return None, ["trusted pin missing: " + path]
    pins, errs = {}, []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            p = line.split("\t")
            if len(p) < 4:
                errs.append("pin line %d: want >=4 TAB fields" % ln)
                continue
            v, fn, nbytes, sha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
            if v in pins:
                errs.append("pin line %d: duplicate %s" % (ln, v))
                continue
            if not nbytes.isdigit() or int(nbytes) <= 0 or not SHA_RE.match(sha):
                errs.append("pin line %d: invalid bytes/sha for %s (trusted pin needs exact 64-hex)" % (ln, v))
                continue
            pins[v] = (fn, int(nbytes), sha)
    if errs:
        return None, errs
    if not pins:
        return None, ["trusted pin has zero rows"]
    return pins, []


def check_identity_single(rows, pair, draft, pins):
    if pair not in EXPECTED:
        return ("FAIL", "identity: unknown --pair %r" % (pair,))
    if draft not in EXPECTED:
        return ("FAIL", "identity: unknown --draft %r" % (draft,))
    if EXPECTED[pair][2] is None:
        return ("BLOCKED", "identity: pair %s PENDING-BL50; GSQ admission pending, no checks skipped" % pair)
    if EXPECTED[draft][2] is None:
        return ("BLOCKED", "identity: draft %s PENDING-BL50; GSQ admission pending, no checks skipped" % draft)
    if rows is None:
        return ("FAIL", "identity: manifest unreadable")
    by_v = {r[0]: r for r in rows}
    probs = []
    for v in (pair, draft):
        if v not in by_v:
            probs.append("%s: absent from manifest" % v)
            continue
        _, fn, nbytes, sha, ln = by_v[v]
        efile, ebytes, esha, _ = EXPECTED[v]
        if fn != efile:
            probs.append("%s: file %s != expected %s (line %d)" % (v, fn, efile, ln))
        if fn in EXCLUDED:
            probs.append("%s: vision projector listed as target" % v)
        if nbytes != ebytes:
            probs.append("%s: bytes %d != expected %d (line %d)" % (v, nbytes, ebytes, ln))
        if sha != esha:
            probs.append("%s: sha != expected pinned %s... (line %d)" % (v, esha[:12], ln))
        if pins is not None:
            if v not in pins:
                probs.append("%s: no trusted-pin row" % v)
            elif pins[v] != (fn, nbytes, sha):
                probs.append("%s: manifest != trusted pin (pin %s...)" % (v, str(pins[v][2])[:12]))
    if probs:
        return ("FAIL", "identity: " + "; ".join(probs[:4]))
    return ("PASS", "identity: pair %s + draft %s match manifest/pin exactly (only these two required)" % (pair, draft))


def check_inventory(records, gate, g_err=(), r_err=()):
    if records is None:
        return ("FAIL", "inventory: records loader error: %s" % ("; ".join(r_err or ["records unreadable"])[:200]))
    inv = [r for r in ROW_FOR.values() if r in records]
    if gate is None:
        detail = ("; ".join(g_err[:2]) if g_err else "gate unreadable")
        return ("FAIL", "inventory: gate loader error: %s (inventory notes presence but cannot list tuples)" % detail)
    tuples = ["%s=%s@%s" % (r, gate[r][0], gate[r][1]) for r in ROW_FOR.values() if r in gate]
    return ("PASS", "inventory: %d/6 record rows present (%s); %d gate base/bound tuples (%s); presence only, never qualification" % (
        len(inv), ", ".join(inv) if inv else "none", len(tuples), ", ".join(tuples) if tuples else "none"))


def check_kld_single(records, gate, receipt, kld_scores, pair, pins, g_err=(), r_err=()):
    row = ROW_FOR.get(pair)
    if row is None:
        return ("FAIL", "kld: no gate row for pair %r" % (pair,))
    if records is None:
        return ("FAIL", "kld: records loader error: %s" % ("; ".join(r_err or ["records unreadable"])[:200]))
    rec = records.get(row)
    if gate is None:
        return ("FAIL", "kld: gate loader error: %s" % ("; ".join(g_err or ["gate unreadable"])[:200]))
    if rec is None:
        return ("BLOCKED", "kld: no record for %s (GSQ admission pending; no base transfer)" % row)
    if EXPECTED.get(pair, ("", 0, None))[2] is None:
        return ("BLOCKED", "kld: pair %s PENDING-BL50 (no admitted expected sha); refused before identity comparison, no base transfer" % pair)
    g_row = gate.get(row) if gate else None
    g_base, bound = (g_row if (isinstance(g_row, tuple) and len(g_row) == 2) else (None, None))
    probs = []
    # Identity: record values must equal pinned EXPECTED; base sha must equal trusted pin base sha.
    efile, ebytes, esha, _ = EXPECTED[pair]
    if rec.get("model_file") != efile:
        probs.append("identity: record model_file %r != pinned %r" % (rec.get("model_file"), efile))
    if rec.get("model_bytes") != ebytes:
        probs.append("identity: record model_bytes %r != pinned %d" % (rec.get("model_bytes"), ebytes))
    if rec.get("model_sha256") != esha:
        probs.append("identity: record model_sha256 != pinned %s..." % esha[:12])
    pin_base = None
    if pins is not None and pair in pins:
        pass  # pins keyed by variant, base pin lives under "<pair>-base" if present
    if pins is not None:
        pin_base = pins.get(pair + "-base")
    bsha = rec.get("base_sha256", "")
    if g_base is None:
        probs.append("identity: gate base tuple absent for %s (base/bound tuple required)" % row)
    elif g_base != rec.get("base_file"):
        probs.append("identity: gate base path %r != pinned record base_file %r" % (g_base, rec.get("base_file")))
    if pin_base is None:
        probs.append("identity: no trusted-pin base filename/sha for %s (record hash format is not identity)" % row)
    elif g_base is not None and g_base != pin_base[0]:
        probs.append("identity: gate base filename %r != trusted-pin base filename %r" % (g_base, pin_base[0]))
    elif bsha != pin_base[2]:
        probs.append("identity: record base_sha256 != trusted-pin base sha %s..." % pin_base[2][:12])
    # Receipt: verification.json + verifier PASS must exist and agree.
    if receipt is None:
        probs.append("receipt: verification.json missing (record metadata is not a receipt)")
    else:
        if receipt.get("verifier_exit") != 0:
            probs.append("receipt: verifier_exit %r (want 0)" % (receipt.get("verifier_exit"),))
        if not (isinstance(receipt.get("verifier_line"), str) and receipt["verifier_line"].startswith("PASS " + row + ":")):
            probs.append("receipt: verifier PASS line for %s missing" % row)
        if receipt.get("verifier_row") != row:
            probs.append("receipt: verifier_row %r != %s" % (receipt.get("verifier_row"), row))
        if receipt.get("model_file") != efile or receipt.get("model_sha256") != esha:
            probs.append("receipt: model identity != pinned")
        # receipt base must match BOTH the record and the gate's actual base path + trusted pin
        if g_base is not None and receipt.get("base_file") != g_base:
            probs.append("receipt: base_file %r != gate base path %r" % (receipt.get("base_file"), g_base))
        if receipt.get("base_file") != rec.get("base_file") or receipt.get("base_sha256") != rec.get("base_sha256"):
            probs.append("receipt: base identity != record")
        if pin_base is not None and receipt.get("base_sha256") != pin_base[2]:
            probs.append("receipt: base sha != trusted-pin base sha")
        if rec.get("rc") != 0:
            probs.append("receipt: record rc=%r" % (rec.get("rc"),))
    if bound in (None, "", "-"):
        probs.append("ABSENT-WIRING: no gate.conf bound for %s (retained, not gated)" % row)
    mean = (kld_scores or {}).get(row) if isinstance(kld_scores, dict) else None
    if mean is None or isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(float(mean)) or float(mean) < 0:
        probs.append("score: kld-mean-kld missing/non-finite/negative (hashes alone never pass)")
        return ("FAIL", "kld: " + "; ".join(probs[:5]))
    if bound not in (None, "", "-"):
        try:
            b, m = float(bound), float(mean)
            if not math.isfinite(b) or b < 0:
                probs.append("bound: gate bound %r not finite-nonnegative" % (bound,))
            elif m > b:
                probs.append("bound: mean %.6f over bound %.6f" % (m, b))
        except ValueError:
            probs.append("bound: gate bound %r not numeric" % (bound,))
    else:
        m, b = float(mean), None
    if probs:
        return ("FAIL", "kld: " + "; ".join(probs[:5]))
    return ("PASS", "kld: pair %s identity+receipt+finite mean %.6f <= bound %.6f" % (pair, float(mean), float(bound)))


def _num(obs, key, kind):
    v = obs.get(key)
    if v is None or isinstance(v, bool):
        return None
    if kind == "int":
        return v if isinstance(v, int) else None
    if kind == "float":
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
    return None


def check_decode_single(obs, pair, draft, pins):
    if obs is None:
        return ("FAIL", "decode: observations unreadable")
    if EXPECTED.get(pair, ("", 0, None))[2] is None:
        return ("BLOCKED", "decode: pair %s PENDING-BL50; no checks skipped" % pair)
    if obs.get("synthetic") is True:
        return ("FAIL", "decode: refused: synthetic=true (synthetic rate arithmetic is not release evidence)")
    if obs.get("variant") != pair:
        return ("FAIL", "decode: variant %r != admitted pair %r" % (obs.get("variant"), pair))
    if obs.get("assumed_multiplier") is not None:
        return ("FAIL", "decode: refused vacuous pass: assumed_multiplier present")
    for k, kind in [("accepted_tokens", "int"), ("elapsed_incl_all_costs_s", "float"),
                    ("acceptance_pct", "float"), ("greedy_agreement_pct", "float")]:
        if _num(obs, k, kind) is None:
            return ("FAIL", "decode: missing/invalid %s (want finite %s)" % (k, kind))
    if obs["accepted_tokens"] <= 0:
        return ("FAIL", "decode: accepted_tokens must be > 0 (zero duration/tokens refused before division)")
    if obs["elapsed_incl_all_costs_s"] <= 0:
        return ("FAIL", "decode: elapsed_incl_all_costs_s must be > 0 (zero duration refused before division)")
    if not (0 < obs["acceptance_pct"] <= 100):
        return ("FAIL", "decode: acceptance_pct must be in (0,100], got %r" % (obs["acceptance_pct"],))
    if _num(obs, "greedy_agreement_pct", "float") != 100.0:
        return ("FAIL", "decode: greedy agreement must be exactly 100.0, got %r" % (obs.get("greedy_agreement_pct"),))
    e_t, e_d = EXPECTED[pair][2], EXPECTED[draft][2]
    if e_t is None:
        return ("BLOCKED", "decode: pair %s PENDING-BL50; no checks skipped" % pair)
    if e_d is None:
        return ("BLOCKED", "decode: draft %s PENDING-BL50; no checks skipped" % draft)
    for k, want in (("target_model_sha256", e_t), ("draft_model_sha256", e_d)):
        v = obs.get(k)
        if not isinstance(v, str) or not SHA_RE.match(v):
            return ("FAIL", "decode: %s missing/invalid (actual evidence required)" % k)
        if v != want:
            return ("FAIL", "decode: %s %s... != pinned %s... (wrong-but-valid digest refused)" % (k, v[:12], want[:12]))
    acc = obs["accepted_tokens"] / obs["elapsed_incl_all_costs_s"]
    if not math.isfinite(acc) or acc <= 0:
        return ("FAIL", "decode: accepted rate not positive finite")
    bare = _num(obs, "bare_tokens_per_s", "float")
    if bare is None or bare <= 0:
        return ("FAIL", "decode: bare_tokens_per_s missing/nonpositive (bare must be positive finite, separate)")
    lo, hi = TARGETS[pair]["decode"]
    if acc < lo:
        return ("FAIL", "decode: accepted %.2f tok/s below minimum %.0f for %s (range %d-%d)" % (acc, lo, pair, lo, hi))
    tag = "within" if acc <= hi else "above-stretch"
    return ("PASS", "decode: pair %s accepted %.2f tok/s (%s %d-%d), greedy exact, bare %.2f separate" % (pair, acc, tag, lo, hi, bare))


def check_pp8192_single(obs, pair, pins):
    if obs is None:
        return ("FAIL", "pp8192: observations unreadable")
    if EXPECTED.get(pair, ("", 0, None))[2] is None:
        return ("BLOCKED", "pp8192: pair %s PENDING-BL50; no checks skipped" % pair)
    if obs.get("synthetic") is True:
        return ("FAIL", "pp8192: refused: synthetic=true (synthetic rate arithmetic is not release evidence)")
    if obs.get("variant") != pair:
        return ("FAIL", "pp8192: variant %r != admitted pair %r" % (obs.get("variant"), pair))
    want_sha = EXPECTED[pair][2]
    v = obs.get("target_model_sha256")
    if v != want_sha:
        return ("FAIL", "pp8192: target_model_sha256 %r != pinned %s... (pp lacks digest binding = refused)" % (str(v)[:12] if v else None, want_sha[:12]))
    if obs.get("prompt_tokens") != 8192:
        return ("FAIL", "pp8192: prompt_tokens must be exactly 8192 actual tokens, got %r (missing length rejected, never None)" % (obs.get("prompt_tokens"),))
    if obs.get("warmup_excluded") is not True or obs.get("prefix_reuse_excluded") is not True:
        return ("FAIL", "pp8192: warmup_excluded and prefix_reuse_excluded must be true (fresh only)")
    if obs.get("prefix_hits_merged") is True:
        return ("FAIL", "pp8192: refused vacuous pass: prefix hits merged")
    el = _num(obs, "elapsed_s", "float")
    if el is None or el <= 0:
        return ("FAIL", "pp8192: elapsed_s missing/non-finite/non-positive (explicit positive elapsed required, got %r)" % (obs.get("elapsed_s"),))
    if "tokens_per_s" in obs:
        raw = obs.get("tokens_per_s")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) <= 0:
            return ("FAIL", "pp8192: explicitly supplied tokens_per_s invalid (want positive finite number, got %r)" % (raw,))
        rate_rep = float(raw)
        try:
            derived = 8192 / el
        except (OverflowError, ZeroDivisionError):
            return ("FAIL", "pp8192: derived rate nonfinite from tiny positive elapsed_s=%r (refused before scoring)" % (obs.get("elapsed_s"),))
        if not math.isfinite(derived):
            return ("FAIL", "pp8192: derived rate nonfinite (8192/%r overflows); refused before scoring" % (obs.get("elapsed_s"),))
        if abs(derived - rate_rep) > 0.005 * max(rate_rep, 1e-9):
            return ("FAIL", "pp8192: contradictory rates: tokens_per_s %.2f vs 8192/elapsed %.2f" % (rate_rep, derived))
    else:
        rate_rep = None
        try:
            derived = 8192 / el
        except (OverflowError, ZeroDivisionError):
            return ("FAIL", "pp8192: derived rate nonfinite from tiny positive elapsed_s=%r (refused before scoring)" % (obs.get("elapsed_s"),))
        if not math.isfinite(derived):
            return ("FAIL", "pp8192: derived rate nonfinite (8192/%r overflows); refused before scoring" % (obs.get("elapsed_s"),))
    lo, hi = TARGETS[pair]["pp8192"]
    if derived < lo:
        return ("FAIL", "pp8192: authoritative 8192/elapsed %.2f tok/s below minimum %.0f for %s (range %d-%d; reported %s does not count toward the minimum)"
                % (derived, lo, pair, lo, hi, ("%.2f" % rate_rep) if rate_rep is not None else "absent"))
    return ("PASS", "pp8192: pair %s authoritative %.2f tok/s (%s %d-%d) fresh, target-bound%s" % (pair, derived, "within" if derived <= hi else "above-stretch", lo, hi, "" if rate_rep is None else ", reported %.2f consistent" % rate_rep))


def main():
    ap = argparse.ArgumentParser(description="BL-127 isolated qual harness v4 (single admitted pair)")
    ap.add_argument("--check", default="all", choices=["identity", "kld", "decode", "pp8192", "inventory", "all", "prefix", "longctx", "behavior", "cliapi", "rollback", "results.csv"])
    ap.add_argument("--pair", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--trusted-pin", required=True)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--decode-obs", default=None)
    ap.add_argument("--pp-obs", default=None)
    ap.add_argument("--kld-obs", default=None)
    a = ap.parse_args()

    rows, m_err = load_tsv(a.manifest)
    records, r_err = load_records(a.records)
    gate, g_err = load_gate(a.repo)
    pins, p_err = load_pin(a.trusted_pin)
    receipt, c_err = load_json(a.receipt, "receipt") if a.check in ("kld", "all") else (None, [])
    d_obs, d_err = load_json(a.decode_obs, "decode-obs") if a.check in ("decode", "all") else (None, [])
    p_obs, p_err2 = load_json(a.pp_obs, "pp-obs") if a.check in ("pp8192", "all") else (None, [])
    k_obs, k_err = load_json(a.kld_obs, "kld-obs") if a.check in ("kld", "all") else (None, [])
    k_scores = (k_obs or {}).get("kld-mean-kld") if isinstance(k_obs, dict) else None

    sel = ["identity", "kld", "decode", "pp8192"] if a.check == "all" else [a.check]
    results, any_fail = {}, False
    for c in sel:
        if c == "identity":
            if rows is None or m_err or pins is None:
                results[c] = ("FAIL", "identity: " + "; ".join((m_err + p_err)[:4]))
            else:
                results[c] = check_identity_single(rows, a.pair, a.draft, pins)
        elif c == "inventory":
            results[c] = check_inventory(records, gate, g_err, r_err)
        elif c == "kld":
            results[c] = check_kld_single(records, gate, receipt, k_scores, a.pair, pins, g_err, r_err)
        elif c == "decode":
            results[c] = check_decode_single(d_obs, a.pair, a.draft, pins) if d_obs is not None else ("FAIL", "decode: " + "; ".join(d_err))
        elif c == "pp8192":
            results[c] = check_pp8192_single(p_obs, a.pair, pins) if p_obs is not None else ("FAIL", "pp8192: " + "; ".join(p_err2))
        else:
            results[c] = ("BLOCKED", BLOCKED_CHECKS.get(
                c, "no implementation in this harness; not a scored check"))
        print("%s %s: %s" % (results[c][0], c, results[c][1]))
        any_fail = any_fail or results[c][0] != "PASS"
    if a.check == "all":
        for name, why in BLOCKED_CHECKS.items():
            print("BLOCKED %s: %s" % (name, why))
            any_fail = True
    print("retained (not scored): " + " | ".join(RETAINED))
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
