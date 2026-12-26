#!/usr/bin/env python3
"""Muse qualification gate: one admitted pair, trusted receipts, fail-closed evidence.

Decides whether ONE named target variant plus its drafter may be qualified, from evidence files
handed in on the command line. It reads no live repository, model, base or service, and it writes
nothing. Every check prints PASS, FAIL or BLOCKED with a reason; BLOCKED never PASSes.

Usage
-----
    python tests/muse_qualify.py --check {identity,kld,decode,pp8192,inventory,results.csv,prefix,longctx,behavior,cliapi,rollback,all} \
        --pair <variant> --draft <drafter-variant> \
        --manifest <TSV> --records <kld.records.json> --repo <repo root> \
        --trusted-pin <TSV> [--receipt <verification.json>] [--kld-obs <scores.json>] \
        [--decode-obs <obs.json>] [--pp-obs <obs.json>] \
        [--results <bench/results.csv>] [--results-obs <observations.json>] \
        [--prefix-obs <obs.json>] [--longctx-obs <obs.json>] [--behavior-obs <obs.json>] \
        [--cliapi-obs <obs.json>] [--rollback-obs <obs.json>]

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
--results                    bench/results.csv: the exact ten repository columns in order, one data
    row per measured run. The model column holds the admitted GGUF filename STEM, the file name with
    its .gguf extension removed, which is the convention the repository's own rows use. Each row
    cites exactly one standalone run in notes as "run_id=<id>".
--results-obs                JSON observations paired to those rows by run_id, carrying the target
    and draft digests, the metric, prompt_tokens, the elapsed field for its lane, power_w and the
    fresh/prefix state.
--prefix-obs / --longctx-obs / --behavior-obs / --cliapi-obs / --rollback-obs
     One JSON observation document per check. Each must carry variant equal to
     --pair, an explicit synthetic=false, and target_sha256 equal to the trusted-pin digest
     of --pair; behavior and rollback additionally require draft_sha256 equal to the
     trusted-pin digest of --draft. target_sha256 accepts the historical target_model_sha256
     spelling when the modern key is absent (draft_sha256 likewise), so one evidence file can
     serve both generations; when both spellings are present both must agree with the pin.
     Numbers go through the same strict _num rule as decode/pp8192: non-boolean int or finite
     float only, and zero durations or counts FAIL before division. The per-check fields are
     graded by check_prefix_single, check_longctx_single, check_behavior_single,
     check_cliapi_single and check_rollback_single.

Fail-closed contract
--------------------
Missing, duplicate, malformed or contradictory evidence -> FAIL with the specific reason and a
nonzero exit. A pair or drafter with no admitted digest -> BLOCKED before any identity comparison.
Zero duration, zero tokens, nonpositive, nonfinite or contradictory rates -> FAIL before division.
identity/kld/decode/pp8192 qualify ONLY the named --pair/--draft; unrelated variants are never
required. inventory is its own check and reports presence only, never qualification.

results.csv grades the integrity of ONE submitted variant's result rows: run IDs paired in both
directions, target and drafter roles, exact admitted identity on the row and its observation, metric
agreement, real boolean state, separate fresh and prefix lanes, positive finite power, and a rate
that agrees with the measured inputs. The trusted pin is required: if it does not load, the check
FAILs and names the loader's reason rather than grading rows against the admitted table alone. Both
roles are compared to the pin on file, byte count and digest together, so a pin that agrees on the
digest but disagrees on name or size still fails. A PASS there means those rows are internally
consistent and bound to this pair's admitted identity. It is NOT a release qualification and grants
no release credit; the variant still needs the checks that remain BLOCKED.

BLOCKED before grading, not FAIL
--------------------------------
prefix, longctx, behavior, cliapi and rollback grade --*-obs evidence files. On
--check all, a check whose evidence file was not given reports BLOCKED with its BLOCKED_CHECKS
reason: missing evidence blocks, it never silently passes, and a check given a missing, unreadable
or defective file FAILs with the specific reason.

Provenance
----------
Derived from the accepted M176-R06 revision, SHA256
F16D3DD99B9EBAEC1260DFB09793BF28944534A6ACF54D519431A93B2E587CD2, which carries the M176-R05
production safeguard on top of the M176-R04 identity correction, SHA256
0859C221B07713C6C308A066A926606229C0BCA9FF65A7739FF471E862E7104C, itself on the v5 strict-gate
baseline, SHA256
ACD3AC84123DD5E727454C625BCCD1E416335D73AC02DEB9D9665A229AA98EC3. M176-R08 adds the results.csv
row-integrity check, its two loaders and this docstring, reusing the existing tables and loaders.
No verdict, reason, exit status, pin, bound, variant, admission or release changed for the checks
that already existed. BL-127.2 implements the five checks that were BLOCKED placeholders: prefix,
longctx, behavior, cliapi and rollback grade --prefix-obs/--longctx-obs/--behavior-obs/--cliapi-obs/
--rollback-obs files against this module's own pin table, reusing _num and SHA_RE; EXPECTED, TARGETS,
ROW_FOR and every verdict of the checks that already existed are unchanged.
"""
import argparse
import csv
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
    "GSQ-DRAFT": ("dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf", 1883988992,
                  "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745",
                  "verified on-disk sha256 (dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf)"),
    "GSQ-RCO-IQ3_XXS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 12627774976,
                        "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762",
                        "approved.tsv ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF rev 50d3ef7c (M176-R04)"),
    "GSQ-RCO-IQ2_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf", 11805729024,
                      "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0",
                      "verified on-disk sha256 (Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf)"),
    "GSQ-RCO-IQ2_XS": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", 10989277440,
                       "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484",
                       "verified on-disk sha256 (Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf)"),
    "GSQ-RCO-IQ3_S": ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", 13442362880,
                      "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5",
                      "verified on-disk sha256 (Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf)"),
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
    "prefix": "prefix: --prefix-obs not given (prefix-hit split-run evidence missing on --check all)",
    "longctx": "longctx: --longctx-obs not given (>=8192 ceiling + needle + KV-mode parity evidence missing on --check all)",
    "behavior": "behavior: --behavior-obs not given (behavior case suite + spec-vs-bare greedy parity evidence missing on --check all)",
    "cliapi": "cliapi: --cliapi-obs not given (shipped CLI/API acceptance evidence missing on --check all)",
    "rollback": "rollback: --rollback-obs not given (rejection-length + byte-exact rollback evidence missing on --check all)",
}

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
# The KV modes a longctx observation may claim to have exercised: the runtime's admitted planes.
# An unknown string is evidence about something else, so it is refused rather than counted.
LONGCTX_KV_MODES = frozenset({"f16", "k=f16,v=q8_0", "q8_0"})
ROW_FOR = {"UD-IQ2_XXS": "muse-glimmer-ud-iq2xxs", "INT4-Q4_K": "muse-glimmer-int4-q4k",
           "GSQ-RCO-IQ3_XXS": "muse-glimmer-ista-gsq-rco-iq3xxs", "GSQ-RCO-IQ2_S": "muse-glimmer-gsqrco-iq2s",
           "GSQ-RCO-IQ2_XS": "muse-glimmer-gsqrco-iq2xs", "GSQ-RCO-IQ3_S": "muse-glimmer-gsqrco-iq3s"}

# bench/results.csv schema: the exact ten columns, in the order the repository writes them.
RESULTS_COLS = ["date", "commit", "model", "metric", "value", "fork_value", "kld_mean", "ctx",
                "power_w", "notes"]
RESULTS_FRESH = "pp8192"
RESULTS_PREFIX_LANES = ("pp8192-prefix", "prefix")
# The pp8192 family shares one prompt length. Grouping it as a family, rather than testing the bare
# "pp8192" label, is what stops a differently worded lane label from escaping the 8192 guard.
RESULTS_PP_FAMILY = (RESULTS_FRESH, "pp8192-prefix")
RESULTS_SUPPORTED = {RESULTS_FRESH, "decode", "pp8192-prefix", "prefix"}
# Lanes where ctx is the prompt length itself. decode is the exception: there ctx is prompt plus
# accepted tokens, so it is graded separately. Deriving this from RESULTS_SUPPORTED rather than
# listing lanes is what keeps a newly supported lane from escaping the context guard.
RESULTS_CTX_PROMPT = tuple(m for m in sorted(RESULTS_SUPPORTED) if m != "decode")
RESULTS_BOOL_KEYS = ("warmup_excluded", "prefix_reuse_excluded", "prefix_hits_merged", "synthetic")
RESULTS_RUN_RE = re.compile(r"(?<![A-Za-z0-9_])run_id=([^\s;]+)")
# The key alone, without the value. Counting keys rather than captures is what catches a blank cite:
# "run_id=;" yields no capture, so a capture count alone would see one citation and accept it.
RESULTS_RUN_KEY_RE = re.compile(r"(?<![A-Za-z0-9_])run_id=")
RESULTS_GGUF = ".gguf"


def results_token(filename):
    """The bench/results.csv model column holds the admitted GGUF filename STEM: the file name with
    its .gguf extension removed. Derived from the admitted file itself, so there is no alias table
    to drift and no broad matching. A name without the extension is returned unchanged, which then
    simply fails to match a stem-formatted column rather than being guessed at."""
    return filename[:-len(RESULTS_GGUF)] if filename.endswith(RESULTS_GGUF) else filename


# Projector stems, derived from EXCLUDED the same way, so a vision projector is refused in the
# column's own convention instead of slipping past an extension-bearing lookup.
RESULTS_EXCLUDED_TOKENS = frozenset(results_token(k) for k in EXCLUDED)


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
            if not (sha.startswith("PENDING-") or sha == "EXCLUDED-text-only" or SHA_RE.match(sha)):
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
        return ("BLOCKED", "identity: pair %s PENDING-PIN; GSQ admission pending, no checks skipped" % pair)
    if EXPECTED[draft][2] is None:
        return ("BLOCKED", "identity: draft %s PENDING-PIN; GSQ admission pending, no checks skipped" % draft)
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
        return ("BLOCKED", "kld: pair %s PENDING-PIN (no admitted expected sha); refused before identity comparison, no base transfer" % pair)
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
        return ("BLOCKED", "decode: pair %s PENDING-PIN; no checks skipped" % pair)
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
        return ("BLOCKED", "decode: pair %s PENDING-PIN; no checks skipped" % pair)
    if e_d is None:
        return ("BLOCKED", "decode: draft %s PENDING-PIN; no checks skipped" % draft)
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
        return ("BLOCKED", "pp8192: pair %s PENDING-PIN; no checks skipped" % pair)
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


def _is_true(v):
    """True only for an actual JSON true. 1 and "true" are not states, mirroring the strict
    boolean rule the results rows already apply."""
    return v is True


def _digest(obs, modern, legacy):
    """The digest value an observation records under the modern key, falling back to the
    historical key only when the modern one is absent. Returns (value, key_checked); the
    cross-spelling agreement rule is enforced by the caller comparing against the pin."""
    if modern in obs:
        return obs.get(modern), modern
    if legacy in obs:
        return obs.get(legacy), legacy
    return None, modern


def _identity_blocked(pair, draft, pins, name, needs_draft):
    """BLOCKED before grading when an admitted digest is absent, mirroring the decode/pp8192
    contract: a PENDING-PIN variant, or a --pair/--draft with no admitted trusted-pin row, is
    never graded and no comparison against the absent digest is attempted."""
    if EXPECTED.get(pair, ("", 0, None))[2] is None:
        return ("BLOCKED", "%s: pair %s PENDING-PIN; GSQ admission pending, no checks skipped" % (name, pair))
    if pins is None:
        return ("BLOCKED", "%s: pair %s has no admitted digest in the trusted pin (it did not load); refused before grading" % (name, pair))
    if pair not in pins:
        return ("BLOCKED", "%s: pair %s has no admitted digest in the trusted pin; refused before grading" % (name, pair))
    if needs_draft:
        if EXPECTED.get(draft, ("", 0, None))[2] is None:
            return ("BLOCKED", "%s: draft %s PENDING-PIN; GSQ admission pending, no checks skipped" % (name, draft))
        if draft not in pins:
            return ("BLOCKED", "%s: draft %s has no admitted digest in the trusted pin; refused before grading" % (name, draft))
    return None


def _identity_graded(obs, pair, draft, pins, name, needs_draft):
    """The FAIL side of the identity contract: the observation must carry this pair's admitted
    target digest, and for drafter-involving checks this pair's admitted drafter digest. A
    wrong-but-valid digest is refused exactly as check_decode_single refuses one, and when the
    modern and historical spellings are both present they must agree with each other too. The pin
    itself is also compared to the admitted EXPECTED digest: a trusted pin that disagrees with the
    admission table is a disagreement inside the gate and is refused, never silently preferred."""
    if pins[pair][2] != EXPECTED[pair][2]:
        return ("FAIL", "%s: pair %s trusted pin %s... != admitted EXPECTED %s... (one gate, two pins)"
                % (name, pair, pins[pair][2][:12], EXPECTED[pair][2][:12]))
    v, key = _digest(obs, "target_sha256", "target_model_sha256")
    if not isinstance(v, str) or not SHA_RE.match(v):
        return ("FAIL", "%s: %s missing/invalid (want the 64-hex pinned digest)" % (name, key))
    if v != pins[pair][2]:
        return ("FAIL", "%s: %s %s... != pinned %s... (wrong-but-valid digest refused)" % (name, key, v[:12], pins[pair][2][:12]))
    if key == "target_sha256" and "target_model_sha256" in obs and obs.get("target_model_sha256") != v:
        return ("FAIL", "%s: target_sha256 and target_model_sha256 disagree (one document, two digests)" % name)
    if needs_draft:
        if pins[draft][2] != EXPECTED[draft][2]:
            return ("FAIL", "%s: draft %s trusted pin %s... != admitted EXPECTED %s... (one gate, two pins)"
                    % (name, draft, pins[draft][2][:12], EXPECTED[draft][2][:12]))
        d, dkey = _digest(obs, "draft_sha256", "draft_model_sha256")
        if not isinstance(d, str) or not SHA_RE.match(d):
            return ("FAIL", "%s: %s missing/invalid (want the 64-hex pinned digest)" % (name, dkey))
        if d != pins[draft][2]:
            return ("FAIL", "%s: %s %s... != pinned %s... (wrong-but-valid digest refused)" % (name, dkey, d[:12], pins[draft][2][:12]))
        if dkey == "draft_sha256" and "draft_model_sha256" in obs and obs.get("draft_model_sha256") != d:
            return ("FAIL", "%s: draft_sha256 and draft_model_sha256 disagree (one document, two digests)" % name)
    return None


def _obs_preflight(obs, pair, draft, pins, name, needs_draft):
    """Shared opening for the observation checks: unreadable evidence FAILs, a missing admitted
    digest BLOCKs, and the document must name this pair, carry an explicit synthetic=false, and
    bind the pinned digests. Returns a (verdict, reason) tuple to return, or None to grade on."""
    if obs is None:
        return ("FAIL", "%s: observations unreadable" % name)
    if not isinstance(obs, dict):
        return ("FAIL", "%s: observation document is %s (want a single JSON object)" % (name, type(obs).__name__))
    blocked = _identity_blocked(pair, draft, pins, name, needs_draft)
    if blocked:
        return blocked
    if obs.get("synthetic") is not False:
        return ("FAIL", "%s: synthetic must be an explicit false (got %r); synthetic=true is not release evidence" % (name, obs.get("synthetic")))
    if obs.get("variant") != pair:
        return ("FAIL", "%s: variant %r != admitted pair %r" % (name, obs.get("variant"), pair))
    return _identity_graded(obs, pair, draft, pins, name, needs_draft)


def check_prefix_single(obs, pair, pins):
    """Prefix-hit separation: one fresh and one cached prefill of the same prompt on the pinned
    target, greedy tokens bit-identical after the cached prefix, and the reuse actually
    accounted. synthetic is refused, an unpinned pair blocks, and a cached run that is not
    strictly faster is not a prefix hit."""
    stop = _obs_preflight(obs, pair, None, pins, "prefix", False)
    if stop:
        return stop
    fr = _num(obs, "fresh_prefill_s", "float")
    ca = _num(obs, "cached_prefill_s", "float")
    if fr is None or fr <= 0:
        return ("FAIL", "prefix: fresh_prefill_s %r must be a positive finite number (zero duration refused before division)" % (obs.get("fresh_prefill_s"),))
    if ca is None or ca <= 0:
        return ("FAIL", "prefix: cached_prefill_s %r must be a positive finite number (zero duration refused before division)" % (obs.get("cached_prefill_s"),))
    for k in ("prefix_tokens", "suffix_tokens"):
        n = _num(obs, k, "int")
        if n is None or n <= 0:
            return ("FAIL", "prefix: %s %r must be a positive non-boolean integer" % (k, obs.get(k)))
    if ca >= fr:
        return ("FAIL", "prefix: cached_prefill_s %.6f is not below fresh_prefill_s %.6f (a cached pass that is not faster is not a prefix hit)" % (ca, fr))
    try:
        derived = fr / ca
    except (OverflowError, ZeroDivisionError):
        return ("FAIL", "prefix: derived speedup nonfinite from fresh_prefill_s=%r cached_prefill_s=%r (refused before scoring)" % (obs.get("fresh_prefill_s"), obs.get("cached_prefill_s")))
    if not math.isfinite(derived):
        return ("FAIL", "prefix: derived speedup nonfinite (fresh/cached overflows); refused before scoring")
    if "speedup" in obs:
        sp = _num(obs, "speedup", "float")
        if sp is None or sp <= 0:
            return ("FAIL", "prefix: explicitly supplied speedup invalid (want positive finite number, got %r)" % (obs.get("speedup"),))
        if abs(derived - sp) > 0.005 * max(sp, 1e-9):
            return ("FAIL", "prefix: contradictory speedups: reported %.4f vs fresh_prefill_s/cached_prefill_s %.4f" % (sp, derived))
    if not _is_true(obs.get("parity_exact")):
        return ("FAIL", "prefix: parity_exact must be an actual boolean true (got %r); greedy token ids after the cached prefix must match the fresh prefill bit-for-bit" % (obs.get("parity_exact"),))
    saved = _num(obs, "kv_bytes_saved", "int")
    reused = _num(obs, "reused_tokens", "int")
    if not (saved is not None and saved >= 0) and not (reused is not None and reused == _num(obs, "prefix_tokens", "int")):
        return ("FAIL", "prefix: no reuse accounting: kv_bytes_saved %r is not a nonnegative integer and reused_tokens %r != prefix_tokens %r"
                % (obs.get("kv_bytes_saved"), obs.get("reused_tokens"), obs.get("prefix_tokens")))
    return ("PASS", "prefix: pair %s fresh %.3f s vs cached %.3f s over %d prefix + %d suffix tokens, parity exact, reuse accounted (kv_bytes_saved %r / reused_tokens %r)"
            % (pair, fr, ca, _num(obs, "prefix_tokens", "int"), _num(obs, "suffix_tokens", "int"), obs.get("kv_bytes_saved"), obs.get("reused_tokens")))


def check_longctx_single(obs, pair, pins):
    """Long-context acceptance on the pinned target: a power-of-two milestone ceiling of at
    least 8192 actually reached, a prompt beyond it refused, a needle recalled at depth, and
    greedy parity across the admitted KV modes."""
    stop = _obs_preflight(obs, pair, None, pins, "longctx", False)
    if stop:
        return stop
    ceil = _num(obs, "ctx_ceiling", "int")
    if ceil is None or ceil < 8192 or ceil & (ceil - 1) != 0:
        return ("FAIL", "longctx: ctx_ceiling %r must be an integer power of two at least 8192 (milestone ceilings 8192/32768/131072/524288)" % (obs.get("ctx_ceiling"),))
    pt = _num(obs, "prompt_tokens", "int")
    if pt is None or pt <= 0:
        return ("FAIL", "longctx: prompt_tokens %r must be a positive non-boolean integer" % (obs.get("prompt_tokens"),))
    if pt > ceil:
        return ("FAIL", "longctx: prompt_tokens %d exceeds the claimed ctx_ceiling %d (evidence cannot run past the ceiling it claims)" % (pt, ceil))
    if not _is_true(obs.get("negative_over_ceiling_refused")):
        return ("FAIL", "longctx: negative_over_ceiling_refused must be an actual boolean true (got %r); a prompt of ceiling+1 must be refused with a nonzero exit" % (obs.get("negative_over_ceiling_refused"),))
    if not _is_true(obs.get("needle_recalled")):
        return ("FAIL", "longctx: needle_recalled must be an actual boolean true (got %r)" % (obs.get("needle_recalled"),))
    modes = obs.get("kv_modes_tested")
    if not isinstance(modes, list) or not modes:
        return ("FAIL", "longctx: kv_modes_tested %r must be a non-empty list of admitted KV modes" % (modes,))
    for m in modes:
        if not isinstance(m, str) or m not in LONGCTX_KV_MODES:
            return ("FAIL", "longctx: kv_modes_tested entry %r is not an admitted KV mode %s" % (m, sorted(LONGCTX_KV_MODES)))
    if len(set(modes)) != len(modes):
        return ("FAIL", "longctx: kv_modes_tested %r repeats a mode (each mode is credited once)" % (modes,))
    if not _is_true(obs.get("kv_parity_match")):
        return ("FAIL", "longctx: kv_parity_match must be an actual boolean true (got %r); greedy output must match across the tested KV modes" % (obs.get("kv_parity_match"),))
    pre = _num(obs, "prefill_s", "float")
    dec = _num(obs, "decode_tok_s", "float")
    if pre is None or pre <= 0:
        return ("FAIL", "longctx: prefill_s %r must be a positive finite number (zero duration refused before division)" % (obs.get("prefill_s"),))
    if dec is None or dec <= 0:
        return ("FAIL", "longctx: decode_tok_s %r must be a positive finite number (zero rate refused before scoring)" % (obs.get("decode_tok_s"),))
    return ("PASS", "longctx: pair %s prompt %d tokens at ceiling %d, over-ceiling refused, needle recalled, parity across %d KV modes (%s), prefill %.3f s, decode %.2f tok/s"
            % (pair, pt, ceil, len(modes), ",".join(modes), pre, dec))


def check_behavior_single(obs, pair, draft, pins):
    """Behavior acceptance on the pinned pair: every named case passed, produced tokens, never
    looped, and its speculative output is bit-identical to bare greedy. eos_clean is recorded as a
    real boolean but not graded for value: running to the token budget is a legitimate outcome,
    faking the state is not."""
    stop = _obs_preflight(obs, pair, draft, pins, "behavior", True)
    if stop:
        return stop
    if not _is_true(obs.get("chat_template_clean")):
        return ("FAIL", "behavior: chat_template_clean must be an actual boolean true (got %r)" % (obs.get("chat_template_clean"),))
    cases = obs.get("cases")
    if not isinstance(cases, list) or not cases:
        return ("FAIL", "behavior: cases %r must be a non-empty list of case objects" % (cases,))
    for i, case in enumerate(cases):
        if not isinstance(case, dict):
            return ("FAIL", "behavior: cases[%d] is %s (want a JSON object)" % (i, type(case).__name__))
        nm = case.get("name")
        if not isinstance(nm, str) or not nm.strip():
            return ("FAIL", "behavior: cases[%d] has no non-blank name (a failed case must be nameable)" % i)
        if not _is_true(case.get("passed")):
            return ("FAIL", "behavior: case %s failed (passed=%r); every case must pass" % (nm, case.get("passed")))
        tg = _num(case, "tokens_generated", "int")
        if tg is None or tg <= 0:
            return ("FAIL", "behavior: case %s tokens_generated %r must be a positive non-boolean integer" % (nm, case.get("tokens_generated")))
        if not isinstance(case.get("eos_clean"), bool):
            return ("FAIL", "behavior: case %s eos_clean %r must be an actual boolean (a stop at EOS is true, an overran run is false; neither may be faked)" % (nm, case.get("eos_clean")))
        if not _is_true(case.get("no_repetition_loop")):
            return ("FAIL", "behavior: case %s no_repetition_loop must be an actual boolean true (got %r)" % (nm, case.get("no_repetition_loop")))
        if not _is_true(case.get("spec_greedy_bit_identical")):
            return ("FAIL", "behavior: case %s spec_greedy_bit_identical must be an actual boolean true (got %r); speculative output must be bit-identical to bare greedy" % (nm, case.get("spec_greedy_bit_identical")))
    return ("PASS", "behavior: pair %s + draft %s: %d cases all passed with tokens produced, no repetition loops, chat template clean, speculative output bit-identical to bare greedy"
            % (pair, draft, len(cases)))


def check_cliapi_single(obs, pair, pins):
    """Shipped CLI/API acceptance on the pinned target: g9-gen exits 0, the server answers
    /health and /v1/chat/completions, SSE streaming works, an invalid flag is refused with a
    nonzero exit, and the default route is isolated from this pair's opt-ins."""
    stop = _obs_preflight(obs, pair, None, pins, "cliapi", False)
    if stop:
        return stop
    ge = _num(obs, "g9_gen_exit", "int")
    if ge != 0:
        return ("FAIL", "cliapi: g9_gen_exit %r must be the exact non-boolean integer 0" % (obs.get("g9_gen_exit"),))
    for k in ("g9_server_health_ok", "chat_completions_ok", "stream_sse_ok", "invalid_flag_refused", "default_route_isolated"):
        if not _is_true(obs.get(k)):
            return ("FAIL", "cliapi: %s must be an actual boolean true (got %r)" % (k, obs.get(k)))
    return ("PASS", "cliapi: pair %s g9-gen exit 0, health/chat-completions/SSE ok, invalid flag refused, default route isolated" % pair)


def check_rollback_single(obs, pair, draft, pins):
    """Rollback acceptance on the pinned pair: every rejection length 0..block_size-1 exercised,
    target KV bytes exact (linear and bounded, every admitted KV mode), drafter row rings exact,
    post-rollback token ids identical to bare greedy, and the reject-rate cases passed."""
    stop = _obs_preflight(obs, pair, draft, pins, "rollback", True)
    if stop:
        return stop
    bs = _num(obs, "block_size", "int")
    if bs is None or bs < 4:
        return ("FAIL", "rollback: block_size %r must be a non-boolean integer >= 4 (DFlash-2 publishes 16)" % (obs.get("block_size"),))
    rl = obs.get("rejection_lengths_tested")
    if not isinstance(rl, list) or not rl:
        return ("FAIL", "rollback: rejection_lengths_tested %r must be a non-empty list of rejection lengths" % (rl,))
    for x in rl:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            return ("FAIL", "rollback: rejection_lengths_tested entry %r must be a nonnegative non-boolean integer" % (x,))
    if len(set(rl)) != len(rl):
        return ("FAIL", "rollback: rejection_lengths_tested %r repeats a length (each is credited once)" % (rl,))
    missing = next((k for k in range(bs) if k not in set(rl)), None)
    if missing is not None:
        return ("FAIL", "rollback: rejection_lengths_tested does not cover every rejection length 0..block_size-1 (first missing: %d)" % missing)
    for k in ("target_kv_byte_exact", "drafter_ring_byte_exact", "post_rollback_ids_identical", "reject_rate_cases_passed"):
        if not _is_true(obs.get(k)):
            return ("FAIL", "rollback: %s must be an actual boolean true (got %r)" % (k, obs.get(k)))
    return ("PASS", "rollback: pair %s + draft %s: all %d rejection lengths 0..%d exercised, target KV and drafter rings byte-exact, post-rollback ids identical, reject-rate cases passed"
            % (pair, draft, bs, bs - 1))


def _csv_num(v):
    """A finite real number parsed from a CSV field, or None. CSV fields are always strings, so
    this parses instead of type-checking; "True", "" and "fast" all fail to parse and are refused.
    Observation-side numbers go through the existing _num, which already refuses booleans."""
    if v is None:
        return None
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _csv_line_defect(line):
    """Return a reason when a raw results.csv line carries malformed quoting, else None.

    csv.reader is deliberately permissive: it accepts text after a closing quote and runs an
    unterminated quote to the end of input, so a row can still yield exactly ten fields while its
    notes field is not well formed. The defect is visible in the raw text, so this checks the raw
    text and leaves csv.reader to do only the parsing of lines that are already well formed.
    """
    i, n, in_quotes, field_start = 0, len(line), False, True
    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    i += 2
                    continue
                in_quotes = False
                i += 1
                if i < n and line[i] != ",":
                    return "junk after closing quote"
                field_start = True
                continue
            i += 1
            continue
        if ch == '"':
            if not field_start:
                return "quote not at field start"
            in_quotes = True
            field_start = False
            i += 1
            continue
        if ch == ",":
            field_start = True
            i += 1
            continue
        field_start = False
        i += 1
    return "unterminated quoted field" if in_quotes else None


def load_results(path):
    """Strict bench/results.csv loader. The header must be the exact ten columns in the order the
    repository writes them, and every data row must carry exactly ten fields with well-formed
    quoting; a short, long or malformed row is refused with its line number, counted from 2 the way
    the file counts it. Quoted commas are ordinary CSV and parse as one field. Header problems are
    reported separately from row problems. Returns (rows, errors), rows keyed by RESULTS_COLS."""
    if not path:
        return None, ["results file not given (--results)"]
    if not os.path.isfile(path):
        return None, ["results missing: " + path]
    try:
        with open(path, newline="", encoding="utf-8") as f:
            text = f.read()
    except Exception as e:
        return None, ["results unreadable: %s" % e]
    # Split on \n only and drop a trailing \r, which is how CSV records are terminated. The
    # str.splitlines() alternative would also break a line on Unicode separators such as \x0c or
    # \u2028, and one inside a quoted notes field would look like an unterminated quote.
    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    if not lines:
        return None, ["results has zero lines (empty input)"]
    # Header quoting is checked before the column list. The default reader can yield the exact ten
    # columns from a header whose final field opens a quote that never closes, so column equality
    # alone would accept a malformed header. Reported separately from a wrong column list.
    header_defect = _csv_line_defect(lines[0])
    if header_defect:
        return None, ["results: header malformed quoting: %s" % header_defect]
    try:
        header = next(csv.reader([lines[0]]), [])
    except Exception as e:
        return None, ["results unreadable: %s" % e]
    if header != RESULTS_COLS:
        return None, ["results: header %r != repo schema %r (exact ten columns, in order)"
                      % (header, RESULTS_COLS)]
    rows, errs = [], []
    for ln, line in enumerate(lines[1:], 2):
        defect = _csv_line_defect(line)
        if defect:
            errs.append("line %d: malformed quoting: %s" % (ln, defect))
            continue
        try:
            row = next(csv.reader([line]), [])
        except Exception as e:
            errs.append("line %d: unreadable: %s" % (ln, e))
            continue
        if len(row) != len(RESULTS_COLS):
            errs.append("line %d: %d columns != 10 (extra or missing columns rejected per row)"
                        % (ln, len(row)))
            continue
        rows.append(dict(zip(RESULTS_COLS, row)))
    if errs:
        return None, errs
    if not rows:
        return None, ["results has zero data rows"]
    return rows, []


def load_results_observations(path):
    """Observations bound to the results rows: a JSON object with a non-empty "rows" list, or a
    bare non-empty list. Reuses load_json so descriptor handling and reason wording stay shared."""
    obj, errs = load_json(path, "observations")
    if errs:
        return None, errs
    rows = obj.get("rows") if isinstance(obj, dict) else obj
    if not isinstance(rows, list) or not rows:
        return None, ["observations must be a non-empty list of run objects"]
    return rows, []


def check_results_single(rows, obs, pair, draft, pins, r_err=(), o_err=(), p_err=()):
    """Integrity of ONE submitted variant's result rows: run IDs paired in both directions, target
    and drafter roles, exact admitted identity on the row and its observation, metric agreement,
    real boolean state, separate fresh and prefix lanes, positive finite power, and a rate that
    agrees with the measured inputs.

    This is NOT a release qualification. A PASS says the submitted rows are internally consistent
    and bound to the admitted digests for this pair. It does not say the variant may be released,
    and --check all stays fail-closed on its own account. Roles and digests come from the existing
    EXPECTED and ROW_FOR tables, so this check adds no second pin catalog.
    Returns (verdict, reason)."""
    if rows is None:
        return ("FAIL", "results: results loader error: %s" % ("; ".join(r_err or ["results unreadable"])[:200]))
    if obs is None:
        return ("FAIL", "results: observations loader error: %s" % ("; ".join(o_err or ["observations unreadable"])[:200]))
    if pair not in EXPECTED:
        return ("FAIL", "results: unknown --pair %r" % (pair,))
    if draft not in EXPECTED:
        return ("FAIL", "results: unknown --draft %r" % (draft,))
    if pair not in ROW_FOR:
        return ("FAIL", "results: --pair %r is not a target role (drafts are not targets)" % (pair,))
    if draft in ROW_FOR:
        return ("FAIL", "results: --draft %r is not a drafter role (targets are not drafts)" % (draft,))
    if EXPECTED[pair][2] is None:
        return ("BLOCKED", "results: pair %s PENDING-PIN (no admitted expected sha); refused before row grading" % pair)
    if EXPECTED[draft][2] is None:
        return ("BLOCKED", "results: draft %s PENDING-PIN (no admitted expected sha); refused before row grading" % draft)
    # The trusted pin is required, not optional. load_pin returns None for a missing, unreadable,
    # malformed or duplicate pin file, and grading rows against EXPECTED alone would then pass on
    # evidence nobody pinned. Name the loader's own reason so the failure is actionable.
    if pins is None:
        return ("FAIL", "results: trusted pin did not load; %s" % ("; ".join(p_err or ["no pin rows"])[:200]))
    # Both roles must match the admitted file, byte count AND digest, the same three-way comparison
    # check_identity_single makes. A pin that agrees on the digest but disagrees on name or size is
    # still a disagreement, so all three are compared rather than the digest alone.
    for v in (pair, draft):
        efile, ebytes, esha, _ = EXPECTED[v]
        if v not in pins:
            return ("FAIL", "results: %s has no trusted-pin row (--trusted-pin)" % v)
        pfile, pbytes, psha = pins[v]
        if pfile != efile or pbytes != ebytes or psha != esha:
            return ("FAIL", "results: %s admitted identity != trusted pin (file %r vs %r, bytes %r vs %r, digest %s... vs %s...)"
                    % (v, pfile, efile, pbytes, ebytes, str(psha)[:12], esha[:12]))

    ttoken = results_token(EXPECTED[pair][0])
    tsha, dsha = EXPECTED[pair][2], EXPECTED[draft][2]

    obs_by_run = {}
    for o in obs:
        if not isinstance(o, dict):
            return ("FAIL", "results: observation is %s (want a JSON object)" % type(o).__name__)
        rid = o.get("run_id")
        if not isinstance(rid, str) or not rid.strip():
            return ("FAIL", "results: observation missing run_id: %r" % (o,))
        if rid in obs_by_run:
            return ("FAIL", "results: duplicate run_id %s across observations" % rid)
        obs_by_run[rid] = o

    seen, probs = {}, []
    for i, r in enumerate(rows, 2):
        notes = r.get("notes") or ""
        keys = RESULTS_RUN_KEY_RE.findall(notes)
        cites = RESULTS_RUN_RE.findall(notes)
        if not keys:
            probs.append("line %d: %s" % (i, "notes carry run_id= only inside a longer key, not a standalone cite"
                                          if "run_id=" in notes else "notes missing a run_id= cite"))
            continue
        if len(keys) != 1:
            probs.append("line %d: %d run_id= cites in notes, want exactly one (blank, repeated or conflicting)"
                         % (i, len(keys)))
            continue
        if not cites:
            probs.append("line %d: run_id= cite is blank (want a nonblank run identifier)" % i)
            continue
        run = cites[0]
        if run in seen:
            probs.append("line %d: duplicate run_id %s (first at line %d)" % (i, run, seen[run]))
        seen[run] = i
        o = obs_by_run.get(run)
        if o is None:
            probs.append("line %d: unpaired CSV run_id %s (no observation)" % (i, run))
            continue
        metric = (r.get("metric") or "").strip()
        if metric not in RESULTS_SUPPORTED:
            probs.append("line %d: unsupported metric %r (lanes: pp8192/decode vs pp8192-prefix/prefix)" % (i, metric))
            continue
        # A non-string observation metric must fail on its own terms. Calling .strip() on a list or
        # a number would raise AttributeError and turn a graded refusal into a traceback.
        o_metric = o.get("metric")
        if not isinstance(o_metric, str):
            probs.append("line %d: observation metric %r is not a string (lane cannot be compared)" % (i, o_metric))
            continue
        if o_metric.strip() != metric:
            probs.append("line %d: CSV metric %r != observation metric %r" % (i, metric, o_metric))
        model = (r.get("model") or "").strip()
        if model in RESULTS_EXCLUDED_TOKENS:
            probs.append("line %d: model %r is a vision projector (mmproj), not a target" % (i, model))
        if model != ttoken:
            probs.append("line %d: model %r != admitted target token %r (bench convention: filename stem, no extension)"
                         % (i, model, ttoken))
        if o.get("target_model_sha256") != tsha:
            probs.append("line %d: target digest %r != pinned %s... (exact digest)"
                         % (i, str(o.get("target_model_sha256"))[:12], tsha[:12]))
        if o.get("draft_model_sha256") != dsha:
            probs.append("line %d: draft digest %r != pinned %s... (exact digest)"
                         % (i, str(o.get("draft_model_sha256"))[:12], dsha[:12]))
        for k in RESULTS_BOOL_KEYS:
            if k in o and not isinstance(o.get(k), bool):
                probs.append("line %d: observation %s %s must be an actual boolean, got %r (string \"true\" is not a state)" % (i, run, k, o.get(k)))
        if o.get("synthetic") is True:
            probs.append("line %d: refused: synthetic=true (synthetic arithmetic is not release evidence)" % i)
        if o.get("assumed_multiplier") is not None:
            probs.append("line %d: refused vacuous pass: assumed_multiplier present (no assumed multiplier)" % i)
        reuse_excluded, hits_merged = o.get("prefix_reuse_excluded"), o.get("prefix_hits_merged")
        if reuse_excluded is True and hits_merged is True:
            probs.append("line %d: contradictory flags: prefix_reuse_excluded=true while prefix_hits_merged=true" % i)
        if metric == RESULTS_FRESH:
            if o.get("warmup_excluded") is not True:
                probs.append("line %d: warmup_excluded must be true (warmup excluded, explicit fresh state)" % i)
            if reuse_excluded is not True:
                probs.append("line %d: prefix_reuse_excluded must be true for fresh credit (no prefix hits, no reuse)" % i)
            if hits_merged is True:
                probs.append("line %d: CACHED PROMPT credited as fresh (prefix_hits_merged with metric pp8192)" % i)
        elif metric in RESULTS_PREFIX_LANES and hits_merged is not True:
            probs.append("line %d: prefix lane %s lacks evidence of actual reuse (prefix_hits_merged)" % (i, metric))
        pw_csv, pw_obs = _csv_num(r.get("power_w")), _num(o, "power_w", "float")
        if pw_csv is None or pw_csv <= 0:
            probs.append("line %d: CSV power_w %r missing/non-finite/non-positive" % (i, r.get("power_w")))
        if pw_obs is None or pw_obs <= 0:
            probs.append("line %d: observation power_w %r missing/non-finite/non-positive" % (i, o.get("power_w")))
        if o.get("telemetry") is None:
            probs.append("line %d: observation %s missing telemetry" % (i, run))
        if not o.get("switch_states") or not o.get("score_provenance"):
            probs.append("line %d: observation %s missing switch_states/score_provenance" % (i, run))
        pt = _num(o, "prompt_tokens", "int")
        if pt is None or pt <= 0:
            probs.append("line %d: prompt_tokens %r must be a strict positive non-boolean integer" % (i, o.get("prompt_tokens")))
        elif metric in RESULTS_PP_FAMILY and pt != 8192:
            probs.append("line %d: prompt_tokens %r != 8192 (the pp8192 family requires exactly 8192 prompt tokens)" % (i, pt))
        rctx = _csv_num(r.get("ctx"))
        if rctx is None or rctx <= 0:
            probs.append("line %d: ctx %r missing/non-positive (bench convention ctx = prompt+generated)" % (i, r.get("ctx")))
        elif metric in RESULTS_CTX_PROMPT and pt is not None and rctx != pt:
            probs.append("line %d: ctx %r != %d prompt tokens (context guard: ctx is the prompt length on every lane except decode)" % (i, rctx, pt))
        elif metric == "decode" and pt is not None:
            acc = _num(o, "accepted_tokens", "int")
            if acc is not None and acc > 0 and rctx != pt + acc:
                probs.append("line %d: ctx %r != prompt %d + accepted %d = %d (context guard)"
                             % (i, rctx, pt, acc, pt + acc))
        val = _csv_num(r.get("value"))
        if val is None or val <= 0:
            probs.append("line %d: value %r missing/non-finite/non-positive" % (i, r.get("value")))
        el_key = "elapsed_incl_all_costs_s" if metric == "decode" else "elapsed_s"
        el = _num(o, el_key, "float")
        if el is None or el <= 0:
            probs.append("line %d: %s %r missing/non-finite/non-positive" % (i, el_key, o.get(el_key)))
        elif val is not None and val > 0:
            if metric == "decode":
                acc = _num(o, "accepted_tokens", "int")
                bare = _num(o, "bare_tokens_per_s", "float")
                if acc is None or acc <= 0:
                    probs.append("line %d: decode needs accepted_tokens positive int, got %r (boolean counts refused)" % (i, o.get("accepted_tokens")))
                elif abs(acc / el - val) > 0.005 * max(val, 1e-9):
                    probs.append("line %d: decode rate contradictory: value %.2f vs accepted_tokens/%s %.2f" % (i, val, el_key, acc / el))
                if bare is None or bare <= 0:
                    probs.append("line %d: bare_tokens_per_s %r missing/non-positive (bare is separate and never credited as speculative)" % (i, o.get("bare_tokens_per_s")))
            elif metric == RESULTS_FRESH:
                if abs(8192 / el - val) > 0.005 * max(val, 1e-9):
                    probs.append("line %d: pp8192 rate contradictory: value %.2f vs 8192/elapsed %.2f" % (i, val, 8192 / el))
            else:
                derived = pt / el if pt is not None else None
                if derived is not None and abs(derived - val) > 0.005 * max(val, 1e-9):
                    probs.append("line %d: rate contradictory: value %.2f vs prompt_tokens/elapsed %.2f" % (i, val, derived))
    for rid in obs_by_run:
        if rid not in seen:
            probs.append("observation %s unpaired (no CSV row)" % rid)
    prefix_rows = [i for i, r in enumerate(rows, 2) if (r.get("metric") or "").strip() in RESULTS_PREFIX_LANES]
    fresh_rows = [r for r in rows if (r.get("metric") or "").strip() == RESULTS_FRESH]
    if prefix_rows and not fresh_rows:
        probs.append("fresh coverage explicitly missing: only prefix evidence present (fresh pp8192 lane is empty)")
    if probs:
        return ("FAIL", "results: " + "; ".join(probs[:5]))
    lane = "fresh+prefix lanes separate (%d prefix rows)" % len(prefix_rows) if prefix_rows else "fresh lane only"
    return ("PASS", "results: %d rows bind run IDs to pair %s; row integrity verified (exact digests, metric, booleans, lanes, power, rate); prefix lane %s; NOT a release qualification"
            % (len(rows), pair, lane))


def main():
    ap = argparse.ArgumentParser(description="Muse qualification gate (single admitted pair)")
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
    ap.add_argument("--results", default=None,
                    help="bench/results.csv to grade; required for --check results.csv and --check all")
    ap.add_argument("--results-obs", default=None,
                    help="JSON observations paired to the results rows by run_id; required with --results")
    ap.add_argument("--prefix-obs", default=None,
                    help="JSON prefix-hit split-run observation; required for a scored prefix check")
    ap.add_argument("--longctx-obs", default=None,
                    help="JSON long-context ceiling, needle and KV-parity observation; required for a scored longctx check")
    ap.add_argument("--behavior-obs", default=None,
                    help="JSON behavior case-suite observation; required for a scored behavior check")
    ap.add_argument("--cliapi-obs", default=None,
                    help="JSON shipped CLI/API acceptance observation; required for a scored cliapi check")
    ap.add_argument("--rollback-obs", default=None,
                    help="JSON rejection-length and byte-exact rollback observation; required for a scored rollback check")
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
    res_rows, res_err = load_results(a.results) if a.check in ("results.csv", "all") else (None, [])
    res_obs, res_oerr = load_results_observations(a.results_obs) if a.check in ("results.csv", "all") else (None, [])
    pfx_obs, pfx_err = load_json(a.prefix_obs, "prefix-obs") if a.check in ("prefix", "all") else (None, [])
    lng_obs, lng_err = load_json(a.longctx_obs, "longctx-obs") if a.check in ("longctx", "all") else (None, [])
    bhv_obs, bhv_err = load_json(a.behavior_obs, "behavior-obs") if a.check in ("behavior", "all") else (None, [])
    cli_obs, cli_err = load_json(a.cliapi_obs, "cliapi-obs") if a.check in ("cliapi", "all") else (None, [])
    rbk_obs, rbk_err = load_json(a.rollback_obs, "rollback-obs") if a.check in ("rollback", "all") else (None, [])

    sel = ["identity", "kld", "decode", "pp8192", "results.csv",
           "prefix", "longctx", "behavior", "cliapi", "rollback"] if a.check == "all" else [a.check]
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
        elif c == "results.csv":
            results[c] = check_results_single(res_rows, res_obs, a.pair, a.draft, pins, res_err, res_oerr, p_err)
        elif c == "prefix":
            if a.prefix_obs is None:
                results[c] = ("BLOCKED", BLOCKED_CHECKS["prefix"])
            elif pfx_obs is not None:
                results[c] = check_prefix_single(pfx_obs, a.pair, pins)
            else:
                results[c] = ("FAIL", "prefix: " + "; ".join(pfx_err))
        elif c == "longctx":
            if a.longctx_obs is None:
                results[c] = ("BLOCKED", BLOCKED_CHECKS["longctx"])
            elif lng_obs is not None:
                results[c] = check_longctx_single(lng_obs, a.pair, pins)
            else:
                results[c] = ("FAIL", "longctx: " + "; ".join(lng_err))
        elif c == "behavior":
            if a.behavior_obs is None:
                results[c] = ("BLOCKED", BLOCKED_CHECKS["behavior"])
            elif bhv_obs is not None:
                results[c] = check_behavior_single(bhv_obs, a.pair, a.draft, pins)
            else:
                results[c] = ("FAIL", "behavior: " + "; ".join(bhv_err))
        elif c == "cliapi":
            if a.cliapi_obs is None:
                results[c] = ("BLOCKED", BLOCKED_CHECKS["cliapi"])
            elif cli_obs is not None:
                results[c] = check_cliapi_single(cli_obs, a.pair, pins)
            else:
                results[c] = ("FAIL", "cliapi: " + "; ".join(cli_err))
        elif c == "rollback":
            if a.rollback_obs is None:
                results[c] = ("BLOCKED", BLOCKED_CHECKS["rollback"])
            elif rbk_obs is not None:
                results[c] = check_rollback_single(rbk_obs, a.pair, a.draft, pins)
            else:
                results[c] = ("FAIL", "rollback: " + "; ".join(rbk_err))
        else:
            results[c] = ("BLOCKED", BLOCKED_CHECKS.get(
                c, "no implementation in this harness; not a scored check"))
        print("%s %s: %s" % (results[c][0], c, results[c][1]))
        any_fail = any_fail or results[c][0] != "PASS"
    print("retained (not scored): " + " | ".join(RETAINED))
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
