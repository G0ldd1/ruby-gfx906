#!/usr/bin/env python3
"""Portable regression tests for Muse qualification.

Self-contained. Standard library only, and every input is generated privately under a temporary
directory by this file. It reads no fixture from a repository tree, no preserved evidence set, no
frozen script copy and no agent scratch path, so it runs from a clean checkout at any working
directory and leaves nothing behind.

    python -m unittest -v muse_qualify_test

The module under test is tests/muse_qualify.py, loaded by path from this file's own directory.
Bytecode writing is suppressed around that load so no __pycache__ lands beside the module.

Expectations are known-answer: the admitted model pins, binding rows and rate bands are written out
here as literals and asserted against the module tables, so an accidental edit to EXPECTED, ROW_FOR
or TARGETS fails here instead of being absorbed by a fixture derived from the same table.

Every PASS below is on SYNTHETIC evidence carrying a synthetic bound and mean. None of it is
release evidence. "No synthetic release claim" is enforced two ways: the KLD PASS reason must quote
the synthetic bound and mean, and --check all must stay nonzero on the same complete tree.

Scenario map:
  S1  stdlib-only imports; arbitrary cwd and spaced paths; canonical identity and KLD PASS
      separately; admitted UD/INT4 pins and rows untouched
  S2  duplicate valid-last and every malformed records shape fail with a specific reason, no
      traceback and no partial credit
  S3  old alias, unpinned follow-ups with a matching record, and the pending drafter never pass
      and never crash
  S4  each override and both refuse and are named; records take priority; duplicate gate rows refuse
  S5  wrong publisher/base/receipt/pin and cross-control fail; bad means and bounds fail closed;
      zero and exact bound pass on valid inputs
  S6  synthetic decode and wrong pp digest fail; --check all stays nonzero after an earlier
      subcheck PASSed
  S7  no leaked loader handles; nothing persists outside the temporary root
"""
import gc
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
QUALIFY_PATH = os.path.join(HERE, "muse_qualify.py")

ISTA = "GSQ-RCO-IQ3_XXS"
DRAFT = "META-DRAFT"
UD = "UD-IQ2_XXS"
INT4 = "INT4-Q4_K"
PENDING_DRAFT = "GSQ-DRAFT"
UNPINNED = ["GSQ-RCO-IQ2_S", "GSQ-RCO-IQ2_XS", "GSQ-RCO-IQ3_S"]

CANON_ROW = "muse-glimmer-ista-gsq-rco-iq3xxs"
OLD_ALIAS_ROW = "muse-glimmer-gsqrco-iq3xxs"
UD_ROW = "muse-glimmer-ud-iq2xxs"
INT4_ROW = "muse-glimmer-int4-q4k"

# Known-answer admitted model pins and byte counts. Literals on purpose: these are the values the
# qualification gate is supposed to hold, so a fixture built from Q.EXPECTED could not detect an
# edit to it.
ISTA_SHA = "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"
ISTA_BYTES = 12627774976
ISTA_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
DRAFT_SHA = "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
DRAFT_BYTES = 1883980192
DRAFT_FILE = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
UD_SHA = "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339"
UD_BYTES = 10740580128
UD_FILE = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
INT4_SHA = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"
INT4_BYTES = 15686273440
INT4_FILE = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
GSQ_DRAFT_SHA = "0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745"
GSQ_DRAFT_BYTES = 1883988992
GSQ_DRAFT_FILE = "dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
GSQ_IQ2S_SHA = "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"
GSQ_IQ2S_BYTES = 11805729024
GSQ_IQ2S_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf"
GSQ_IQ2XS_SHA = "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"
GSQ_IQ2XS_BYTES = 10989277440
GSQ_IQ2XS_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf"
GSQ_IQ3S_SHA = "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5"
GSQ_IQ3S_BYTES = 13442362880
GSQ_IQ3S_FILE = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf"
PENDING_EXPECTED_PATCH = {
    "GSQ-DRAFT": (GSQ_DRAFT_FILE, GSQ_DRAFT_BYTES, None, "PENDING-PIN"),
    "GSQ-RCO-IQ2_S": (GSQ_IQ2S_FILE, GSQ_IQ2S_BYTES, None, "PENDING-PIN"),
    "GSQ-RCO-IQ2_XS": (GSQ_IQ2XS_FILE, GSQ_IQ2XS_BYTES, None, "PENDING-PIN"),
    "GSQ-RCO-IQ3_S": (GSQ_IQ3S_FILE, GSQ_IQ3S_BYTES, None, "PENDING-PIN"),
}

# The model column of bench/results.csv holds the admitted GGUF filename STEM. These are written out
# as literals so the convention is pinned independently of Q.results_token: an edit to that helper
# fails here instead of being absorbed by a fixture that calls it.
ISTA_TOKEN = "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS"
UD_TOKEN = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS"
INT4_TOKEN = "Muse-Glimmer-1.5-30B-INT4-Q4_K"
DRAFT_TOKEN = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K"

# Synthetic evidence constants. The bound and mean are test values, not blessed release numbers.
SYN_BOUND = "0.002000"
SYN_MEAN = 0.001234
SYN_BASE_BYTES = 412194292
SYN_COMMIT = "0000000"
SYN_POWER = 120.5
SYN_DATE = "2026-12-25"

# The exact ten bench/results.csv columns, in the order the repository writes them. A literal on
# purpose: the real header is asserted against it, so an edit to Q.RESULTS_COLS fails here instead
# of being absorbed by a fixture built from the same table.
RESULTS_HEADER = "date,commit,model,metric,value,fork_value,kld_mean,ctx,power_w,notes"

# Rate observations valid for the admitted primary in every respect except the fault under test:
# 1000 tokens over 10.0 s is 100.0 tok/s, above the 72 minimum of the 72-90 decode band, and 8192
# over 16.0 s is 512.0 tok/s inside the 400-600 pp8192 band.
DECODE_OK = {"accepted_tokens": 1000, "elapsed_incl_all_costs_s": 10.0, "acceptance_pct": 80.0,
             "greedy_agreement_pct": 100.0, "bare_tokens_per_s": 40.0}
PP_OK = {"prompt_tokens": 8192, "warmup_excluded": True, "prefix_reuse_excluded": True,
         "elapsed_s": 16.0, "tokens_per_s": 512.0}

# Qualification observation fixtures: valid for the admitted primary in every respect except the fault
# under test. All synthetic; none of them is release evidence. fresh 20.0 s vs cached 4.0 s is a
# derived speedup of 5.0, which is what the contradictory-speedups refusal is graded against.
PREFIX_OK = {"variant": ISTA, "synthetic": False, "target_sha256": ISTA_SHA,
             "fresh_prefill_s": 20.0, "cached_prefill_s": 4.0,
             "prefix_tokens": 4096, "suffix_tokens": 4096,
             "parity_exact": True, "kv_bytes_saved": 8388608, "reused_tokens": 4096}
LONGCTX_OK = {"variant": ISTA, "synthetic": False, "target_sha256": ISTA_SHA,
              "ctx_ceiling": 131072, "prompt_tokens": 131072,
              "negative_over_ceiling_refused": True, "needle_recalled": True,
              "kv_modes_tested": ["f16", "k=f16,v=q8_0", "q8_0"], "kv_parity_match": True,
              "prefill_s": 240.0, "decode_tok_s": 41.0}
BEHAVIOR_CASE = {"name": "structured-list", "passed": True, "tokens_generated": 220,
                 "eos_clean": True, "no_repetition_loop": True, "spec_greedy_bit_identical": True}
BEHAVIOR_OK = {"variant": ISTA, "synthetic": False, "target_sha256": ISTA_SHA,
               "draft_sha256": DRAFT_SHA, "chat_template_clean": True,
               "cases": [BEHAVIOR_CASE,
                         {"name": "en-fr-translate", "passed": True, "tokens_generated": 96,
                          "eos_clean": False, "no_repetition_loop": True,
                          "spec_greedy_bit_identical": True}]}
CLIAPI_OK = {"variant": ISTA, "synthetic": False, "target_sha256": ISTA_SHA,
             "g9_gen_exit": 0, "g9_server_health_ok": True, "chat_completions_ok": True,
             "stream_sse_ok": True, "invalid_flag_refused": True, "default_route_isolated": True}
ROLLBACK_OK = {"variant": ISTA, "synthetic": False, "target_sha256": ISTA_SHA,
               "draft_sha256": DRAFT_SHA, "block_size": 16,
               "rejection_lengths_tested": list(range(16)),
               "target_kv_byte_exact": True, "drafter_ring_byte_exact": True,
               "post_rollback_ids_identical": True, "reject_rate_cases_passed": True}

Q = None


def setUpModule():
    global Q
    spec = importlib.util.spec_from_file_location("muse_qualify_under_test", QUALIFY_PATH)
    Q = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(Q)
    finally:
        sys.dont_write_bytecode = saved


def _synthetic_digest(label):
    """A deterministic 64-hex digest for a synthetic fixture. Not a real model or base digest."""
    return hashlib.sha256(("muse qualification synthetic fixture, not a real digest: " + label).encode()).hexdigest()


def _write(path, text):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write_json(path, obj):
    _write(path, json.dumps(obj, indent=2))


def _tsv(variant, fn, nbytes, sha):
    return "%s\t%s\t%s\t%s\n" % (variant, fn, nbytes, sha)


def _csv_field(value):
    """Quote a CSV field the way the csv module writes one, so a fixture with a comma inside a
    note exercises real quoted-comma parsing instead of a hand-escaped string."""
    text = str(value)
    if any(c in text for c in ',"\r\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


class Evidence:
    """One private synthetic evidence tree, generated here and removed by the caller.

    Every path lives under a directory name containing spaces, and every path handed to the module
    is absolute, so a clean run exercises spaced paths and an arbitrary working directory without
    any fixture living outside the temporary root.
    """

    def __init__(self, root, pair=ISTA, draft=DRAFT):
        self.root = root
        self.pair = pair
        self.draft = draft
        self.row = Q.ROW_FOR.get(pair)
        self.efile, self.ebytes, self.esha, _ = Q.EXPECTED[pair]
        # The model column carries the stem, not the file name with its extension.
        self.etoken = Q.results_token(self.efile)
        self.dfile, self.dbytes, self.dsha, _ = Q.EXPECTED[draft]
        self.base_file = (self.row or "unbound-row") + ".kldbase"
        self.base_sha = _synthetic_digest("base " + str(self.row))
        self.repo = os.path.join(root, "repo dir with spaces")
        self.tests = os.path.join(self.repo, "tests")
        os.makedirs(self.tests, exist_ok=True)

        self.manifest = os.path.join(root, "manifest.tsv")
        self.pin = os.path.join(root, "trusted-pin.tsv")
        self.records = os.path.join(root, "kld.records.json")
        self.receipt = os.path.join(root, "verification.json")
        self.scores = os.path.join(root, "kld-obs.json")
        self.gate = os.path.join(self.tests, "gate.conf")
        self.results = os.path.join(root, "results dir with spaces", "results.csv")
        self.results_obs = os.path.join(root, "results dir with spaces", "results-obs.json")

        self.write_manifest()
        self.write_pin()
        self.write_gate()
        self.write_records()
        self.write_receipt()
        self.write_scores()
        self.write_results()
        self.write_results_obs()

    # -- writers ---------------------------------------------------------------

    def write_manifest(self):
        _write(self.manifest, "# synthetic manifest generated by muse_qualify_test\n"
                             + _tsv(self.pair, self.efile, self.ebytes, self.esha)
                             + _tsv(self.draft, self.dfile, self.dbytes, self.dsha))

    def write_pin(self):
        _write(self.pin, "# synthetic trusted pin generated by muse_qualify_test\n"
                         + _tsv(self.pair, self.efile, self.ebytes, self.esha)
                         + _tsv(self.draft, self.dfile, self.dbytes, self.dsha)
                         + _tsv(self.pair + "-base", self.base_file, SYN_BASE_BYTES, self.base_sha))

    def write_pin_tampered(self, variant, field, value):
        """Rewrite the trusted pin with ONE field of ONE row replaced and every other row left
        admitted. field is "file", "bytes" or "sha". This is how the three-way identity comparison is
        exercised: a pin that still agrees on the digest but disagrees on name or byte count must
        fail, which a digest-only comparison would wave through."""
        rows = [(self.pair, self.efile, self.ebytes, self.esha),
                (self.draft, self.dfile, self.dbytes, self.dsha),
                (self.pair + "-base", self.base_file, SYN_BASE_BYTES, self.base_sha)]
        out = []
        for v, fn, nb, sh in rows:
            if v == variant:
                if field == "file":
                    fn = value
                elif field == "bytes":
                    nb = value
                else:
                    sh = value
            out.append(_tsv(v, fn, nb, sh))
        _write(self.pin, "# synthetic trusted pin generated by muse_qualify_test\n" + "".join(out))

    def write_gate(self, bound=SYN_BOUND, row=None):
        _write(self.gate, "# synthetic gate generated by muse_qualify_test\n"
                          + "%s\t-\t%s\t%s\n" % (row or self.row, self.base_file, bound))

    def write_records(self, rows=None):
        _write_json(self.records, {"format": "synthetic-muse-records",
                                   "records": rows if rows is not None else [self.record()]})

    def write_receipt(self, **over):
        rcpt = {"verifier_exit": 0,
                "verifier_line": "PASS %s: synthetic fixture, not a release receipt" % self.row,
                "verifier_row": self.row,
                "model_file": self.efile, "model_sha256": self.esha,
                "base_file": self.base_file, "base_sha256": self.base_sha}
        rcpt.update(over)
        _write_json(self.receipt, rcpt)

    def write_scores(self, mean=SYN_MEAN, row=None):
        _write_json(self.scores, {"kld-mean-kld": {row or self.row: mean}})

    # -- results.csv fixture ----------------------------------------------------

    def results_row(self, metric, run, value, ctx, **over):
        """One synthetic bench/results.csv row. Every row cites its run_id in notes, the way a real
        submitted row must, so pairing is exercised rather than assumed."""
        row = {"date": SYN_DATE, "commit": SYN_COMMIT, "model": self.etoken, "metric": metric,
               "value": value, "fork_value": "", "kld_mean": "", "ctx": ctx,
               "power_w": str(SYN_POWER),
               "notes": "synthetic fixture, not release evidence; run_id=%s" % run}
        row.update(over)
        return row

    def results_observation(self, run, metric, **over):
        """The observation a results row pairs with. Bound to this tree's admitted digests."""
        obs = {"run_id": run, "metric": metric,
               "target_model_sha256": self.esha, "draft_model_sha256": self.dsha,
               "power_w": SYN_POWER, "warmup_excluded": True, "prefix_reuse_excluded": True,
               "prefix_hits_merged": False, "telemetry": {"source": "synthetic fixture"},
               "switch_states": ["synthetic"], "score_provenance": "synthetic-muse-score"}
        obs.update(over)
        return obs

    def default_results(self):
        """Fresh pp8192 and decode rows, each arithmetically consistent with its observation:
        8192/16.0 = 512.0 tok/s, and 1000/10.0 = 100.0 tok/s accepted."""
        return [self.results_row("pp8192", "syn-pp-fresh", "512.0", "8192"),
                self.results_row("decode", "syn-dec", "100.0", "1128")]

    def default_results_obs(self):
        return [self.results_observation("syn-pp-fresh", "pp8192", prompt_tokens=8192, elapsed_s=16.0),
                self.results_observation("syn-dec", "decode", prompt_tokens=128, accepted_tokens=1000,
                                         elapsed_incl_all_costs_s=10.0, bare_tokens_per_s=40.0)]

    def write_results(self, rows=None):
        rows = rows if rows is not None else self.default_results()
        _write(self.results, RESULTS_HEADER + "\n"
                       + "".join(",".join(_csv_field(r[c]) for c in Q.RESULTS_COLS) + "\n" for r in rows))

    def write_results_obs(self, obs=None):
        obs = obs if obs is not None else self.default_results_obs()
        _write_json(self.results_obs, {"format": "synthetic-muse-results", "rows": obs})

    def grade_results(self, inp=None):
        """Grade the fixture through the module's own loaders and check, exactly as main() does.
        Named apart from the self.results path attribute, which would otherwise shadow it."""
        inp = inp or self.load()
        rows, r_err = Q.load_results(self.results)
        obs, o_err = Q.load_results_observations(self.results_obs)
        return Q.check_results_single(rows, obs, self.pair, self.draft, inp["pins"], r_err, o_err,
                                      inp["p_err"])

    def record(self, **over):
        rec = {"row": self.row, "model_id": self.row,
               "model_file": self.efile, "model_bytes": self.ebytes, "model_sha256": self.esha,
               "base_file": self.base_file, "base_sha256": self.base_sha, "rc": 0}
        rec.update(over)
        return rec

    # -- loaders and checks ----------------------------------------------------

    def load(self):
        """Load every input through the module's own loaders, exactly as main() does."""
        rows, m_err = Q.load_tsv(self.manifest)
        records, r_err = Q.load_records(self.records)
        gate, g_err = Q.load_gate(self.repo)
        pins, p_err = Q.load_pin(self.pin)
        receipt, c_err = Q.load_json(self.receipt, "receipt")
        k_obs, k_err = Q.load_json(self.scores, "kld-obs")
        k_scores = (k_obs or {}).get("kld-mean-kld") if isinstance(k_obs, dict) else None
        return {"rows": rows, "m_err": m_err, "records": records, "r_err": r_err,
                "gate": gate, "g_err": g_err, "pins": pins, "p_err": p_err,
                "receipt": receipt, "c_err": c_err, "k_scores": k_scores, "k_err": k_err}

    def kld(self, inp=None):
        inp = inp or self.load()
        return Q.check_kld_single(inp["records"], inp["gate"], inp["receipt"], inp["k_scores"],
                                  self.pair, inp["pins"], inp["g_err"], inp["r_err"])

    def identity(self, inp=None):
        inp = inp or self.load()
        return Q.check_identity_single(inp["rows"], self.pair, self.draft, inp["pins"])

    # -- command line ----------------------------------------------------------

    def argv(self, check, **extra):
        args = [sys.executable, QUALIFY_PATH, "--check", check,
                "--pair", self.pair, "--draft", self.draft,
                "--manifest", self.manifest, "--records", self.records,
                "--repo", self.repo, "--trusted-pin", self.pin,
                "--receipt", self.receipt, "--kld-obs", self.scores]
        for key, value in extra.items():
            args += ["--" + key.replace("_", "-"), value]
        return args

    def run(self, check, cwd, **extra):
        return subprocess.run(self.argv(check, **extra), capture_output=True, text=True, cwd=cwd)


class QualCase(unittest.TestCase):
    """Base class: one private tree per test, removed afterwards, nothing persistent."""

    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="muse-qualify-")
        self.root = os.path.join(self.base, "evidence dir with spaces")
        os.makedirs(self.root)
        self._cwd = os.getcwd()

    def tearDown(self):
        os.chdir(self._cwd)
        shutil.rmtree(self.base, ignore_errors=True)

    def tree(self, **kw):
        return Evidence(self.root, **kw)

    def elsewhere(self):
        """An arbitrary working directory that is neither the tree nor the repository."""
        path = os.path.join(self.base, "elsewhere cwd")
        os.makedirs(path, exist_ok=True)
        return path

    def snapshot(self):
        out = {}
        for base, _dirs, files in os.walk(self.base):
            for name in files:
                full = os.path.join(base, name)
                out[os.path.relpath(full, self.base)] = os.path.getsize(full)
        return out

    @staticmethod
    def verdicts(stdout):
        """The PASS/FAIL/BLOCKED verdict lines, in the order the harness printed them."""
        out = []
        for line in stdout.splitlines():
            token = line.partition(" ")[0]
            if token in ("PASS", "FAIL", "BLOCKED"):
                out.append(line)
        return out


class TestS1CleanTreeAndAdmittedPins(QualCase):
    """Scenario 1."""

    def test_only_standard_library_is_imported(self):
        """No untracked dependency: every import in the module under test is a stdlib module."""
        with open(QUALIFY_PATH, encoding="utf-8") as fh:
            src = fh.read()
        names = set()
        for line in src.splitlines():
            if line.startswith("import ") or line.startswith("from "):
                names.add(line.split()[1].split(".")[0])
        self.assertTrue(names, "no import found; the scan is not working")
        stdlib = getattr(sys, "stdlib_module_names", None)
        self.assertIsNotNone(stdlib, "sys.stdlib_module_names needs Python 3.10+")
        for name in sorted(names):
            with self.subTest(module=name):
                self.assertIn(name, stdlib)

    def test_canonical_identity_and_kld_pass_separately(self):
        """Complete synthetic evidence: identity PASSes and KLD PASSes in separate invocations,
        from an arbitrary working directory, with spaced paths throughout."""
        ev = self.tree()
        cwd = self.elsewhere()

        ident = ev.run("identity", cwd=cwd)
        self.assertEqual(0, ident.returncode, ident.stdout + ident.stderr)
        self.assertEqual([], [l for l in self.verdicts(ident.stdout) if not l.startswith("PASS ")])
        self.assertIn("match manifest/pin exactly", ident.stdout)
        self.assertEqual("", ident.stderr)

        kld = ev.run("kld", cwd=cwd)
        self.assertEqual(0, kld.returncode, kld.stdout + kld.stderr)
        self.assertEqual([], [l for l in self.verdicts(kld.stdout) if not l.startswith("PASS ")])
        # The PASS reason must quote the synthetic bound and mean, so no reader can mistake it for
        # a release measurement.
        self.assertIn("%.6f" % SYN_MEAN, kld.stdout)
        self.assertIn(SYN_BOUND, kld.stdout)
        self.assertEqual("", kld.stderr)

    def test_pending_manifest_prefix_never_satisfies_identity_or_trusted_pin(self):
        ev = self.tree()
        for sentinel in ("PENDING-PIN", "PENDING-REVIEW"):
            with self.subTest(sentinel=sentinel):
                row = _tsv(ev.pair, ev.efile, ev.ebytes, sentinel)
                _write(ev.manifest, row + _tsv(ev.draft, ev.dfile, ev.dbytes, ev.dsha))
                rows, errors = Q.load_tsv(ev.manifest)
                self.assertEqual([], errors)
                self.assertEqual(sentinel, rows[0][3])
                result = ev.run("identity", cwd=self.elsewhere())
                self.assertNotEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertNotIn("PASS identity", result.stdout)
                ev.write_pin_tampered(ev.pair, "sha", sentinel)
                _, pin_errors = Q.load_pin(ev.pin)
                self.assertTrue(pin_errors)
                ev.write_pin()

    def test_admitted_pins_rows_and_bands_are_untouched(self):
        """Known-answer control on the admitted tables: UD, INT4, the primary and the drafter keep
        their pins, byte counts, files and binding rows, and the rate bands are unchanged."""
        expected = {
            ISTA: (ISTA_FILE, ISTA_BYTES, ISTA_SHA, CANON_ROW),
            UD: (UD_FILE, UD_BYTES, UD_SHA, UD_ROW),
            INT4: (INT4_FILE, INT4_BYTES, INT4_SHA, INT4_ROW),
            DRAFT: (DRAFT_FILE, DRAFT_BYTES, DRAFT_SHA, None),
            PENDING_DRAFT: (GSQ_DRAFT_FILE, GSQ_DRAFT_BYTES, GSQ_DRAFT_SHA, None),
            "GSQ-RCO-IQ2_S": (GSQ_IQ2S_FILE, GSQ_IQ2S_BYTES, GSQ_IQ2S_SHA, "muse-glimmer-gsqrco-iq2s"),
            "GSQ-RCO-IQ2_XS": (GSQ_IQ2XS_FILE, GSQ_IQ2XS_BYTES, GSQ_IQ2XS_SHA, "muse-glimmer-gsqrco-iq2xs"),
            "GSQ-RCO-IQ3_S": (GSQ_IQ3S_FILE, GSQ_IQ3S_BYTES, GSQ_IQ3S_SHA, "muse-glimmer-gsqrco-iq3s"),
        }
        for pair, (efile, ebytes, esha, row) in expected.items():
            with self.subTest(pair=pair):
                self.assertEqual(efile, Q.EXPECTED[pair][0])
                self.assertEqual(ebytes, Q.EXPECTED[pair][1])
                self.assertEqual(esha, Q.EXPECTED[pair][2])
                self.assertEqual(row, Q.ROW_FOR.get(pair))
        self.assertEqual((72, 90), Q.TARGETS[ISTA]["decode"])
        self.assertEqual((400, 600), Q.TARGETS[ISTA]["pp8192"])
        self.assertEqual((95, 120), Q.TARGETS[UD]["decode"])
        self.assertEqual((450, 650), Q.TARGETS[UD]["pp8192"])


class TestS2RecordsRefusals(QualCase):
    """Scenario 2."""

    MALFORMED = [
        ("malformed-json", "{not json"),
        ("top-level-list", json.dumps([1, 2])),
        ("top-level-null", "null"),
        ("no-records-key", json.dumps({"format": "x"})),
        ("records-empty", json.dumps({"records": []})),
        ("records-dict", json.dumps({"records": {}})),
        ("entry-not-object", json.dumps({"records": ["x"]})),
        ("row-missing", json.dumps({"records": [{"model_id": "a"}]})),
        ("row-null", json.dumps({"records": [{"row": None}]})),
        ("row-not-string", json.dumps({"records": [{"row": 5}]})),
        ("row-blank", json.dumps({"records": [{"row": "   "}]})),
    ]
    NEEDLE = {
        "malformed-json": "records unreadable",
        "top-level-list": "top level is list",
        "top-level-null": "top level is NoneType",
        "no-records-key": 'has no "records" key',
        "records-empty": "zero managed rows",
        "records-dict": "records is dict",
        "entry-not-object": "records[0] is str",
        "row-missing": 'has no "row" name',
        "row-null": "row name is null",
        "row-not-string": "row name 5 is int",
        "row-blank": "row name is blank",
    }

    def test_malformed_records_fail_closed_with_a_specific_reason(self):
        """Every malformed shape fails closed: no exception, no records object, and a reason that
        names the actual defect rather than one generic message."""
        for label, text in self.MALFORMED:
            with self.subTest(shape=label):
                ev = self.tree()
                _write(ev.records, text)
                try:
                    records, errs = Q.load_records(ev.records)
                except Exception as exc:
                    self.fail("load_records raised %s: %s" % (type(exc).__name__, exc))
                self.assertIsNone(records)
                self.assertTrue(errs)
                for e in errs:
                    self.assertIsInstance(e, str)
                    self.assertTrue(e.strip())
                self.assertIn(self.NEEDLE[label], "; ".join(errs))
                verdict, reason = ev.kld()
                self.assertEqual("FAIL", verdict)
                self.assertIn(self.NEEDLE[label], reason)
                self.assertNotIn("PASS", reason)

    def test_duplicate_records_fail_in_both_orders(self):
        """A duplicate row fails in BOTH orders. The valid-last order is the false-pass vector: a
        last-wins loader would drop the defect and grade the valid copy."""
        ev = self.tree()
        valid = ev.record()
        conflicting = ev.record(model_sha256=_synthetic_digest("wrong model digest"))
        for label, rows in (("valid-first", [valid, conflicting]),
                            ("valid-last", [conflicting, valid]),
                            ("identical", [dict(valid), dict(valid)])):
            with self.subTest(order=label):
                ev.write_records(rows=rows)
                records, errs = Q.load_records(ev.records)
                self.assertIsNone(records)
                joined = "; ".join(errs)
                self.assertIn("duplicate row", joined)
                self.assertIn(CANON_ROW, joined)
                self.assertIn("never last-wins", joined)
                verdict, reason = ev.kld()
                self.assertEqual("FAIL", verdict)
                self.assertIn("duplicate row", reason)
                self.assertNotIn("PASS", reason)

    def test_duplicate_valid_last_fails_on_the_command_line(self):
        """The same false-pass vector end to end: --check kld and --check inventory each refuse with
        the specific reason and exit 1, with no traceback."""
        ev = self.tree()
        ev.write_records(rows=[ev.record(model_sha256=_synthetic_digest("wrong model digest")),
                               ev.record()])
        for check in ("kld", "inventory"):
            with self.subTest(check=check):
                proc = ev.run(check, cwd=self.elsewhere())
                self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
                self.assertEqual("", proc.stderr)
                self.assertIn("FAIL " + check, proc.stdout)
                self.assertIn("records loader error", proc.stdout)
                self.assertIn("duplicate row", proc.stdout)
                self.assertNotIn("PASS " + check, proc.stdout)


class TestS3NeverPassNeverCrash(QualCase):
    """Scenario 3."""

    def test_old_alias_record_blocks_and_never_crashes(self):
        """A record keyed by the unregistered old alias is not the canonical binding, so the check
        BLOCKS naming the canonical row instead of resolving a different row or raising."""
        ev = self.tree()
        ev.write_records(rows=[ev.record(row=OLD_ALIAS_ROW, model_id=OLD_ALIAS_ROW)])
        try:
            verdict, reason = ev.kld()
        except Exception as exc:
            self.fail("check_kld_single raised %s: %s" % (type(exc).__name__, exc))
        self.assertEqual("BLOCKED", verdict)
        self.assertIn(CANON_ROW, reason)
        self.assertIn("no record for", reason)
        self.assertNotIn("PASS", reason)

    def test_unpinned_followups_block_with_a_matching_record(self):
        """An unpinned variant carries no admitted digest. With a NONEMPTY record whose
        model_sha256 is a well-formed digest, the check BLOCKS before the identity comparison; the
        defect it replaces was TypeError: 'NoneType' object is not subscriptable."""
        with mock.patch.dict(Q.EXPECTED, PENDING_EXPECTED_PATCH):
            for variant in UNPINNED:
                with self.subTest(variant=variant):
                    ev = self.tree(pair=variant)
                    row = Q.ROW_FOR[variant]
                    ev.write_records(rows=[ev.record(row=row, model_id=row,
                                                     model_sha256=_synthetic_digest("follow-up " + variant))])
                    try:
                        verdict, reason = ev.kld()
                    except TypeError as exc:
                        self.fail("TypeError regressed on %s: %s" % (variant, exc))
                    self.assertEqual("BLOCKED", verdict)
                    self.assertIn("PENDING-PIN", reason)
                    self.assertIn(variant, reason)
                    self.assertNotIn("PASS", reason)

    def test_pending_drafter_never_passes(self):
        """An unpinned drafter is admitted in name only: as --draft it BLOCKS identity, and as
        --pair it has no gate row, so it FAILs. Neither can PASS."""
        with mock.patch.dict(Q.EXPECTED, PENDING_EXPECTED_PATCH):
            ev = self.tree()
            inp = ev.load()

            verdict, reason = Q.check_identity_single(inp["rows"], ISTA, PENDING_DRAFT, inp["pins"])
            self.assertEqual("BLOCKED", verdict)
            self.assertIn("PENDING-PIN", reason)
            self.assertIn(PENDING_DRAFT, reason)

            verdict2, reason2 = Q.check_kld_single(inp["records"], inp["gate"], inp["receipt"],
                                                   inp["k_scores"], PENDING_DRAFT, inp["pins"],
                                                   inp["g_err"], inp["r_err"])
            self.assertEqual("FAIL", verdict2)
            self.assertIn("no gate row for pair", reason2)


class TestS4OverridesAndGate(QualCase):
    """Scenario 4."""

    def _override(self, ev, name, text):
        _write(os.path.join(ev.tests, name), text)

    def test_each_override_refuses_and_is_named(self):
        """gate.local alone, models.local alone and both together each refuse qualification and
        name the override. gate.local is named first. Refusal is on presence alone, so a file
        identical to gate.conf or an empty file is refused too."""
        ev = self.tree()
        with open(ev.gate, encoding="utf-8") as fh:
            conf = fh.read()
        line = "%s\t-\t%s\t0.050000\n" % (CANON_ROW, CANON_ROW)
        cases = [
            ("gate.local", {"gate.local": line}, ["gate.local"]),
            ("models.local", {"models.local": line}, ["models.local"]),
            ("both", {"gate.local": line, "models.local": line}, ["gate.local", "models.local"]),
            ("gate.local identical to gate.conf", {"gate.local": conf}, ["gate.local"]),
            ("gate.local empty", {"gate.local": ""}, ["gate.local"]),
            ("models.local identical to gate.conf", {"models.local": conf}, ["models.local"]),
            ("models.local empty", {"models.local": ""}, ["models.local"]),
        ]
        for label, files, named in cases:
            with self.subTest(override=label):
                fresh = self.tree()
                # Clear any override a previous case left behind, so each case really tests the
                # single-override, both-override and absent-override states it names.
                for stale in ("gate.local", "models.local"):
                    path = os.path.join(fresh.tests, stale)
                    if os.path.isfile(path):
                        os.remove(path)
                for name, text in files.items():
                    self._override(fresh, name, text)
                gate, g_err = Q.load_gate(fresh.repo)
                self.assertIsNone(gate)
                joined = "; ".join(g_err)
                for name in named:
                    self.assertIn(name + " override present", joined)
                if len(named) > 1:
                    self.assertLess(joined.index("gate.local"), joined.index("models.local"))
                inp = fresh.load()
                verdict, reason = Q.check_kld_single(inp["records"], gate, inp["receipt"],
                                                     inp["k_scores"], ISTA, inp["pins"], g_err,
                                                     inp["r_err"])
                self.assertEqual("FAIL", verdict)
                self.assertIn("override present", reason)
                self.assertNotIn("PASS", reason)

    def test_records_defect_is_reported_before_an_override(self):
        """Records take priority: with an invalid records file AND an override present, the reason
        names the records defect and not the override, and no credit is given."""
        ev = self.tree()
        self._override(ev, "gate.local", "%s\t-\t%s\t0.050000\n" % (CANON_ROW, CANON_ROW))
        self._override(ev, "models.local", "%s\t-\t%s\t0.050000\n" % (CANON_ROW, CANON_ROW))
        _write(ev.records, json.dumps({"records": [{"row": None}]}))
        records, errs = Q.load_records(ev.records)
        self.assertIsNone(records)
        inp = ev.load()
        verdict, reason = Q.check_kld_single(records, inp["gate"], inp["receipt"], inp["k_scores"],
                                             ISTA, inp["pins"], inp["g_err"], errs)
        self.assertEqual("FAIL", verdict)
        self.assertIn("records loader error", reason)
        self.assertIn("row name is null", reason)
        self.assertNotIn("override present", reason)

    def test_duplicate_gate_rows_refuse(self):
        """A gate file holding the same row twice is refused; gate rows are never last-wins."""
        ev = self.tree()
        with open(ev.gate, encoding="utf-8") as fh:
            first = fh.read()
        _write(ev.gate, first + "%s\t-\t%s\t0.090000\n" % (CANON_ROW, ev.base_file))
        gate, g_err = Q.load_gate(ev.repo)
        self.assertIsNone(gate)
        self.assertIn("duplicate row", "; ".join(g_err))
        inp = ev.load()
        verdict, reason = Q.check_kld_single(inp["records"], gate, inp["receipt"], inp["k_scores"],
                                             ISTA, inp["pins"], g_err, inp["r_err"])
        self.assertEqual("FAIL", verdict)
        self.assertIn("duplicate row", reason)


class TestS5IdentityScoresAndBounds(QualCase):
    """Scenario 5."""

    def test_wrong_record_fields_fail(self):
        """Wrong publisher file, byte count, digest, base file and base digest each fail with a
        reason naming the field."""
        cases = [
            ("model_file", {"model_file": "some-other-publisher.gguf"}, "model_file"),
            ("model_bytes", {"model_bytes": ISTA_BYTES + 1}, "model_bytes"),
            ("model_sha256", {"model_sha256": _synthetic_digest("wrong publisher")}, "model_sha256"),
            ("base_file", {"base_file": "other.kldbase"}, "base_file"),
            ("base_sha256", {"base_sha256": _synthetic_digest("wrong base")}, "base_sha256"),
        ]
        for label, over, needle in cases:
            with self.subTest(field=label):
                ev = self.tree()
                ev.write_records(rows=[ev.record(**over)])
                verdict, reason = ev.kld()
                self.assertEqual("FAIL", verdict)
                self.assertIn(needle, reason)

    def test_wrong_receipt_fails(self):
        """A receipt naming the wrong row, or a non-zero verifier exit, is refused."""
        ev = self.tree()
        ev.write_receipt(verifier_row=OLD_ALIAS_ROW)
        verdict, reason = ev.kld()
        self.assertEqual("FAIL", verdict)
        self.assertIn("verifier_row", reason)

        ev2 = self.tree()
        ev2.write_receipt(verifier_exit=1)
        verdict2, reason2 = ev2.kld()
        self.assertEqual("FAIL", verdict2)
        self.assertIn("verifier_exit", reason2)

    def test_wrong_trusted_pin_fails(self):
        """A trusted pin that disagrees with the manifest is refused by identity, and a base pin
        that disagrees with the record is refused by KLD. Record metadata alone is never a pin."""
        ev = self.tree()
        with open(ev.pin, encoding="utf-8") as fh:
            pin_text = fh.read()
        _write(ev.pin, pin_text.replace(ISTA_SHA, _synthetic_digest("wrong pair pin")))
        verdict, reason = ev.identity()
        self.assertEqual("FAIL", verdict)
        self.assertIn("manifest != trusted pin", reason)

        ev2 = self.tree()
        with open(ev2.pin, encoding="utf-8") as fh:
            pin_text2 = fh.read()
        _write(ev2.pin, pin_text2.replace(ev2.base_sha, _synthetic_digest("wrong base pin")))
        verdict2, reason2 = ev2.kld()
        self.assertEqual("FAIL", verdict2)
        self.assertIn("base_sha256 != trusted-pin base sha", reason2)

    def test_cross_control_does_not_lend_credit(self):
        """A UD record set does not qualify INT4 and an INT4 record set does not qualify UD: each
        control is independent and neither borrows the other's admission."""
        ud = self.tree(pair=UD)
        self.assertEqual("PASS", ud.kld()[0])
        stolen = self.tree(pair=INT4)
        stolen.write_records(rows=[ud.record()])
        verdict, reason = stolen.kld()
        self.assertNotEqual("PASS", verdict)
        self.assertIn("no record for", reason)

        int4 = self.tree(pair=INT4)
        int4.write_records(rows=[int4.record()])
        self.assertEqual("PASS", int4.kld()[0])
        borrowed = self.tree(pair=UD)
        borrowed.write_records(rows=[int4.record()])
        self.assertNotEqual("PASS", borrowed.kld()[0])

    def test_bad_means_fail_closed(self):
        """A missing, negative, nonfinite, boolean or non-numeric mean fails; hashes alone never
        pass."""
        cases = [("negative", -0.001), ("nan", float("nan")), ("inf", float("inf")),
                 ("bool", True), ("string", "0.001"), ("none", None)]
        for label, value in cases:
            with self.subTest(mean=label):
                ev = self.tree()
                ev.write_scores(mean=value)
                verdict, reason = ev.kld()
                self.assertEqual("FAIL", verdict)
                self.assertIn("kld-mean-kld", reason)

        ev = self.tree()
        _write_json(ev.scores, {"kld-mean-kld": {}})
        verdict, reason = ev.kld()
        self.assertEqual("FAIL", verdict)
        self.assertIn("kld-mean-kld", reason)

    def test_bad_bounds_fail_closed(self):
        """An absent sentinel bound is reported as missing wiring, a malformed bound is not numeric,
        and a gate line with too few fields is a loader refusal."""
        ev = self.tree()
        ev.write_gate(bound="-")
        verdict, reason = ev.kld()
        self.assertEqual("FAIL", verdict)
        self.assertIn("ABSENT-WIRING", reason)

        ev2 = self.tree()
        ev2.write_gate(bound="not-a-number")
        verdict2, reason2 = ev2.kld()
        self.assertEqual("FAIL", verdict2)
        self.assertIn("not numeric", reason2)

        ev3 = self.tree()
        _write(ev3.gate, "%s\t-\t%s\n" % (CANON_ROW, ev3.base_file))
        gate, g_err = Q.load_gate(ev3.repo)
        self.assertIsNone(gate)
        self.assertIn("want >=4 fields", "; ".join(g_err))

    def test_zero_and_exact_bound_pass_on_valid_inputs(self):
        """A zero mean and a mean exactly equal to the bound both PASS on otherwise valid inputs;
        a mean over the bound fails."""
        for label, mean in (("zero", 0.0), ("exact", float(SYN_BOUND))):
            with self.subTest(bound=label):
                ev = self.tree()
                ev.write_scores(mean=mean)
                verdict, reason = ev.kld()
                self.assertEqual("PASS", verdict)
                self.assertIn(SYN_BOUND, reason)

        ev = self.tree()
        ev.write_scores(mean=float(SYN_BOUND) + 1e-9)
        verdict, reason = ev.kld()
        self.assertEqual("FAIL", verdict)
        self.assertIn("over bound", reason)


class TestS6ObservationsAndAggregate(QualCase):
    """Scenario 6."""

    def test_synthetic_decode_is_refused(self):
        """A decode observation marked synthetic is refused whatever else is valid; the same
        observation with synthetic=false passes on the same arithmetic."""
        ev = self.tree()
        obs = dict(DECODE_OK)
        obs.update({"variant": ISTA, "synthetic": True, "target_model_sha256": ISTA_SHA,
                    "draft_model_sha256": DRAFT_SHA})
        verdict, reason = Q.check_decode_single(obs, ISTA, DRAFT, ev.load()["pins"])
        self.assertEqual("FAIL", verdict)
        self.assertIn("refused: synthetic=true", reason)

        good = dict(obs)
        good["synthetic"] = False
        verdict2, reason2 = Q.check_decode_single(good, ISTA, DRAFT, ev.load()["pins"])
        self.assertEqual("PASS", verdict2)
        self.assertIn("100.00 tok/s", reason2)

    def test_wrong_pp_digest_is_refused(self):
        """A pp8192 observation whose target digest is not the admitted pin is refused, even though
        every other field is valid."""
        ev = self.tree()
        obs = dict(PP_OK)
        obs.update({"variant": ISTA, "target_model_sha256": UD_SHA})
        verdict, reason = Q.check_pp8192_single(obs, ISTA, ev.load()["pins"])
        self.assertEqual("FAIL", verdict)
        self.assertIn("target_model_sha256", reason)

        good = dict(obs)
        good["target_model_sha256"] = ISTA_SHA
        verdict2, reason2 = Q.check_pp8192_single(good, ISTA, ev.load()["pins"])
        self.assertEqual("PASS", verdict2)
        self.assertIn("512.00 tok/s", reason2)

    def test_check_all_stays_nonzero_after_an_earlier_pass(self):
        """--check all prints PASS for identity and kld, then FAIL for the observations and the
        results input that were not given, and BLOCKED for every unimplemented aggregate check, and
        exits 1. The first subcheck PASS is not the process verdict."""
        ev = self.tree()
        proc = ev.run("all", cwd=self.elsewhere())
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertEqual("", proc.stderr)
        lines = self.verdicts(proc.stdout)
        self.assertIn("PASS identity", proc.stdout)
        self.assertIn("PASS kld", proc.stdout)
        self.assertTrue(any(l.startswith("FAIL ") for l in lines))
        blocked = [l for l in lines if l.startswith("BLOCKED ")]
        self.assertEqual(len(Q.BLOCKED_CHECKS), len(blocked))
        self.assertNotIn("PASS all", proc.stdout)


class TestS7NoLeaksNoPersistence(QualCase):
    """Scenario 7."""

    def test_the_leak_detection_itself_works(self):
        """Positive control: a deliberately leaked descriptor IS reported as a ResourceWarning.
        Without this, the leak test below could pass merely because the detector is blind."""
        path = os.path.join(self.root, "control-leak.json")
        _write_json(path, {"records": []})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fh = open(path, encoding="utf-8")
            json.load(fh)
            del fh
            gc.collect()
        leaked = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertTrue(leaked, "a deliberately leaked handle produced no ResourceWarning; "
                                "the leak test below proves nothing")

    def test_loaders_do_not_leak_file_handles(self):
        """Every loader releases its descriptor. ResourceWarning is what CPython emits for a file
        finalized without being closed, so a clean capture proves the handles are closed."""
        ev = self.tree()
        # The unreadable-document fixture is written before the snapshot, so the comparison below
        # measures what the loaders did and not what the test set up.
        _write(os.path.join(self.root, "bad.json"), "{not json")
        before = self.snapshot()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ev.load()
            Q.load_tsv(ev.manifest)
            Q.load_records(ev.records)
            Q.load_gate(ev.repo)
            Q.load_pin(ev.pin)
            Q.load_json(ev.receipt, "receipt")
            Q.load_json(ev.scores, "kld-obs")
            Q.load_results(ev.results)
            Q.load_results_observations(ev.results_obs)
            Q.load_results(None)
            Q.load_json(None, "absent")
            Q.load_records(os.path.join(self.root, "does-not-exist.json"))
            Q.load_records(os.path.join(self.root, "bad.json"))
            Q.load_json(os.path.join(self.root, "bad.json"), "bad")
        leaked = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual([], leaked)
        self.assertEqual(before, self.snapshot(), "a loader wrote into the tree")

    def test_nothing_persists_outside_the_temporary_root(self):
        """A full command-line run writes nothing: the temporary tree is byte-for-byte unchanged,
        no __pycache__ appears anywhere under it, and the module's own directory gains no file."""
        ev = self.tree()
        cwd = self.elsewhere()
        here_before = set(os.listdir(HERE))
        before = self.snapshot()

        proc = ev.run("all", cwd=cwd)
        self.assertEqual(1, proc.returncode)

        self.assertEqual(before, self.snapshot(), "a run wrote into the evidence tree")
        for rel in self.snapshot():
            with self.subTest(path=rel):
                self.assertNotIn("__pycache__", rel)
        self.assertEqual(here_before, set(os.listdir(HERE)), "a run wrote beside the module")

        shutil.rmtree(self.base, ignore_errors=True)
        self.assertFalse(os.path.exists(self.base))


class TestS8ResultsRowIntegrity(QualCase):
    """Scenario 8: integrity of one submitted variant's bench/results.csv rows.

    Every PASS here is on synthetic evidence and says nothing about release. The check under test
    grades whether the submitted rows are internally consistent and bound to the admitted digests;
    it is not a qualification, and the reason text must say so.
    """

    # -- RC-1 valid matched evidence, primary plus independent controls ---------

    def test_valid_matched_rows_pass_and_say_they_are_not_a_qualification(self):
        ev = self.tree()
        verdict, reason = ev.grade_results()
        self.assertEqual("PASS", verdict, reason)
        self.assertIn("NOT a release qualification", reason)
        self.assertIn("2 rows", reason)

    def test_independent_controls_pass_on_their_own_evidence(self):
        """UD and INT4 are graded independently, each against its own admitted digests. A control
        passing proves nothing about the primary, and the primary's pass proves nothing about them."""
        for variant in (ISTA, UD, INT4):
            ev = self.tree(pair=variant)
            verdict, reason = ev.grade_results()
            with self.subTest(variant=variant):
                self.assertEqual("PASS", verdict, reason)
                self.assertIn(variant, reason)
                self.assertIn("NOT a release qualification", reason)

    # -- RC-2 header and row shape ---------------------------------------------

    def test_header_must_be_the_exact_ten_columns_in_order(self):
        ev = self.tree()
        self.assertEqual(RESULTS_HEADER, ",".join(Q.RESULTS_COLS),
                         "the module's column list drifted from the repository header")
        good = ev.default_results()
        for bad_header, label in (
            (",".join(reversed(Q.RESULTS_COLS)), "reordered"),
            (RESULTS_HEADER + ",extra", "extra column"),
            (RESULTS_HEADER.replace("power_w", "power"), "renamed column"),
        ):
            with self.subTest(header=label):
                _write(ev.results, bad_header + "\n"
                                 + "".join(",".join(_csv_field(r[c]) for c in Q.RESULTS_COLS) + "\n"
                                           for r in good))
                rows, errs = Q.load_results(ev.results)
                self.assertIsNone(rows)
                self.assertTrue(any("header" in e for e in errs), errs)

    def test_short_and_long_data_rows_are_refused_with_their_line_numbers(self):
        ev = self.tree()
        header = RESULTS_HEADER
        long_row = ",".join([_csv_field("x")] * 11)
        short_row = ",".join([_csv_field("x")] * 9)
        _write(ev.results, header + "\n" + long_row + "\n" + short_row + "\n")
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("line 2" in e and "11" in e for e in errs), errs)
        self.assertTrue(any("line 3" in e and "9" in e for e in errs), errs)

    def test_empty_and_missing_input_are_refused(self):
        ev = self.tree()
        _write(ev.results, "")
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("zero lines" in e for e in errs), errs)

        _write(ev.results, RESULTS_HEADER + "\n")
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("zero data rows" in e for e in errs), errs)

        rows, errs = Q.load_results(os.path.join(self.root, "absent results.csv"))
        self.assertIsNone(rows)
        self.assertTrue(any("missing" in e for e in errs), errs)

        rows, errs = Q.load_results(None)
        self.assertIsNone(rows)
        self.assertTrue(any("not given" in e for e in errs), errs)

    def test_quoted_commas_are_valid_and_malformed_escapes_are_refused(self):
        ev = self.tree()
        good = ev.default_results()
        obs = ev.default_results_obs()

        # A comma inside notes, quoted the way csv writes it, is one field and must pass.
        quoted = dict(good[0], notes='synthetic fixture, with a comma; run_id=syn-pp-fresh')
        ev.write_results([quoted] + good[1:])
        ev.write_results_obs(obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("PASS", verdict, reason)

        # A doubled quote inside a quoted field is the csv escape and must also parse as one field.
        escaped = dict(good[0], notes='synthetic "quoted" note; run_id=syn-pp-fresh')
        ev.write_results([escaped] + good[1:])
        ev.write_results_obs(obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("PASS", verdict, reason)

        # Raw bytes, not the writer: a quote that does not open its field is malformed quoting and
        # must be refused for that reason, with its line number.
        _write(ev.results, RESULTS_HEADER + "\n"
                       + '2026-12-25,0000000,%s,pp8192,512.0,,,8192,120.5,note "run_id=syn-pp-fresh\n'
                       % ev.etoken)
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("line 2" in e and "malformed quoting" in e for e in errs), errs)

    # -- RC-3 pairing, roles, digests, credit ----------------------------------

    def test_unpaired_duplicate_and_mismatched_run_ids_cannot_pass(self):
        ev = self.tree()
        obs = ev.default_results_obs()

        # CSV row whose run_id has no observation.
        ev.write_results([ev.results_row("pp8192", "syn-pp-fresh", "512.0", "8192"),
                          ev.results_row("decode", "orphan-row", "100.0", "1128")])
        ev.write_results_obs(obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("unpaired CSV run_id orphan-row", reason)

        # Observation whose run_id has no CSV row.
        ev.write_results(ev.default_results())
        ev.write_results_obs(obs + [ev.results_observation("orphan-obs", "decode",
                                                           prompt_tokens=128, accepted_tokens=1000,
                                                           elapsed_incl_all_costs_s=10.0,
                                                           bare_tokens_per_s=40.0)])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("orphan-obs unpaired", reason)

        # The same run_id on two rows.
        dup = ev.default_results()
        dup[1] = ev.results_row("decode", "syn-pp-fresh", "100.0", "1128")
        ev.write_results(dup)
        ev.write_results_obs(obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("duplicate run_id", reason)

    def test_wrong_role_digest_model_or_metric_cannot_pass(self):
        ev = self.tree()
        obs = ev.default_results_obs()

        cases = {
            "target digest": (ev.default_results(),
                              [dict(obs[0], target_model_sha256=_synthetic_digest("wrong target")), obs[1]]),
            "draft digest": (ev.default_results(),
                             [obs[0], dict(obs[1], draft_model_sha256=_synthetic_digest("wrong draft"))]),
            "model column": ([dict(ev.default_results()[0], model="some-other-model.gguf")]
                             + ev.default_results()[1:], obs),
            "metric mismatch": (ev.default_results(),
                                [dict(obs[0], metric="decode"), obs[1]]),
            "mmproj model": ([dict(ev.default_results()[0],
                                   model="mmproj-Muse-Glimmer-1.5-30B-BF16")]
                             + ev.default_results()[1:], obs),
        }
        for label, (rows, obs_rows) in cases.items():
            with self.subTest(fault=label):
                ev.write_results(rows)
                ev.write_results_obs(obs_rows)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)

    def test_cross_variant_credit_is_refused(self):
        """Rows measured on UD must not pass when the submitted pair is the primary. That is the
        silent cross-variant credit the gate exists to stop.

        The control lives in its own root. tree() always shares self.root, so a second tree built
        through it would overwrite the primary's pin, manifest and results, and the check would then
        fail on a missing pin row instead of on the cross-variant binding it is meant to prove."""
        control_root = os.path.join(self.base, "control tree")
        os.makedirs(control_root, exist_ok=True)
        control = Evidence(control_root, pair=UD)
        primary = self.tree()
        primary.write_results(control.default_results())
        primary.write_results_obs(control.default_results_obs())
        verdict, reason = primary.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("!= admitted target", reason)

    def test_unpinned_drafter_blocks_before_any_row_is_graded(self):
        with mock.patch.dict(Q.EXPECTED, PENDING_EXPECTED_PATCH):
            ev = self.tree(draft=PENDING_DRAFT)
            verdict, reason = ev.grade_results()
            self.assertEqual("BLOCKED", verdict)
            self.assertIn("PENDING-PIN", reason)

    def test_target_and_drafter_roles_cannot_be_swapped(self):
        ev = self.tree()
        rows, r_err = Q.load_results(ev.results)
        obs, o_err = Q.load_results_observations(ev.results_obs)
        pins = ev.load()["pins"]
        verdict, reason = Q.check_results_single(rows, obs, DRAFT, ISTA, pins, r_err, o_err)
        self.assertEqual("FAIL", verdict)
        self.assertIn("not a target role", reason)

    # -- RC-4 numeric integrity -------------------------------------------------

    def test_zero_nonfinite_and_negative_measurements_are_refused(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()

        faults = {
            "zero elapsed": ([dict(base_rows[0], value="0.0")],
                             [dict(base_obs[0], elapsed_s=0.0), base_obs[1]]),
            "negative power in csv": ([dict(base_rows[0], power_w="-5.0")] + base_rows[1:], base_obs),
            "zero power in observation": (base_rows, [dict(base_obs[0], power_w=0.0), base_obs[1]]),
            "nonfinite elapsed": (base_rows, [dict(base_obs[0], elapsed_s=float("inf")), base_obs[1]]),
            "nonpositive value": ([dict(base_rows[0], value="-1.0")] + base_rows[1:], base_obs),
        }
        for label, (rows, obs_rows) in faults.items():
            with self.subTest(fault=label):
                ev.write_results(rows)
                ev.write_results_obs(obs_rows)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)

    def test_booleans_as_numbers_and_strings_as_booleans_are_refused(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()

        # True is an int in Python; a boolean elapsed or token count must not be read as 1.
        for label, obs_rows in (
            ("boolean elapsed_s", [dict(base_obs[0], elapsed_s=True), base_obs[1]]),
            ("boolean prompt_tokens", [dict(base_obs[0], prompt_tokens=True), base_obs[1]]),
            ("string warmup_excluded", [dict(base_obs[0], warmup_excluded="true"), base_obs[1]]),
            ("string prefix_hits_merged", [dict(base_obs[0], prefix_hits_merged="false"), base_obs[1]]),
        ):
            with self.subTest(fault=label):
                ev.write_results(base_rows)
                ev.write_results_obs(obs_rows)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)

    def test_implausible_rate_and_undersized_context_are_refused(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()

        # 9999 tok/s claimed against 8192 tokens over 16.0 s, which measures 512.0.
        ev.write_results([dict(base_rows[0], value="9999.0")] + base_rows[1:])
        ev.write_results_obs(base_obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("rate contradictory", reason)

        # ctx smaller than the prompt it claims to have run.
        ev.write_results([dict(base_rows[0], ctx="64")] + base_rows[1:])
        ev.write_results_obs(base_obs)
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("context guard", reason)

    # -- RC-5 fresh versus prefix lanes ----------------------------------------

    def test_fresh_pp8192_requires_exactly_8192_prompt_tokens(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        for label, shorter in (("shorter prompt", 4096), ("one token short", 8191)):
            with self.subTest(fault=label):
                ev.write_results(base_rows)
                ev.write_results_obs([dict(base_obs[0], prompt_tokens=shorter), base_obs[1]])
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict)
                self.assertIn("!= 8192", reason)

    def test_warmup_and_prefix_reuse_must_be_excluded_for_fresh_credit(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        for label, over in (("warmup not excluded", {"warmup_excluded": False}),
                            ("prefix reuse not excluded", {"prefix_reuse_excluded": False}),
                            # prefix_reuse_excluded is cleared here so this case isolates the
                            # fresh-credit rule instead of also tripping contradictory-flags.
                            ("prefix hits merged", {"prefix_hits_merged": True,
                                                    "prefix_reuse_excluded": False})):
            with self.subTest(fault=label):
                ev.write_results(base_rows)
                ev.write_results_obs([dict(base_obs[0], **over), base_obs[1]])
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "granted fresh credit with %s" % label)

    def test_prefix_lane_is_separately_labelled_and_never_fresh_credit(self):
        ev = self.tree()
        base_obs = ev.default_results_obs()

        # The prefix row's value stays consistent with prompt_tokens/elapsed so this test fails on
        # the lane rule under test and not on an unrelated rate contradiction. A prefix row must also
        # drop prefix_reuse_excluded: claiming reuse is excluded while hits were merged is exactly
        # the contradictory pair the check refuses.
        prefix_row = ev.results_row("pp8192-prefix", "syn-pp-prefix", "512.0", "8192")
        prefix_obs = ev.results_observation("syn-pp-prefix", "pp8192-prefix", prompt_tokens=8192,
                                            elapsed_s=16.0, prefix_hits_merged=True,
                                            prefix_reuse_excluded=False)

        # A prefix row on its own, with no fresh row, must not stand in for fresh coverage.
        ev.write_results([prefix_row])
        ev.write_results_obs([prefix_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("fresh coverage explicitly missing", reason)

        # Labelled separately alongside fresh evidence, the same row is graded on its own lane.
        ev.write_results(ev.default_results() + [prefix_row])
        ev.write_results_obs(base_obs + [prefix_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("PASS", verdict, reason)
        self.assertIn("prefix lane", reason)

        # A prefix row that claims reuse it did not measure is refused on its own lane.
        ev.write_results(ev.default_results() + [prefix_row])
        ev.write_results_obs(base_obs + [dict(prefix_obs, prefix_hits_merged=False)])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("lacks evidence of actual reuse", reason)

    def test_synthetic_flag_is_refused(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        ev.write_results(base_rows)
        ev.write_results_obs([dict(base_obs[0], synthetic=True), base_obs[1]])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("synthetic=true", reason)

    # -- RC-6 decode bare versus confirmed speculative -------------------------

    def test_decode_separates_bare_from_speculative_and_refuses_an_assumed_multiplier(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()

        # The accepted rate is measured over elapsed including all costs; bare stays separate.
        ev.write_results(base_rows)
        ev.write_results_obs(base_obs)
        self.assertEqual("PASS", ev.grade_results()[0])

        # Dropping bare collapses the two into one number and must be refused.
        stripped = dict(base_obs[1])
        stripped.pop("bare_tokens_per_s")
        ev.write_results(base_rows)
        ev.write_results_obs([base_obs[0], stripped])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("bare_tokens_per_s", reason)

        # An assumed multiplier is a vacuous pass, never a measurement.
        ev.write_results(base_rows)
        ev.write_results_obs([base_obs[0], dict(base_obs[1], assumed_multiplier=2.5)])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("assumed_multiplier", reason)

    # -- RC-7 aggregate stays fail-closed --------------------------------------

    def test_unsupported_metric_is_refused(self):
        ev = self.tree()
        base_obs = ev.default_results_obs()
        ev.write_results([ev.results_row("itok", "syn-itok", "5000.0", "8192")] + ev.default_results()[1:])
        ev.write_results_obs([ev.results_observation("syn-itok", "itok", prompt_tokens=8192,
                                                     elapsed_s=2.0)] + base_obs[1:])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("unsupported metric", reason)

    def test_check_all_cannot_pass_on_missing_results_inputs(self):
        """The aggregate must stay nonzero even when every supplied input is valid, because the
        results input was not given and the unimplemented checks remain BLOCKED."""
        ev = self.tree()
        proc = ev.run("all", cwd=self.elsewhere())
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("FAIL results.csv", proc.stdout)
        self.assertNotIn("PASS all", proc.stdout)

    def test_check_all_grades_results_when_the_inputs_are_given(self):
        ev = self.tree()
        proc = ev.run("all", cwd=self.elsewhere(), results=ev.results, results_obs=ev.results_obs)
        self.assertIn("PASS results.csv", proc.stdout)
        self.assertEqual(1, proc.returncode,
                         "aggregate must stay nonzero while unimplemented checks remain BLOCKED")

    # -- C1 the trusted pin is required, and identity is three-way -------------

    def test_trusted_pin_is_required_and_each_error_is_named(self):
        """load_pin returns None for a missing, unreadable, malformed or duplicate pin file. Grading
        rows against EXPECTED alone would then pass on evidence nobody pinned, so each of those must
        FAIL and name the loader's own reason instead of grading."""
        ev = self.tree()
        malformed = os.path.join(self.root, "malformed-pin.tsv")
        _write(malformed, _tsv(ISTA, ISTA_FILE, "not-a-number", ISTA_SHA))
        duplicate = os.path.join(self.root, "duplicate-pin.tsv")
        _write(duplicate, _tsv(ISTA, ISTA_FILE, ISTA_BYTES, ISTA_SHA)
                       + _tsv(ISTA, ISTA_FILE, ISTA_BYTES, ISTA_SHA)
                       + _tsv(DRAFT, DRAFT_FILE, DRAFT_BYTES, DRAFT_SHA))
        cases = (("missing file", os.path.join(self.root, "absent-pin.tsv")),
                 ("malformed row", malformed),
                 ("duplicate variant", duplicate))
        for label, path in cases:
            with self.subTest(pin=label):
                rows, r_err = Q.load_results(ev.results)
                obs, o_err = Q.load_results_observations(ev.results_obs)
                pins, p_err = Q.load_pin(path)
                self.assertIsNone(pins, "load_pin accepted a %s pin" % label)
                verdict, reason = Q.check_results_single(rows, obs, ISTA, DRAFT, pins,
                                                         r_err, o_err, p_err)
                self.assertEqual("FAIL", verdict, "graded rows without a usable trusted pin")
                self.assertIn("trusted pin did not load", reason)
        self.assertEqual("PASS", ev.grade_results()[0], "the admitted pin must still grade")

    def test_pin_must_agree_on_file_and_bytes_not_only_digest(self):
        """A pin that still carries the right digest but disagrees on name or byte count is a
        disagreement. Comparing the digest alone would wave all three of these through."""
        ev = self.tree()
        cases = (("bytes", ISTA_BYTES + 1),
                 ("file", "some-other-Muse-Glimmer-1.5-30B.gguf"),
                 ("sha", _synthetic_digest("different but valid digest")))
        for field, value in cases:
            with self.subTest(field=field):
                ev.write_pin_tampered(ISTA, field, value)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted a pin disagreeing on %s" % field)
                self.assertIn("admitted identity != trusted pin", reason)

    def test_standalone_and_aggregate_both_propagate_a_pin_failure(self):
        ev = self.tree()
        ev.write_pin_tampered(ISTA, "bytes", ISTA_BYTES + 1)
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("admitted identity != trusted pin", reason)

        proc = ev.run("results.csv", cwd=self.elsewhere(),
                      results=ev.results, results_obs=ev.results_obs)
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("FAIL results.csv", proc.stdout)
        self.assertIn("admitted identity != trusted pin", proc.stdout)

        whole = ev.run("all", cwd=self.elsewhere(),
                       results=ev.results, results_obs=ev.results_obs)
        self.assertEqual(1, whole.returncode)
        self.assertIn("FAIL results.csv", whole.stdout)

    # -- C2 the model column is the filename stem ------------------------------

    def test_model_column_convention_is_the_filename_stem(self):
        """Known-answer: the stem literals are written independently of Q.results_token, so an edit
        to that helper fails here rather than being absorbed by a fixture that calls it."""
        for filename, token in ((ISTA_FILE, ISTA_TOKEN), (UD_FILE, UD_TOKEN),
                                (INT4_FILE, INT4_TOKEN), (DRAFT_FILE, DRAFT_TOKEN)):
            with self.subTest(file=filename):
                self.assertEqual(token, Q.results_token(filename))
        self.assertEqual(ISTA_TOKEN, self.tree().etoken)

    def test_wrong_extension_publisher_projector_or_variant_is_refused(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        faults = {
            "extension kept": ISTA_FILE,
            "publisher prefix": "dflash-" + ISTA_TOKEN,
            "projector stem": "mmproj-Muse-Glimmer-1.5-30B-BF16",
            "other variant": UD_TOKEN,
            "bare variant token": ISTA,
        }
        for label, model in faults.items():
            with self.subTest(fault=label):
                ev.write_results([dict(base_rows[0], model=model)] + base_rows[1:])
                ev.write_results_obs(base_obs)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted model %r as %s" % (model, label))

    # -- C3 one standalone run_id citation -------------------------------------

    def test_run_id_citation_must_be_one_standalone_token(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        run = "syn-pp-fresh"
        faults = {
            "embedded key": "notrun_id=%s" % run,
            "two identical cites": "note; run_id=%s; run_id=%s" % (run, run),
            "conflicting cites": "note; run_id=%s; run_id=syn-dec" % run,
            "no cite": "note with no citation at all",
            "blank cite": "note; run_id=;",
        }
        for label, notes in faults.items():
            with self.subTest(citation=label):
                ev.write_results([dict(base_rows[0], notes=notes)] + base_rows[1:])
                ev.write_results_obs(base_obs)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted notes %r" % notes)

    def test_valid_semicolon_notes_and_quoted_commas_still_pair(self):
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        notes_list = ("synthetic fixture; run_id=syn-pp-fresh",
                      "synthetic, fixture with a comma; run_id=syn-pp-fresh",
                      'synthetic "quoted" note; run_id=syn-pp-fresh')
        for notes in notes_list:
            with self.subTest(notes=notes):
                ev.write_results([dict(base_rows[0], notes=notes)] + base_rows[1:])
                ev.write_results_obs(base_obs)
                self.assertEqual("PASS", ev.grade_results()[0])

    # -- C4 malformed quoting in the final field -------------------------------

    def test_junk_after_a_closing_quote_is_refused_with_ten_fields(self):
        """csv.reader is permissive here: the row below still carries ten fields, so a column-count
        check alone waves it through. The defect is in the raw quoting, so the loader checks it."""
        ev = self.tree()
        row = [SYN_DATE, SYN_COMMIT, ev.etoken, "pp8192", "512.0", "", "", "8192",
               str(SYN_POWER), '"run_id=syn-pp-fresh"junk']
        _write(ev.results, RESULTS_HEADER + "\n" + ",".join(row) + "\n")
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("malformed quoting" in e and "junk after closing quote" in e
                            for e in errs), errs)

        # An unterminated quote in the same final field is refused for its own reason.
        unterminated = list(row)
        unterminated[-1] = '"run_id=syn-pp-fresh'
        _write(ev.results, RESULTS_HEADER + "\n" + ",".join(unterminated) + "\n")
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("unterminated quoted field" in e for e in errs), errs)

    # -- C5 fresh and prefix state must be consistent --------------------------

    def test_contradictory_prefix_flags_are_refused(self):
        """prefix_reuse_excluded=true together with prefix_hits_merged=true cannot both describe one
        run. Accepting either flag alone would let a row claim both states at once."""
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        ev.write_results(base_rows)
        ev.write_results_obs([dict(base_obs[0], prefix_hits_merged=True), base_obs[1]])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("contradictory flags", reason)

    def test_pp8192_family_cannot_escape_the_8192_guard_by_its_label(self):
        ev = self.tree()
        base_obs = ev.default_results_obs()
        prefix_row = ev.results_row("pp8192-prefix", "syn-pp-prefix", "512.0", "8192")
        prefix_obs = ev.results_observation("syn-pp-prefix", "pp8192-prefix", prompt_tokens=4096,
                                            elapsed_s=8.0, prefix_hits_merged=True,
                                            prefix_reuse_excluded=False)
        ev.write_results(ev.default_results() + [prefix_row])
        ev.write_results_obs(base_obs + [prefix_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("!= 8192", reason)

    def test_nonstring_observation_metric_fails_without_a_traceback(self):
        """Calling .strip() on a list or a number raises AttributeError, which would turn a graded
        refusal into a crash. Each of these must fail on its own terms."""
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        for label, metric in (("list", ["pp8192"]), ("number", 8192), ("dict", {"m": "pp8192"})):
            with self.subTest(fault=label):
                ev.write_results(base_rows)
                ev.write_results_obs([dict(base_obs[0], metric=metric), base_obs[1]])
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict)
                self.assertIn("is not a string", reason)

    def test_prefix_lane_context_is_checked_too(self):
        ev = self.tree()
        base_obs = ev.default_results_obs()
        prefix_row = ev.results_row("pp8192-prefix", "syn-pp-prefix", "512.0", "64")
        prefix_obs = ev.results_observation("syn-pp-prefix", "pp8192-prefix", prompt_tokens=8192,
                                            elapsed_s=16.0, prefix_hits_merged=True,
                                            prefix_reuse_excluded=False)
        ev.write_results(ev.default_results() + [prefix_row])
        ev.write_results_obs(base_obs + [prefix_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("context guard", reason)

    # -- r3 regressions: the three holes review 2 measured ----------------------

    def test_generic_prefix_lane_is_covered_by_the_context_guard(self):
        """The context guard is derived from the supported lanes, so the generic 'prefix' metric is
        covered too. A lone prefix row cannot demonstrate this, because the fresh-coverage rule fires
        first and masks the guard, so a valid fresh row is kept alongside throughout."""
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()

        # A positive generic prefix at a shorter prompt with matched ctx stays distinct from fresh.
        pos_row = ev.results_row("prefix", "syn-prefix", "256.0", "4096")
        pos_obs = ev.results_observation("syn-prefix", "prefix", prompt_tokens=4096, elapsed_s=16.0,
                                         prefix_hits_merged=True, prefix_reuse_excluded=False)
        ev.write_results(base_rows + [pos_row])
        ev.write_results_obs(base_obs + [pos_obs])
        self.assertEqual("PASS", ev.grade_results()[0])

        # The same lane with ctx far below its own prompt length must fail the context guard.
        bad_row = ev.results_row("prefix", "syn-prefix", "512.0", "64")
        bad_obs = ev.results_observation("syn-prefix", "prefix", prompt_tokens=8192, elapsed_s=16.0,
                                         prefix_hits_merged=True, prefix_reuse_excluded=False)
        ev.write_results(base_rows + [bad_row])
        ev.write_results_obs(base_obs + [bad_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict,
                         "accepted ctx 64 against an 8192 prompt on the generic prefix lane")
        self.assertIn("context guard", reason)

        # pp8192-prefix still requires exactly 8192, so the family guard is unchanged.
        fam_row = ev.results_row("pp8192-prefix", "syn-pp-prefix", "512.0", "4096")
        fam_obs = ev.results_observation("syn-pp-prefix", "pp8192-prefix", prompt_tokens=4096,
                                         elapsed_s=8.0, prefix_hits_merged=True,
                                         prefix_reuse_excluded=False)
        ev.write_results(base_rows + [fam_row])
        ev.write_results_obs(base_obs + [fam_obs])
        verdict, reason = ev.grade_results()
        self.assertEqual("FAIL", verdict)
        self.assertIn("!= 8192", reason)

    def test_ambiguous_blank_and_valid_run_id_citations_are_rejected(self):
        """A blank cite yields no capture, so counting captures alone would see exactly one and
        accept the row on the only nonempty match. Counting the keys rejects the ambiguity."""
        ev = self.tree()
        base_rows, base_obs = ev.default_results(), ev.default_results_obs()
        for label, notes in (("blank then valid", "run_id=; run_id=syn-pp-fresh"),
                             ("valid then blank", "run_id=syn-pp-fresh; run_id=;"),
                             ("two blanks", "run_id=; run_id=;")):
            with self.subTest(citation=label):
                ev.write_results([dict(base_rows[0], notes=notes)] + base_rows[1:])
                ev.write_results_obs(base_obs)
                verdict, reason = ev.grade_results()
                self.assertEqual("FAIL", verdict, "accepted an ambiguous citation: %r" % notes)

        # A single valid semicolon cite still passes.
        ev.write_results([dict(base_rows[0], notes="synthetic; run_id=syn-pp-fresh")] + base_rows[1:])
        ev.write_results_obs(base_obs)
        self.assertEqual("PASS", ev.grade_results()[0])

    def test_malformed_header_quoting_is_rejected_separately(self):
        """The default reader can yield the exact ten columns from a header whose final field opens
        a quote that never closes, so column equality alone would accept it. Header quoting is
        checked first and reported separately from a wrong column list."""
        ev = self.tree()
        body = "".join(",".join(_csv_field(r[c]) for c in Q.RESULTS_COLS) + "\n"
                       for r in ev.default_results())

        malformed = ",".join(Q.RESULTS_COLS[:-1]) + ',"notes\n' + body
        _write(ev.results, malformed)
        rows, errs = Q.load_results(ev.results)
        self.assertIsNone(rows)
        self.assertTrue(any("header malformed quoting" in e for e in errs), errs)
        self.assertFalse(any("!= repo schema" in e for e in errs),
                         "a malformed header was reported as a wrong column list")

        # A correctly quoted header, commas and doubled quotes all stay valid.
        quoted = '"%s",%s\n' % (Q.RESULTS_COLS[0], ",".join(Q.RESULTS_COLS[1:])) + body
        _write(ev.results, quoted)
        rows, errs = Q.load_results(ev.results)
        self.assertEqual([], errs)
        self.assertEqual(2, len(rows))

    # -- RC-8 honest CLI --------------------------------------------------------

    def test_cli_help_names_the_results_inputs_and_claims_no_timing(self):
        proc = subprocess.run([sys.executable, QUALIFY_PATH, "--help"],
                              capture_output=True, text=True, cwd=self.elsewhere())
        self.assertEqual(0, proc.returncode, proc.stderr)
        # argparse wraps long help lines, so compare against whitespace-normalised output. The
        # metavar form names each flag distinctly, so --results-obs cannot satisfy --results.
        flat = " ".join(proc.stdout.split())
        self.assertIn("--results RESULTS", flat)
        self.assertIn("--results-obs RESULTS_OBS", flat)
        self.assertIn("results.csv", flat)
        lowered = flat.lower()
        for claim in ("tok/s", "tokens per second", "throughput", "faster", "performance gain"):
            self.assertNotIn(claim, lowered,
                             "CLI help claims %s; synthetic tests measure nothing about speed" % claim)


class TestQualificationEvidenceChecks(QualCase):
    """Scenario 9: the five evidence-file checks prefix, longctx, behavior, cliapi and
    rollback. Each grades one --*-obs JSON document against the admitted pins, fail-closed: missing
    or malformed evidence FAILs with the specific reason, an absent --*-obs flag BLOCKS on --check
    all, and a pair or drafter with no admitted digest BLOCKs before grading. Every PASS here is on
    synthetic evidence and is not a release qualification.
    """

    def pins(self, ev):
        return ev.load()["pins"]

    def obs_file(self, name, obj):
        path = os.path.join(self.root, name)
        _write_json(path, obj)
        return path

    # -- shared preflight: identity, synthetic, variant, blocking -----------------

    def test_missing_or_malformed_evidence_fails_never_crashes(self):
        """A check pointed at an absent or malformed file FAILs with its loader's reason; the check
        function given None FAILs as unreadable. Neither raises, and neither passes."""
        ev = self.tree()
        bad = os.path.join(self.root, "bad-obs.json")
        _write(bad, "{not json")
        absent = os.path.join(self.root, "absent-obs.json")
        for check, extra in (("prefix", "prefix_obs"), ("longctx", "longctx_obs"),
                             ("behavior", "behavior_obs"), ("cliapi", "cliapi_obs"),
                             ("rollback", "rollback_obs")):
            with self.subTest(check=check):
                for label, path in (("absent", absent), ("malformed", bad)):
                    proc = ev.run(check, cwd=self.elsewhere(), **{extra: path})
                    self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
                    self.assertIn("FAIL " + check, proc.stdout)
                    self.assertIn("unreadable" if label == "malformed" else "missing", proc.stdout)
                    self.assertNotIn("PASS " + check, proc.stdout)

    def test_absent_flag_blocks_on_check_all_and_never_silently_passes(self):
        """On --check all a check whose evidence flag was not given reports BLOCKED naming the flag
        it wanted, and the aggregate exits 1 even with every other input valid."""
        ev = self.tree()
        proc = ev.run("all", cwd=self.elsewhere(), results=ev.results, results_obs=ev.results_obs)
        self.assertEqual(1, proc.returncode, proc.stdout + proc.stderr)
        for check, flag in (("prefix", "--prefix-obs"), ("longctx", "--longctx-obs"),
                            ("behavior", "--behavior-obs"), ("cliapi", "--cliapi-obs"),
                            ("rollback", "--rollback-obs")):
            self.assertIn("BLOCKED " + check, proc.stdout)
            self.assertIn(flag + " not given", proc.stdout)
            self.assertNotIn("PASS " + check, proc.stdout)

    def test_unreadable_synthetic_wrong_variant_or_digest_is_refused_for_every_check(self):
        """The shared contract holds for all five checks: synthetic must be an explicit false,
        variant must name the admitted pair, and the pinned digests are required. A wrong-but-valid
        digest is refused exactly as decode refuses one; the historical spelling is accepted only
        when the modern key is absent, and both present must agree."""
        ev = self.tree()
        pins = self.pins(ev)
        cases = [("check_prefix_single", dict(PREFIX_OK), (ISTA, pins)),
                 ("check_longctx_single", dict(LONGCTX_OK), (ISTA, pins)),
                 ("check_behavior_single", dict(BEHAVIOR_OK), (ISTA, DRAFT, pins)),
                 ("check_cliapi_single", dict(CLIAPI_OK), (ISTA, pins)),
                 ("check_rollback_single", dict(ROLLBACK_OK), (ISTA, DRAFT, pins))]
        for fname, ok, args in cases:
            fn = getattr(Q, fname)
            with self.subTest(check=fname):
                self.assertEqual("PASS", fn(dict(ok), *args)[0])
                self.assertEqual("FAIL", fn(None, *args)[0])
                for label, over in (("synthetic=true", {"synthetic": True}),
                                    ("synthetic absent", {"synthetic": None}),
                                    ("synthetic as 0", {"synthetic": 0})):
                    doc = dict(ok)
                    if label == "synthetic absent":
                        doc.pop("synthetic")
                    else:
                        doc.update(over)
                    verdict, reason = fn(doc, *args)
                    self.assertEqual("FAIL", verdict, label)
                    self.assertIn("synthetic", reason)
                verdict, reason = fn(dict(ok, variant=UD), *args)
                self.assertEqual("FAIL", verdict)
                self.assertIn("!= admitted pair", reason)
                wrong = dict(ok, target_sha256=UD_SHA)
                verdict, reason = fn(wrong, *args)
                self.assertEqual("FAIL", verdict)
                self.assertIn("wrong-but-valid digest refused", reason)
                missing = dict(ok)
                missing.pop("target_sha256")
                self.assertEqual("FAIL", fn(missing, *args)[0])
                legacy = dict(ok)
                legacy["target_model_sha256"] = legacy.pop("target_sha256")
                self.assertEqual("PASS", fn(legacy, *args)[0],
                                 "the historical target_model_sha256 spelling must still bind")
                both = dict(legacy, target_sha256=ISTA_SHA, target_model_sha256=UD_SHA)
                verdict, reason = fn(both, *args)
                self.assertEqual("FAIL", verdict)
                self.assertIn("disagree", reason)

    def test_unpinned_pair_or_draft_blocks_before_grading(self):
        """A pair or drafter with no admitted digest is never graded: the verdict is BLOCKED naming
        PENDING-PIN, whatever the document otherwise says."""
        with mock.patch.dict(Q.EXPECTED, PENDING_EXPECTED_PATCH):
            ev = self.tree()
            pins = self.pins(ev)
            for variant in UNPINNED:
                with self.subTest(pair=variant):
                    verdict, reason = Q.check_prefix_single(dict(PREFIX_OK), variant, pins)
                    self.assertEqual("BLOCKED", verdict)
                    self.assertIn("PENDING-PIN", reason)
                    verdict2, _ = Q.check_rollback_single(dict(ROLLBACK_OK), variant, DRAFT, pins)
                    self.assertEqual("BLOCKED", verdict2)
            verdict, reason = Q.check_behavior_single(dict(BEHAVIOR_OK), ISTA, PENDING_DRAFT, pins)
            self.assertEqual("BLOCKED", verdict)
            self.assertIn(PENDING_DRAFT, reason)
            verdict2, _ = Q.check_rollback_single(dict(ROLLBACK_OK), ISTA, PENDING_DRAFT, pins)
            self.assertEqual("BLOCKED", verdict2)

    # -- prefix --------------------------------------------------------------------

    def test_prefix_valid_evidence_passes_on_function_and_command_line(self):
        ev = self.tree()
        verdict, reason = Q.check_prefix_single(dict(PREFIX_OK), ISTA, self.pins(ev))
        self.assertEqual("PASS", verdict, reason)
        self.assertIn(ISTA, reason)
        path = self.obs_file("prefix-obs.json", PREFIX_OK)
        proc = ev.run("prefix", cwd=self.elsewhere(), prefix_obs=path)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS prefix", proc.stdout)

    def test_prefix_refuses_defective_timings_and_accounting(self):
        ev = self.tree()
        pins = self.pins(ev)
        faults = {
            "missing durations": ({"fresh_prefill_s": None, "cached_prefill_s": None}, "fresh_prefill_s"),
            "zero fresh": ({"fresh_prefill_s": 0.0}, "fresh_prefill_s"),
            "negative cached": ({"cached_prefill_s": -1.0}, "cached_prefill_s"),
            "boolean duration": ({"fresh_prefill_s": True}, "fresh_prefill_s"),
            "cached not faster": ({"cached_prefill_s": 20.0}, "not a prefix hit"),
            "nonpositive prefix_tokens": ({"prefix_tokens": 0}, "prefix_tokens"),
            "boolean suffix_tokens": ({"suffix_tokens": True}, "suffix_tokens"),
            "parity missing": ({"parity_exact": None}, "parity_exact"),
            "parity as string": ({"parity_exact": "true"}, "parity_exact"),
            "no reuse accounting": ({"kv_bytes_saved": None, "reused_tokens": 1}, "no reuse accounting"),
            "negative bytes saved": ({"kv_bytes_saved": -1, "reused_tokens": 1}, "no reuse accounting"),
            "contradictory speedup": ({"speedup": 3.0}, "contradictory speedups"),
            "boolean speedup": ({"speedup": True}, "speedup invalid"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = dict(PREFIX_OK)
                doc.update(over)
                verdict, reason = Q.check_prefix_single(doc, ISTA, pins)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

        # Reuse may be accounted either way, and a within-tolerance speedup is consistent.
        alt = dict(PREFIX_OK)
        alt.pop("kv_bytes_saved")
        self.assertEqual("PASS", Q.check_prefix_single(alt, ISTA, pins)[0])
        both_zero_saved = dict(PREFIX_OK, kv_bytes_saved=0, reused_tokens=4096)
        self.assertEqual("PASS", Q.check_prefix_single(both_zero_saved, ISTA, pins)[0])
        for speed in (5.0, 5.0 * 1.004):
            self.assertEqual("PASS", Q.check_prefix_single(dict(PREFIX_OK, speedup=speed), ISTA, pins)[0],
                             "speedup %.4f is within the 0.5%% agreement band of 5.0" % speed)

    # -- longctx -------------------------------------------------------------------

    def test_longctx_valid_evidence_passes_on_function_and_command_line(self):
        ev = self.tree()
        verdict, reason = Q.check_longctx_single(dict(LONGCTX_OK), ISTA, self.pins(ev))
        self.assertEqual("PASS", verdict, reason)
        self.assertIn("131072", reason)
        path = self.obs_file("longctx-obs.json", LONGCTX_OK)
        proc = ev.run("longctx", cwd=self.elsewhere(), longctx_obs=path)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS longctx", proc.stdout)

    def test_longctx_refuses_weak_ceiling_unrun_negative_and_mode_claims(self):
        ev = self.tree()
        pins = self.pins(ev)
        faults = {
            "ceiling below milestone": ({"ctx_ceiling": 4096}, "power of two"),
            "ceiling not a power of two": ({"ctx_ceiling": 100000}, "power of two"),
            "boolean ceiling": ({"ctx_ceiling": True}, "power of two"),
            "prompt past its own ceiling": ({"prompt_tokens": 131073}, "exceeds the claimed ctx_ceiling"),
            "zero prompt tokens": ({"prompt_tokens": 0}, "prompt_tokens"),
            "over-ceiling not refused": ({"negative_over_ceiling_refused": False}, "negative_over_ceiling_refused"),
            "needle not recalled": ({"needle_recalled": False}, "needle_recalled"),
            "no kv modes": ({"kv_modes_tested": []}, "non-empty list"),
            "kv modes not a list": ({"kv_modes_tested": "f16"}, "non-empty list"),
            "unknown kv mode": ({"kv_modes_tested": ["f16", "q4_0"]}, "not an admitted KV mode"),
            "repeated kv mode": ({"kv_modes_tested": ["f16", "f16"]}, "repeats a mode"),
            "kv parity false": ({"kv_parity_match": False}, "kv_parity_match"),
            "zero prefill": ({"prefill_s": 0.0}, "prefill_s"),
            "boolean decode rate": ({"decode_tok_s": True}, "decode_tok_s"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                verdict, reason = Q.check_longctx_single(dict(LONGCTX_OK, **over), ISTA, pins)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

        # A milestone ceiling exactly 8192 with the prompt at the ceiling is the minimum pass.
        ok8192 = dict(LONGCTX_OK, ctx_ceiling=8192, prompt_tokens=8192)
        self.assertEqual("PASS", Q.check_longctx_single(ok8192, ISTA, pins)[0])

    # -- behavior --------------------------------------------------------------------

    def test_behavior_valid_evidence_passes_on_function_and_command_line(self):
        ev = self.tree()
        verdict, reason = Q.check_behavior_single(dict(BEHAVIOR_OK), ISTA, DRAFT, self.pins(ev))
        self.assertEqual("PASS", verdict, reason)
        path = self.obs_file("behavior-obs.json", BEHAVIOR_OK)
        proc = ev.run("behavior", cwd=self.elsewhere(), behavior_obs=path)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS behavior", proc.stdout)

    def test_behavior_failed_case_is_named_and_every_case_field_is_graded(self):
        ev = self.tree()
        pins = self.pins(ev)
        failed = dict(BEHAVIOR_CASE, name="json-extract", passed=False)
        doc = dict(BEHAVIOR_OK, cases=[dict(BEHAVIOR_CASE), failed])
        verdict, reason = Q.check_behavior_single(doc, ISTA, DRAFT, pins)
        self.assertEqual("FAIL", verdict)
        self.assertIn("json-extract", reason)

        faults = {
            "chat template not clean": ({"chat_template_clean": False}, "chat_template_clean"),
            "chat template string": ({"chat_template_clean": "yes"}, "chat_template_clean"),
            "no cases": ({"cases": []}, "non-empty list"),
            "cases not a list": ({"cases": "structured-list"}, "non-empty list"),
            "case not an object": ({"cases": ["structured-list"]}, "cases[0] is str"),
            "blank case name": ({"cases": [dict(BEHAVIOR_CASE, name="  ")]}, "non-blank name"),
            "zero tokens generated": ({"cases": [dict(BEHAVIOR_CASE, tokens_generated=0)]}, "tokens_generated"),
            "boolean tokens generated": ({"cases": [dict(BEHAVIOR_CASE, tokens_generated=True)]}, "tokens_generated"),
            "eos_clean absent": ({"cases": [dict(BEHAVIOR_CASE, eos_clean=None)]}, "eos_clean"),
            "eos_clean as string": ({"cases": [dict(BEHAVIOR_CASE, eos_clean="yes")]}, "eos_clean"),
            "repetition loop": ({"cases": [dict(BEHAVIOR_CASE, no_repetition_loop=False)]}, "no_repetition_loop"),
            "spec not identical": ({"cases": [dict(BEHAVIOR_CASE, spec_greedy_bit_identical=False)]}, "spec_greedy_bit_identical"),
            "spec claim absent": ({"cases": [{k: v for k, v in BEHAVIOR_CASE.items() if k != "spec_greedy_bit_identical"}]}, "spec_greedy_bit_identical"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = dict(BEHAVIOR_OK)
                doc.update(over)
                verdict, reason = Q.check_behavior_single(doc, ISTA, DRAFT, pins)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

        # eos_clean=False is a legitimate overran run, not a defect: only its absence or type is.
        overran = dict(BEHAVIOR_OK, cases=[dict(BEHAVIOR_CASE, eos_clean=False)])
        self.assertEqual("PASS", Q.check_behavior_single(overran, ISTA, DRAFT, pins)[0])
        # The draft digest binds too.
        verdict, reason = Q.check_behavior_single(dict(BEHAVIOR_OK, draft_sha256=UD_SHA), ISTA, DRAFT, pins)
        self.assertEqual("FAIL", verdict)
        self.assertIn("wrong-but-valid digest refused", reason)

    # -- cliapi ----------------------------------------------------------------------

    def test_cliapi_valid_evidence_passes_on_function_and_command_line(self):
        ev = self.tree()
        verdict, reason = Q.check_cliapi_single(dict(CLIAPI_OK), ISTA, self.pins(ev))
        self.assertEqual("PASS", verdict, reason)
        path = self.obs_file("cliapi-obs.json", CLIAPI_OK)
        proc = ev.run("cliapi", cwd=self.elsewhere(), cliapi_obs=path)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS cliapi", proc.stdout)

    def test_cliapi_refuses_failing_exit_and_every_unmet_acceptance(self):
        ev = self.tree()
        pins = self.pins(ev)
        for label, over in (("exit 1", {"g9_gen_exit": 1}),
                            ("exit absent", {"g9_gen_exit": None}),
                            ("exit as bool", {"g9_gen_exit": True}),
                            ("exit as string", {"g9_gen_exit": "0"})):
            with self.subTest(fault=label):
                doc = dict(CLIAPI_OK)
                if over["g9_gen_exit"] is None:
                    doc.pop("g9_gen_exit")
                else:
                    doc.update(over)
                verdict, reason = Q.check_cliapi_single(doc, ISTA, pins)
                self.assertEqual("FAIL", verdict)
                self.assertIn("g9_gen_exit", reason)
        for key in ("g9_server_health_ok", "chat_completions_ok", "stream_sse_ok",
                    "invalid_flag_refused", "default_route_isolated"):
            for label, value in (("false", False), ("string", "true"), ("absent", None)):
                with self.subTest(acceptance=key, fault=label):
                    doc = dict(CLIAPI_OK)
                    if value is None:
                        doc.pop(key)
                    else:
                        doc[key] = value
                    verdict, reason = Q.check_cliapi_single(doc, ISTA, pins)
                    self.assertEqual("FAIL", verdict)
                    self.assertIn(key, reason)

    # -- rollback ----------------------------------------------------------------------

    def test_rollback_valid_evidence_passes_on_function_and_command_line(self):
        ev = self.tree()
        verdict, reason = Q.check_rollback_single(dict(ROLLBACK_OK), ISTA, DRAFT, self.pins(ev))
        self.assertEqual("PASS", verdict, reason)
        self.assertIn("16", reason)
        path = self.obs_file("rollback-obs.json", ROLLBACK_OK)
        proc = ev.run("rollback", cwd=self.elsewhere(), rollback_obs=path)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        self.assertIn("PASS rollback", proc.stdout)

    def test_rollback_refuses_missing_rejection_length_or_byte_claim(self):
        ev = self.tree()
        pins = self.pins(ev)
        small = dict(ROLLBACK_OK, block_size=4, rejection_lengths_tested=[0, 1, 2])
        verdict, reason = Q.check_rollback_single(small, ISTA, DRAFT, pins)
        self.assertEqual("FAIL", verdict)
        self.assertIn("first missing: 3", reason)
        complete_small = dict(small, rejection_lengths_tested=[0, 1, 2, 3])
        self.assertEqual("PASS", Q.check_rollback_single(complete_small, ISTA, DRAFT, pins)[0])

        faults = {
            "tiny block size": ({"block_size": 3}, "block_size"),
            "boolean block size": ({"block_size": True}, "block_size"),
            "empty lengths": ({"rejection_lengths_tested": []}, "non-empty list"),
            "lengths not a list": ({"rejection_lengths_tested": "0,1,2,3"}, "non-empty list"),
            "negative length": ({"block_size": 4, "rejection_lengths_tested": [-1, 0, 1, 2, 3]}, "nonnegative"),
            "boolean length entry": ({"block_size": 4, "rejection_lengths_tested": [0, 1, 2, True]}, "nonnegative"),
            "duplicate length": ({"block_size": 4, "rejection_lengths_tested": [0, 1, 2, 2]}, "repeats a length"),
            "kv bytes not exact": ({"target_kv_byte_exact": False}, "target_kv_byte_exact"),
            "rings not exact": ({"drafter_ring_byte_exact": "yes"}, "drafter_ring_byte_exact"),
            "post-rollback ids differ": ({"post_rollback_ids_identical": None}, "post_rollback_ids_identical"),
            "reject-rate cases failed": ({"reject_rate_cases_passed": 0}, "reject_rate_cases_passed"),
        }
        for label, (over, needle) in faults.items():
            with self.subTest(fault=label):
                doc = dict(ROLLBACK_OK)
                doc.update(over)
                verdict, reason = Q.check_rollback_single(doc, ISTA, DRAFT, pins)
                self.assertEqual("FAIL", verdict, "accepted a %s fault" % label)
                self.assertIn(needle, reason)

    # -- the ten-check aggregate -------------------------------------------------------

    def test_check_all_with_every_evidence_passes_all_ten_checks(self):
        """The full-admission shape of --check all: with every evidence file present and valid, all
        ten checks PASS and the exit status is 0. Every input is synthetic, so this proves the
        plumbing, not any release."""
        ev = self.tree()
        decode = dict(DECODE_OK, variant=ISTA, synthetic=False, target_model_sha256=ISTA_SHA,
                      draft_model_sha256=DRAFT_SHA)
        pp = dict(PP_OK, variant=ISTA, target_model_sha256=ISTA_SHA)
        proc = ev.run("all", cwd=self.elsewhere(),
                      decode_obs=self.obs_file("decode-obs.json", decode),
                      pp_obs=self.obs_file("pp-obs.json", pp),
                      results=ev.results, results_obs=ev.results_obs,
                      prefix_obs=self.obs_file("prefix-obs.json", PREFIX_OK),
                      longctx_obs=self.obs_file("longctx-obs.json", LONGCTX_OK),
                      behavior_obs=self.obs_file("behavior-obs.json", BEHAVIOR_OK),
                      cliapi_obs=self.obs_file("cliapi-obs.json", CLIAPI_OK),
                      rollback_obs=self.obs_file("rollback-obs.json", ROLLBACK_OK))
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)
        lines = self.verdicts(proc.stdout)
        self.assertEqual([], [l for l in lines if not l.startswith("PASS ")])
        for check in ("identity", "kld", "decode", "pp8192", "results.csv",
                      "prefix", "longctx", "behavior", "cliapi", "rollback"):
            self.assertIn("PASS " + check, proc.stdout)

    def test_check_all_stays_blocked_or_fail_when_any_new_evidence_is_missing_or_defective(self):
        """One missing evidence file leaves exactly that check BLOCKED; one defective file FAILs it.
        Either way the aggregate exits 1."""
        ev = self.tree()
        good = {"prefix": PREFIX_OK, "longctx": LONGCTX_OK, "behavior": BEHAVIOR_OK,
                "cliapi": CLIAPI_OK, "rollback": ROLLBACK_OK}
        all_args = {"results": ev.results, "results_obs": ev.results_obs}
        for check, obj in good.items():
            args = dict(all_args)
            args[check + "_obs"] = self.obs_file(check + "-obs.json", obj)
            with self.subTest(missing=check):
                rest = {k: v for k, v in args.items() if k != check + "_obs"}
                proc = ev.run("all", cwd=self.elsewhere(), **rest)
                self.assertEqual(1, proc.returncode)
                self.assertIn("BLOCKED " + check, proc.stdout)
                self.assertNotIn("PASS " + check, proc.stdout)
            with self.subTest(defective=check):
                args2 = dict(args)
                args2[check + "_obs"] = self.obs_file(check + "-bad.json", "not-an-object")
                proc = ev.run("all", cwd=self.elsewhere(), **args2)
                self.assertEqual(1, proc.returncode)
                self.assertTrue(any(l.startswith("FAIL " + check) for l in self.verdicts(proc.stdout)),
                                proc.stdout)
                self.assertNotIn("PASS " + check, proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)