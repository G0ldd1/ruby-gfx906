#!/usr/bin/env python3
"""M176-R06 BL-127 portable qualification regression source.

Self-contained. Standard library only, and every input is generated privately under a temporary
directory by this file. It reads no fixture from a repository tree, no preserved evidence set, no
frozen script copy and no agent scratch path, so it runs from a clean checkout at any working
directory and leaves nothing behind.

    python -m unittest -v bl127_qualify_test

The module under test is tests/bl127_qualify.py, loaded by path from this file's own directory.
Bytecode writing is suppressed around that load so no __pycache__ lands beside the module.

Expectations are known-answer: the admitted model pins, binding rows and rate bands are written out
here as literals and asserted against the module tables, so an accidental edit to EXPECTED, ROW_FOR
or TARGETS fails here instead of being absorbed by a fixture derived from the same table.

Every PASS below is on SYNTHETIC evidence carrying a synthetic bound and mean. None of it is
release evidence. "No synthetic release claim" is enforced two ways: the KLD PASS reason must quote
the synthetic bound and mean, and --check all must stay nonzero on the same complete tree.

Scenario map (M176-R06 assignment 1-7):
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
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
QUALIFY_PATH = os.path.join(HERE, "bl127_qualify.py")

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

# Synthetic evidence constants. The bound and mean are test values, not blessed release numbers.
SYN_BOUND = "0.002000"
SYN_MEAN = 0.001234
SYN_BASE_BYTES = 412194292

# Rate observations valid for the admitted primary in every respect except the fault under test:
# 1000 tokens over 10.0 s is 100.0 tok/s, above the 72 minimum of the 72-90 decode band, and 8192
# over 16.0 s is 512.0 tok/s inside the 400-600 pp8192 band.
DECODE_OK = {"accepted_tokens": 1000, "elapsed_incl_all_costs_s": 10.0, "acceptance_pct": 80.0,
             "greedy_agreement_pct": 100.0, "bare_tokens_per_s": 40.0}
PP_OK = {"prompt_tokens": 8192, "warmup_excluded": True, "prefix_reuse_excluded": True,
         "elapsed_s": 16.0, "tokens_per_s": 512.0}

Q = None


def setUpModule():
    global Q
    spec = importlib.util.spec_from_file_location("bl127_qualify_under_test", QUALIFY_PATH)
    Q = importlib.util.module_from_spec(spec)
    saved = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(Q)
    finally:
        sys.dont_write_bytecode = saved


def _synthetic_digest(label):
    """A deterministic 64-hex digest for a synthetic fixture. Not a real model or base digest."""
    return hashlib.sha256(("m176-r06 synthetic fixture, not a real digest: " + label).encode()).hexdigest()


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

        self.write_manifest()
        self.write_pin()
        self.write_gate()
        self.write_records()
        self.write_receipt()
        self.write_scores()

    # -- writers ---------------------------------------------------------------

    def write_manifest(self):
        _write(self.manifest, "# synthetic manifest generated by bl127_qualify_test\n"
                             + _tsv(self.pair, self.efile, self.ebytes, self.esha)
                             + _tsv(self.draft, self.dfile, self.dbytes, self.dsha))

    def write_pin(self):
        _write(self.pin, "# synthetic trusted pin generated by bl127_qualify_test\n"
                         + _tsv(self.pair, self.efile, self.ebytes, self.esha)
                         + _tsv(self.draft, self.dfile, self.dbytes, self.dsha)
                         + _tsv(self.pair + "-base", self.base_file, SYN_BASE_BYTES, self.base_sha))

    def write_gate(self, bound=SYN_BOUND, row=None):
        _write(self.gate, "# synthetic gate generated by bl127_qualify_test\n"
                          + "%s\t-\t%s\t%s\n" % (row or self.row, self.base_file, bound))

    def write_records(self, rows=None):
        _write_json(self.records, {"format": "synthetic-m176-r06",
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
        self.base = tempfile.mkdtemp(prefix="m176-r06-")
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

    def test_admitted_pins_rows_and_bands_are_untouched(self):
        """Known-answer control on the admitted tables: UD, INT4, the primary and the drafter keep
        their pins, byte counts, files and binding rows, and the rate bands are unchanged."""
        expected = {
            ISTA: (ISTA_FILE, ISTA_BYTES, ISTA_SHA, CANON_ROW),
            UD: (UD_FILE, UD_BYTES, UD_SHA, UD_ROW),
            INT4: (INT4_FILE, INT4_BYTES, INT4_SHA, INT4_ROW),
            DRAFT: (DRAFT_FILE, DRAFT_BYTES, DRAFT_SHA, None),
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
        for variant in UNPINNED:
            with self.subTest(unpinned=variant):
                self.assertIsNone(Q.EXPECTED[variant][2])
        self.assertIsNone(Q.EXPECTED[PENDING_DRAFT][2])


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
        """Each follow-up ISTA variant carries no admitted digest. With a NONEMPTY record whose
        model_sha256 is a well-formed digest, the check BLOCKS before the identity comparison; the
        defect it replaces was TypeError: 'NoneType' object is not subscriptable."""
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
                self.assertIn("PENDING-BL50", reason)
                self.assertIn(variant, reason)
                self.assertNotIn("PASS", reason)

    def test_pending_drafter_never_passes(self):
        """The pending drafter is admitted in name only: as --draft it BLOCKS identity, and as
        --pair it has no gate row, so it FAILs. Neither can PASS."""
        ev = self.tree()
        inp = ev.load()

        verdict, reason = Q.check_identity_single(inp["rows"], ISTA, PENDING_DRAFT, inp["pins"])
        self.assertEqual("BLOCKED", verdict)
        self.assertIn("PENDING-BL50", reason)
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
        """--check all prints PASS for identity and kld, then FAIL for the two observations that
        were not given and BLOCKED for every unimplemented aggregate check, and exits 1. The first
        subcheck PASS is not the process verdict."""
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


if __name__ == "__main__":
    unittest.main(verbosity=2)