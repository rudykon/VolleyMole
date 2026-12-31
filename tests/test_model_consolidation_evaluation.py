import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluate_model_consolidation.py"
SPEC = importlib.util.spec_from_file_location("consolidation_evaluator", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class ConsolidationGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sha = "a" * 64
        self.ref = {"role": "rally-state", "samples": 21, "split": "state/fresh_uniform.pt",
                    "source": audit.STATE, "metrics": {"accuracy": ["accuracy"], "macro_f1": ["macro_f1"]},
                    "baseline": {"accuracy": .8, "macro_f1": .75}}
        self.slots = {"rally_sequence": {"sha256": self.sha}}

    def measure(self, scores, *, count=21, contaminated=False, slot_sha=None):
        raw = {"checkpoint_sha256": self.sha, "test_labels_used_for_training_or_selection": contaminated,
               "n": count, "scores": scores}
        report = self.root / "measured.json"
        report.write_text(json.dumps(raw))
        data = {"report": report.name, "report_sha256": audit.fingerprint(report),
                "split_sha256": audit.REFERENCES[self.ref["split"]], "samples": 21, "sample_count_path": ["n"],
                "checkpoint_sha256": slot_sha or self.sha, "metric_paths": {k: ["scores", k] for k in scores}}
        evidence = (self.root / "evidence.json", "rally_sequence", data)
        return audit.score_suite(self.ref, evidence, self.slots, lambda p: (audit.read(p), audit.fingerprint(p)))

    def test_one_regression_blocks_improved_other_score(self):
        self.assertEqual(self.measure({"accuracy": 1, "macro_f1": .7})["status"], "regression")

    def test_missing_is_distinct_from_nonregression(self):
        self.assertEqual(self.measure({"macro_f1": .9})["status"], "incomplete")
        self.assertEqual(self.measure({"accuracy": .8, "macro_f1": .75})["status"], "meets_reference")

    def test_invalid_data_and_selection_fail_closed(self):
        for args in ({"count": 20}, {"contaminated": True}, {"slot_sha": "b"*64}):
            with self.subTest(args=args):
                self.assertEqual(self.measure({"accuracy": .9}, **args)["status"], "invalid")
        self.assertEqual(self.measure({"accuracy": False})["status"], "invalid")

    def test_authored_intervals_require_unique_proposals_within_half_second(self):
        spans = [(300, 310), (310, 350)]
        self.assertEqual(audit.interval_hits(spans, [312]), 1)
        self.assertEqual(audit.interval_hits(spans, [288, 362]), 2)
        self.assertEqual(audit.interval_hits(spans, [287, 363]), 0)

    def test_disjoint_runtime_experts_need_verified_joint_filters_for_both_tasks(self):
        roles = {"court_perception": {"actions", "players", "auxiliary", "tracking"},
                 "rally_sequence": {"action-spotting", "rally-state"}}
        slots = {k: {"sha256": self.sha, "model_id": k} for k in roles}
        raw = {"weights_sha256": {k: self.sha for k in roles}, "model_ids": {k: k for k in roles}}
        for k, names in roles.items():
            pairs = {a + "+" + b: {"direct_parameters": int(k == "court_perception")}
                     for a in names for b in names if a < b}
            raw[k] = {"tasks": dict.fromkeys(names, 1), "intersections": pairs, "output_dependencies": pairs}
        bank = dict(verified=True, basis_rank=48, shared_basis_parameters=2304, stored_original_stems=0,
                    explicit_roundoff_corrections=0, tasks={k: {"basis_vectors_used": 48} for k in ("state", "event")})
        trace = self.root / "trace.json"
        trace.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            audit.verified_sharing(trace, slots)
        raw["rally_sequence"]["folded_joint_patch_basis"] = bank
        trace.write_text(json.dumps(raw))
        self.assertEqual(set(audit.verified_sharing(trace, slots)), set(roles))
        bank["tasks"]["event"]["basis_vectors_used"] = 0
        trace.write_text(json.dumps(raw))
        with self.assertRaises(ValueError):
            audit.verified_sharing(trace, slots)

    def test_bundle_checks_sidecars_and_actual_files(self):
        catalog, models = {}, {}
        for slot, roles in audit.SLOTS.items():
            primary = slot + ".pt"
            path = self.root / primary
            path.write_bytes(slot.encode())
            sha = audit.fingerprint(path)
            files = {primary: {"sha256": sha, "bytes": path.stat().st_size}}
            if len(roles) == 1:
                sidecar = slot + ".config"
                (self.root / sidecar).write_bytes(b"fixture")
                pin = {"sha256": hashlib.sha256(b"fixture").hexdigest(), "bytes": 7}
                catalog[slot] = dict(role=roles[0], variant="retrained", sha256=sha, companions={sidecar: pin})
                files[sidecar] = pin
            models[slot] = {"model_id": slot, "primary": primary, "tasks": list(roles), "architecture": "test", "files": files}
        (self.root / "manifest.json").write_text(json.dumps({"schema_version": 1, "models": models}))
        self.assertEqual(len(audit.verify_bundle(self.root, catalog)), 4)
        extra = self.root / "hidden-weights"
        extra.touch()
        with self.assertRaises(ValueError):
            audit.verify_bundle(self.root, catalog)
        extra.unlink()
        (self.root / "crowd_reaction.config").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            audit.verify_bundle(self.root, catalog)
