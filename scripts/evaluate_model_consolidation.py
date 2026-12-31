"""Compare four deployable checkpoints with the eight frozen local teachers.

With no arguments this verifies the assembled models/match-analysis-four and
its paired evidence; store the resulting JSON with --output PATH.

Pass --evidence once per student. Each JSON points to evaluation files relative to
itself. A suite names its report and report_sha256, checkpoint_sha256,
split_sha256, samples, sample_count_path and metric_paths. An optional
split_path identifies the split fingerprint inside the report. Paths within a
JSON document are arrays of keys. Each linked report must contain
checkpoint_sha256 and the boolean test_labels_used_for_training_or_selection.
Final mappings are in runs/consolidate-models/audit/fidelity-final/.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
TEACHERS = ROOT / "runs/optimize-models"
TRIAL = ROOT / "runs/consolidate-models"
DEPLOYED = ROOT / "models/match-analysis-four"
FINAL_AUDIT = TRIAL / "audit/fidelity-final"
SLOTS = {
    "court_perception": ("ball-tracking", "ball-fallback", "player-action-detection", "player-pose"),
    "rally_sequence": ("rally-state", "action-spotting"),
    "crowd_reaction": ("crowd-reaction",),
    "narration_asr": ("narration-asr",),
}
TRACK = "track/report.json"
BOX = "ball/temperature/box-test.json"
ACTIONS = "action/report.json"
POSE = "pose/verified/official-metrics.json"
STATE = "state/report.json"
SPOTTING = "temporal/fresh-candidate.json"
SPOTTING_PRIOR = "temporal/prior-benchmark.json"
PRIOR_MANIFEST = "../../data/public_benchmarks/volleyball/vnl_stes/prepared/test_final_sealed/manifest.json"
BLIND_MANIFEST = "../consolidate-models/temporal/unseen-test/manifest.json"
BLIND_TEACHER = "../consolidate-models/temporal/unseen-test/teacher.json"
CONFIRM_MANIFEST = "../consolidate-models/temporal/confirmation-test/manifest.json"
CONFIRM_TEACHER = "../consolidate-models/temporal/confirmation-test/teacher.json"
REFERENCES = {
    TRACK: "dd30a12e474950956216e8bac55078668d68941a6cd0c2a9e96afedff6b2a22f",
    "ball/split-lock.json": "b94f71dca643b0978b52f77c8e641e75f2a9780beeab9efb4aa27c5fc395c211",
    "ball/temperature/test-lock.json": "09e0a75e7f1edca8d272f92b80367a87f36fc2c4f086f7348b4169a5b8e3dbcf",
    "ball/temperature/fresh-test.json": "da38b61a4ef35b5f7a10f7cf8885f2b2480375e31162fb50fbf0abd9868c231e",
    BOX: "546e8feba2417fbadc8029117639f7881347f621069fb0e9b9d50e3ce0475ceb",
    "ball/temperature/combined-tracking.json": "423b9cc67f5c7f68426095e0cebd1e255f5351be1f87be0f1afa7f5e2941251f",
    "action/test-manifest.json": "6200d0ebc19659d00b8c3dbf6d5a3e7006d813e33560bd210f2316f93e8a8f7a",
    ACTIONS: "9b9347bcffea33fd139c0131f8bd1336c5bc6ffa1bab97d0a21aed4b52fa7829",
    "state/old.pt": "79a8f72216d1e0399e0eca294b99fe530be00b36c8d81d37ca15f410ae76103d",
    "state/fresh_uniform.pt": "7f6bfe826b67cf7c4ff648662ca560cff0fa5715d40650c33cb125888faa25b0",
    "state/fresh_serve.pt": "e4af020ab384b2e84124fecdd4850b7ccfcb751dd187060195578b83d10facdf",
    "state/public-test.pt": "647c15ed18a36094605fa8c158db86bf4d4fc0259077bd995fd10f4d2378503a",
    STATE: "ed5b7d92e87ae136dede5e997ae29856cc9d54e314f825dd2549fc9fc7569d19",
    "state/by-date.json": "40657678fd869fc7e602654e11e83d989ee2ab8ac1a0c41ba570a18f13a763a3",
    "pose/holdout2-plan.json": "511ed2b87d5900d82ff7bec2d86cc9d0956202fd3d4114a500f583f5a031a1e6",
    "pose/result.json": "76ed8be5ca355c0dc83d58fb1b3a0003c7376a7f8cb0e2bbdc15d5e5ccc04625",
    POSE: "81cc0911729d909103d068e6b6a27a47e90c7f32936e9dea7771ac1531f7a312",
    "temporal/new-test/manifest.json": "aae403b77d4d92371c651f30e4f15cb77967a3ec8ae911f270fee45edf538370",
    SPOTTING: "ba4d104a8a4e63eeb847b73d652ffa1fc0d6a3c49077df88ca9270c0f17dad0b",
    SPOTTING_PRIOR: "83d18ead922fc1281aa1bbca0af9acaa5c1524aed35ec4a7394f3c7be0850579",
    PRIOR_MANIFEST: "63fd40e4ccc645f20509b53511f2f90aeb94c764f30cf9eadcf9a76cb43d3b57",
    BLIND_MANIFEST: "2046158c48de087f3ed2497516a8a176ece344871b17cfc2d144f1e49789d1ce",
    BLIND_TEACHER: "756ba63cc4798ce0c08e72d197d86db084d26e03f92d8a44cf4341533057bea5",
    CONFIRM_MANIFEST: "49aa790daa5dc1946850727bff64e17b743ec779b70a2fa52410a977ad4e6459",
    CONFIRM_TEACHER: "c9b69cbe6e045e8cca412f4553245ba78a05ea08d592eda4dd498ddee9bd69a8",
    "sound/second/test.json": "f841e43e09adecd2d25a0c73d3eb779d26b8ec25148b56e857feab57bcc74439",
    "sound/transfer/test.json": "ab3c2e3a39e95b133bc7edc94be54cb97ff267302ea49c8dd1021d1340926447",
    "asr-next/report.json": "098f517f5e156902865cb4973837fe40628621403c232ce9ef76bef7ccedcd22",
}
WEIGHT_EXTENSIONS = {".pt", ".pth", ".onnx", ".safetensors", ".bin", ".ckpt", ".engine", ".tflite", ".gguf"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def nested(data, keys):
    for key in keys:
        data = data[key]
    return data


def benchmark_suites():
    suites = {}

    def add(name, role, n, split, report, prefix, metrics):
        suites[name] = dict(role=role, samples=n, split=split, source=report,
                            metrics={key: (*prefix, *suffix) for key, suffix in metrics.items()})

    for group, n in (("official", 4500), ("unused_clips", 1899)):
        add("tracking-" + group, "ball-tracking", n, TRACK, TRACK, ("scores", group, "candidate"),
            {"f1": ("f1",)})
    add("fallback-boxes", "ball-fallback", 179, "ball/split-lock.json", BOX, ("splits", "test"), {
        "mAP50": ("metrics", "metrics/mAP50(B)"), "mAP50-95": ("metrics", "metrics/mAP50-95(B)")})
    add("fallback-boxes-operating", "ball-fallback", 179, "ball/split-lock.json", BOX, ("splits", "test"),
        {f"f1@{x}": ("operating", x, "f1") for x in ("0.25", "0.65")})
    add("fallback-missing", "ball-fallback", 513, "ball/temperature/test-lock.json",
        "ball/temperature/fresh-test.json", ("results", "joint", "all", "models", "temperature"),
        {f"f1@{x}": (x, "f1") for x in ("0.25", "0.65")})
    add("tracking-pipeline", "ball-fallback", 6552, "ball/temperature/test-lock.json",
        "ball/temperature/combined-tracking.json", ("results", "all", "final"),
        {f"f1@{x}": (x, "all", "f1") for x in ("0.25", "0.65")})
    add("actions-graz", "player-action-detection", 140, "action/test-manifest.json", ACTIONS,
        ("candidate", "heldout_graz"), {"mAP50": ("metrics/mAP50(B)",), "mAP50-95": ("metrics/mAP50-95(B)",),
        **{f"AP-{label}": ("per_class", label) for label in ("serve", "receive", "set", "spike", "block")}})
    # Each source, timestamp, truth and basis for these 26 windows is recorded in this report.
    add("actions-gym", "player-action-detection", 26, ACTIONS, ACTIONS,
        ("candidate", "heldout_local"), {"f1": ("f1",), "balanced_accuracy": ("balanced_accuracy",)})
    add("pose-coco", "player-pose", 512, "pose/holdout2-plan.json", POSE, ("scores", "selected"),
        {"oks_AP": ("AP",), **{k: (k,) for k in ("AP50", "AP75", "AP_medium", "AP_large", "AR")}})
    add("pose-box", "player-pose", 512, "pose/holdout2-plan.json", "pose/result.json", (),
        {"mAP50-95": ("holdout_box_mAP50_95", "selected")})
    for split, n in (("fresh_uniform", 21), ("fresh_serve", 3), ("public-test", 114), ("old", 10)):
        add("state-" + split, "rally-state", n, f"state/{split}.pt", STATE, ("metrics", split, "candidate"),
            {"macro_f1": ("macro_f1",), "accuracy": ("accuracy",)})
    add("state-20261124", "rally-state", 11, "state/fresh_uniform.pt", "state/by-date.json",
        ("20261124", "candidate"), {"macro_f1": ("macro_f1_present_classes",), "accuracy": ("accuracy",)})
    for name, n, manifest, report in (
            ("spotting-vnl", 40, "temporal/new-test/manifest.json", SPOTTING),
            ("spotting-prior", 6, PRIOR_MANIFEST, SPOTTING_PRIOR),
            ("spotting-blind", 24, BLIND_MANIFEST, BLIND_TEACHER),
            ("spotting-confirmation", 40, CONFIRM_MANIFEST, CONFIRM_TEACHER)):
        # The six-rally set has zero scoring-event ground truth and an undefined teacher F1 for score.
        labels = ("serve", "receive", "set", "spike", "block") + (() if n == 6 else ("score",))
        add(name, "action-spotting", n, manifest, report, ("metrics",),
            {**{f"micro_f1@{t}": (t, "micro", "f1") for t in ("0.2", "0.5", "1.0")},
             **{f"f1-{label}@0.5": ("0.5", "per_class", label, "f1") for label in labels}})
    return suites


def contained(directory, name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError(f"Invalid deployment path {name!r}")
    path = directory / rel
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError(f"External deployment dependency {name!r}")
    return path


def verify_bundle(directory, catalog):
    manifest = read(directory / "manifest.json")
    models = manifest["models"]
    if manifest["schema_version"] != 1 or set(models) != set(SLOTS):
        raise ValueError("Expected the four deployment slots in schema version 1")
    known_visual_hashes = {m["sha256"] for m in catalog.values() if m["role"] in (*SLOTS["court_perception"], *SLOTS["rally_sequence"])}
    files = set()
    weights = set()
    slots = {}
    model_ids = set()
    for slot, roles in SLOTS.items():
        m = models[slot]
        primary = m["primary"]
        if not m["architecture"] or not m["model_id"] or m["model_id"] in model_ids:
            raise ValueError(f"{slot}: missing architecture or invalid model ID")
        model_ids.add(m["model_id"])
        if sorted(m["tasks"]) != sorted(roles) or primary not in m["files"]:
            raise ValueError(f"{slot}: incomplete task or file declarations")
        if files.intersection(m["files"]):
            raise ValueError(f"{slot}: files assigned to multiple models")
        files.update(m["files"])
        weight_files = {name for name in m["files"] if Path(name).suffix.lower() in WEIGHT_EXTENSIONS}
        if weight_files != {primary}:
            raise ValueError(f"{slot}: expected exactly one learned parameter artifact, got {sorted(weight_files)}")
        weights.add(primary)
        for name, pin in m["files"].items():
            path = contained(directory, name)
            if path.stat().st_size != pin["bytes"] or fingerprint(path) != pin["sha256"]:
                raise ValueError(f"Invalid artifact fingerprint for {name}")
        sha = m["files"][primary]["sha256"]
        if slot in ("crowd_reaction", "narration_asr"):
            ident, = (key for key, entry in catalog.items() if entry["role"] == roles[0] and entry["variant"] == "retrained")
            entry = catalog[ident]
            if m["model_id"] != ident or sha != entry["sha256"]:
                raise ValueError(f"{slot}: deployed primary differs from the retrained teacher")
            base = Path(primary)
            expected = {primary}
            for template, required in entry["companions"].items():
                companion = str(base.with_name(template.format(stem=base.stem)))
                expected.add(companion)
                if m["files"].get(companion) != {"sha256": required["sha256"], "bytes": required["bytes"]}:
                    raise ValueError(f"{slot}: missing or altered {companion}")
            if set(m["files"]) != expected:
                raise ValueError(f"{slot}: unrecognized companion files")
        elif sha in known_visual_hashes:
            raise ValueError(f"{slot}: primary is an original single-task visual teacher")
        slots[slot] = {"model_id": m["model_id"], "sha256": sha, "bytes": m["files"][primary]["bytes"],
                       "files_verified": len(m["files"]), "primary": primary, "tasks": list(roles)}
    found = {str(f.relative_to(directory)) for f in directory.rglob("*") if f.is_file()}
    if found != files | {"manifest.json"} or len({v["sha256"] for v in slots.values()}) != len(weights):
        raise ValueError(f"Unexpected or duplicated deployed files (undeclared: {sorted(found - files - {'manifest.json'})})")
    return slots


def verified_score(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid metric {value!r}")
    return value


def parameter_bytes(catalog):
    sizes = {}
    for entry in catalog.values():
        if entry["variant"] != "retrained":
            continue
        sizes[entry["sha256"]] = entry["bytes"]
        for name, companion in entry.get("companions", {}).items():
            if Path(name).suffix in WEIGHT_EXTENSIONS:
                sizes[companion["sha256"]] = companion["bytes"]
    return sum(sizes.values())


def score_suite(ref, evidence, slots, evaluation_cache):
    summary = {"role": ref["role"], "samples": ref["samples"], "split_sha256": REFERENCES[ref["split"]],
               "baseline_report": ref["source"], "split_reference": ref["split"],
               "baseline": ref["baseline"], "candidate": {}, "deltas": {}, "status": "missing"}
    if evidence is None:
        return summary
    path, slot, record = evidence
    try:
        if ref["role"] not in SLOTS[slot]:
            raise ValueError("Task from wrong student")
        report_path = (path.parent / record["report"]).resolve()
        raw, sha = evaluation_cache(report_path)
        if sha != record["report_sha256"] or record["split_sha256"] != summary["split_sha256"]:
            raise ValueError("Report or evaluation split fingerprint mismatch")
        if "split_path" in record and nested(raw, record["split_path"]) != record["split_sha256"]:
            raise ValueError("Evaluation runner observed a different split")
        candidate_sha = raw["checkpoint_sha256"]
        if (candidate_sha != record["checkpoint_sha256"] or not isinstance(candidate_sha, str)
                or len(candidate_sha) != 64 or any(c not in "0123456789abcdef" for c in candidate_sha)):
            raise ValueError("Evaluated checkpoint identity mismatch")
        if slots is not None and candidate_sha != slots[slot]["sha256"]:
            raise ValueError("Evaluated checkpoint differs from deployed checkpoint")
        if raw["test_labels_used_for_training_or_selection"] is not False:
            raise ValueError("Held-out labels used in training/selection or declaration missing")
        if type(record["samples"]) is not int or record["samples"] != ref["samples"]:
            raise ValueError("Sample count differs from the frozen scope")
        if nested(raw, record["sample_count_path"]) != ref["samples"]:
            raise ValueError("Sample count differs in raw evaluation")
        summary.update(report=str(report_path), report_sha256=sha, checkpoint_sha256=candidate_sha)
        for key, selector in record["metric_paths"].items():
            if key not in ref["metrics"] or not isinstance(selector, list) or not selector:
                raise ValueError(f"Invalid metric selector for {key}")
            summary["candidate"][key] = verified_score(nested(raw, selector))
            summary["deltas"][key] = summary["candidate"][key] - ref["baseline"][key]
        if any(delta < -1e-7 for delta in summary["deltas"].values()):
            summary["status"] = "regression"
        elif summary["candidate"].keys() == ref["baseline"].keys():
            summary["status"] = "meets_reference" if slots is not None else "deployment_unverified"
        else:
            summary["status"] = "incomplete"
    except (KeyError, TypeError, IndexError, ValueError, OSError) as error:
        summary.update(status="invalid", error=str(error))
    return summary


def verified_sharing(trace_path, slots):
    trace = read(trace_path)
    required_roles = {"court_perception": {"actions", "players", "auxiliary", "tracking"},
                      "rally_sequence": {"rally-state", "action-spotting"}}
    result = {}
    for slot, roles in required_roles.items():
        group = trace[slot]
        if trace["weights_sha256"][slot] != slots[slot]["sha256"] or trace["model_ids"][slot] != slots[slot]["model_id"]:
            raise ValueError(f"{slot}: network trace identifies different deployed parameters")
        required_pairs = {a + "+" + b for a in roles for b in roles if a < b}
        if set(group["tasks"]) != roles or required_pairs != group["intersections"].keys():
            raise ValueError(f"{slot}: incomplete runtime traces")
        for pair in required_pairs:
            if group["intersections"][pair]["direct_parameters"] <= 0:
                bank = group.get("folded_joint_patch_basis", {})
                if (slot != "rally_sequence" or bank.get("verified") is not True or bank.get("basis_rank") != 48
                        or bank.get("shared_basis_parameters") != 2304 or bank.get("stored_original_stems") != 0
                        or bank.get("explicit_roundoff_corrections") != 0 or
                        any(bank.get("tasks", {}).get(task, {}).get("basis_vectors_used") != 48 for task in ("event", "state"))):
                    raise ValueError(f"{slot}: no runtime parameter or verified shared input-kernel representation for {pair}")
            if slot == "court_perception" and group["output_dependencies"][pair]["direct_parameters"] <= 0:
                # A compiled filter can depend on the shared learned basis at load time.
                # Its exact reconstruction is checked separately from forward-call overlap.
                fold = group.get("folded_auxiliary_stem") or {}
                discrete = group.get("quantized_tracking_stem") or {}
                routed = "auxiliary" in pair.split("+") and fold.get("verified") is True and fold.get("compiled_filter_values")
                quantized = ("tracking" in pair.split("+") and discrete.get("verified") is True and
                             discrete.get("different_heatmap_pixels_when_zeroed", 0) > 0 and discrete.get("restoring_stem_recovers_all_values") is True)
                if not routed and not quantized:
                    raise ValueError(f"{slot}: task outputs do not depend on shared parameters for {pair}")
        result[slot] = group
    return result


def interval_hits(spans, frames):
    times = sorted(frames)
    hits = 0
    for lo, hi in sorted(spans, key=lambda span: span[1]):
        take = next((i for i, t in enumerate(times) if lo - 12.5 <= t <= hi + 12.5), None)
        if take is not None:
            hits += 1
            times.pop(take)
    return hits


def check_blind_match(directory, slots, catalog):
    """Check held-out activity intervals. This source labels event spans, not contacts or negatives."""
    protocol_sha = "3b62e3c6841c83c4156f0d87391640fe7fb344917586d346fb1cca52954327ff"
    if fingerprint(directory / "protocol.json") != protocol_sha:
        raise ValueError("Cross-match protocol differs from its pre-inference lock")
    protocol = read(directory / "protocol.json")
    frames_sha = fingerprint(directory / "frames.json")
    candidate = read(directory / "candidate.json")
    teacher = read(directory / "teacher.json")
    lock = read(directory / "candidate-lock.json")
    if (lock["checkpoint_sha256"] != slots["rally_sequence"]["sha256"]
            or lock["protocol_sha256"] != protocol_sha or lock["inputs_sha256"] != frames_sha
            or lock["spatial_sha256"] not in (None, slots["court_perception"]["sha256"])):
        raise ValueError("Cross-match evaluation ran on different weights or inputs")
    start, stop = protocol["source_frame_half_open"]
    for run, required in ((teacher, catalog["action-spotting-resnet18-bigru-soft-targets"]["sha256"]),
                          (candidate, slots["rally_sequence"]["sha256"])):
        if (run["checkpoint_sha256"] != required or run["protocol_sha256"] != protocol_sha
                or run["frames_manifest_sha256"] != frames_sha or run["frames"] != stop-start
                or run["test_labels_used_for_training_or_selection"] is not False):
            raise ValueError("Cross-match eval did not cover the frozen clip with the specified checkpoint")
        for row in run["predictions"]:
            if (type(row["frame_index"]) is not int or not 0 <= row["frame_index"] < stop-start
                    or row["label"] not in (*protocol["counts"], "score")):
                raise ValueError("Invalid timestamp or class in cross-match predictions")
            verified_score(row["raw_probability"])
    rows = {}
    for label, count in protocol["counts"].items():
        spans = sorted((r["first"], r["last"]) for r in protocol["events"] if r["label"] == label)
        if len(spans) != count:
            raise ValueError("Invalid span count in the cross-match protocol")
        baseline_count = sum(p["label"] == label for p in teacher["predictions"])
        output = {}
        for version, run in (("teacher", teacher), ("candidate", candidate)):
            predictions = [p for p in run["predictions"] if p["label"] == label]
            top = sorted(predictions, key=lambda p: (-p["raw_probability"], p["frame_index"]))[:baseline_count]
            measured = {}
            for mode, items in (("native", predictions), ("teacher_budget", top)):
                hits = interval_hits(spans, [p["frame_index"] + start for p in items])
                measured[mode] = {"hits": hits, "total": count, "proposals": len(items), "recall": hits/count}
            if measured != run["metrics"][label]:
                raise ValueError(f"Could not reproduce {version} interval recall for {label}")
            output[version] = measured
        output["passed"] = all(output["candidate"][m]["hits"] >= output["teacher"][m]["hits"]
                               for m in ("native", "teacher_budget"))
        rows[label] = output
    replay = candidate.get("structural_replay")
    if slots["rally_sequence"]["model_id"] == "rally-state-action-videomae-resnet18-bigru-shared-patch-experts":
        if (not replay or replay["blind"] is not False or replay["event_features"] != (stop-start)*3584
                or replay["event_probabilities"] != (stop-start)*6 or replay["event_features"] != replay["equal_event_features"]
                or replay["event_probabilities"] != replay["equal_event_probabilities"] or replay["all_timestamps_classes_and_scores_identical"] is not True):
            raise ValueError("The structural replay does not reproduce the native feature, score and proposal streams")
    return {"match": protocol["match"], "frames": stop - start, "annotated_spans": sum(protocol["counts"].values()),
            "metrics": rows, "passed": all(v["passed"] for v in rows.values()), "protocol_sha256": protocol_sha,
            "frames_manifest_sha256": frames_sha, "directory": str(directory), "structural_replay": replay}


def raw_operating_points(reference, evaluations, slots, cached, local_contacts=None):
    """Keep false alarms and actual recovery visible when a higher F1 trades them off."""
    gym = evaluations["actions-gym"]
    pipeline = evaluations["tracking-pipeline"]
    scopes = {}
    regressed = []

    def record(name, teacher, candidate, directions):
        smaller = [k for k, direction in directions.items() if direction * (candidate[k] - teacher[k]) < -1e-7]
        scopes[name] = {"teacher": teacher, "candidate": candidate, "regressed_metrics": smaller}
        regressed.extend(f"{name}/{k}" for k in smaller)

    def gym_counts(m):
        return {k: m[k] for k in ("tp", "fn", "fp", "tn")}

    def gym_row_counts(rows):
        by = dict(tp=0, fn=0, fp=0, tn=0)
        for row in rows:
            action = row["truth"]
            scores = row["paired_conf"]
            outcome = ("fp" if max(scores.values()) >= .4 else "tn") if action == "idle" else ("tp" if scores[action] >= .4 else "fn")
            by[outcome] += 1
        return by

    directions = {"tp": 1, "fn": -1, "fp": -1, "tn": 1}
    if gym["status"] in ("meets_reference", "regression"):
        old = cached(reference / ACTIONS)[0]["candidate"]["heldout_local"]
        new = cached(Path(gym["report"]))[0]["local_action"]
        counts = gym_row_counts(new["rows"])
        if counts != gym_counts(new["metrics"]):
            raise ValueError("Candidate raw gym counts disagree with per-window predictions")
        record("gym_november_26_raw", gym_counts(old), counts, directions)
    if pipeline["status"] in ("meets_reference", "regression"):
        old = cached(reference / pipeline["baseline_report"])[0]["results"]["all"]["final"]
        new = cached(Path(pipeline["report"]))[0]["combined"]["gates"]
        for gate in ("0.25", "0.65"):
            fields = {"tp": 1, "fp": -1, "fn": -1, "precision": 1, "recall": 1}
            record("tracking_6552_raw@" + gate, {k: old[gate]["all"][k] for k in fields},
                   {k: new[gate][k] for k in fields}, fields)
    if slots:
        folder = reference.parent / "consolidate-models/local-action-blind"
        prior, sha = cached(folder / "confirmations.json")
        lock, lock_sha = cached(folder / "locked-windows.json")
        if sha != "d17d81bf1047434e999f4acc4ad3328ac10acb683ffd0af1241d2ed5caec92e1" or lock_sha != prior["frozen"]["independent_windows_sha256"]:
            raise ValueError("Local two-date confirmation report differs from frozen evaluation")
        weight_sha = slots["court_perception"]["sha256"]
        log = prior if weight_sha == "5539a4984bc6346cf23a53cce9e3ead48c20df2256eccb01d00ae1af28581492" else None
        if local_contacts is not None:
            log, _ = cached(local_contacts)
            if (log["checkpoint_sha256"] != weight_sha or log["teacher_sha256"] != "852c7b317c328f86fd3101997e6ca20b99dd4b4e0432994ee99a654f95b4d88f"
                    or log["test_labels_used_for_training_or_selection"] is not False or log["frozen"]["independent_windows_sha256"] != lock_sha
                    or log["fresh_rows"]["eight"] != prior["fresh_rows"]["eight"]):
                raise ValueError("Local two-date report is not bound to this candidate and the paired teacher")
        if log is not None:
            for rows in log["fresh_rows"].values():
                if [{k: v for k, v in r.items() if k != "paired_conf"} for r in rows] != lock["labels"]:
                    raise ValueError("Local blind windows differ from frozen controls")
            record("gym_september_october_17_raw", gym_row_counts(log["fresh_rows"]["eight"]),
                   gym_row_counts(log["fresh_rows"]["four"]), directions)
    required = {"gym_november_26_raw", "tracking_6552_raw@0.25", "tracking_6552_raw@0.65", "gym_september_october_17_raw"}
    return {"complete": set(scopes) == required, "passed": not regressed and set(scopes) == required,
            "scopes": scopes, "regressions": regressed,
            "note": "Both gym checks use raw operating points; temporal/motion confirmation policies are separate. The September/October set includes 4 archived spike windows and 13 visually screened idle intervals."}


def temporal_replay(suites, slots, cached):
    if not slots or slots["rally_sequence"]["model_id"] != "rally-state-action-videomae-resnet18-bigru-shared-patch-experts":
        return None
    path = Path(suites["spotting-confirmation"]["report"])
    raw = cached(path)[0]
    groups = {}
    for name, key in (("old", "prior"), ("fresh", "vnl"), ("unseen", "blind"), ("confirmation", "confirmation")):
        group = raw["spotting"][name]
        diff = group["max_abs_differences"]
        if (group["manifest_sha256"] != suites["spotting-" + key]["split_sha256"] or not group["historical_metrics_equal"]
                or not group["original_proposals_equal"] or set(diff) != {"features", "head_logits", "probabilities", "historical_event_scores"}
                or any(v != 0 for v in diff.values())):
            raise ValueError(f"Temporal expert failed the full native replay for {name}")
        groups[name] = {k: group[k] for k in ("n_clips", "frames", "proposals", "max_abs_differences")}
    states = raw["state_paired_against_runtime_original"]
    for name, count in (("fresh_uniform", 21), ("fresh_serve", 3), ("public-test", 114), ("old", 10)):
        g = states[name]
        if (g["baseline"]["n"] != count or g["max_abs_probability_difference"] != 0 or g["paired_labels_equal"] is not True
                or g["source_sha256"] != suites["state-" + name]["split_sha256"]):
            raise ValueError(f"Temporal expert failed the full state-distribution replay for {name}")
    return {"state_windows": sum(s["baseline"]["n"] for s in states.values()), "max_state_probability_difference": 0.0,
            "VNL": groups, "total_proposals": sum(g["proposals"] for g in groups.values()), "total_frames": sum(g["frames"] for g in groups.values()),
            "evaluation_kind": raw["evaluation_kind"], "evidence_sha256": cached(path)[1]}


def evaluate(reference, directory, evidence_files, trace_path=None, blind_match=None, local_contacts=None):
    errors = []
    catalog = read(ROOT / "src/volleymole/model_catalog.json")
    suites = benchmark_suites()
    slots = None
    try:
        slots = verify_bundle(directory, catalog)
    except (KeyError, ValueError, OSError, TypeError) as error:
        errors.append(f"deployment: {error}")
    sharing = None
    if slots is not None:
        try:
            sharing = verified_sharing(trace_path or directory.parent / "audit/network-trace.json", slots)
        except (KeyError, ValueError, OSError, TypeError) as error:
            errors.append(f"runtime backbone sharing: {error}")
    declarations = {}
    for path in evidence_files:
        try:
            document = read(path)
            slot = document["slot"]
            for key, record in document["suites"].items():
                if key in declarations or key not in suites or slot not in SLOTS:
                    raise ValueError(f"Unknown or duplicate suite {key!r} in {path}")
                declarations[key] = (path, slot, record)
        except (KeyError, ValueError, OSError, TypeError) as error:
            errors.append(f"evidence: {error}")
    @lru_cache(maxsize=None)
    def cached(path):
        return read(path), fingerprint(path)
    for name, sha in REFERENCES.items():
        if fingerprint(reference / name) != sha:
            raise ValueError(f"Frozen teacher evaluation or split changed: {name}")
    evaluations = {}
    for key, spec in suites.items():
        baseline = cached(reference / spec["source"])[0]
        spec["baseline"] = {k: verified_score(nested(baseline, pointer)) for k, pointer in spec["metrics"].items()}
        evaluations[key] = score_suite(spec, declarations.get(key), slots, cached)
    cross_match = None
    if slots:
        try:
            cross_match = check_blind_match(blind_match or TRIAL / "audit/graz-blind", slots, catalog)
        except (KeyError, ValueError, TypeError, OSError) as error:
            errors.append(f"cross-match: {error}")
    try:
        operating = raw_operating_points(reference, evaluations, slots, cached, local_contacts)
    except (OSError, ValueError, TypeError, KeyError) as error:
        operating = {"passed": False, "complete": False, "error": str(error)}
        errors.append(f"raw operating points: {error}")
    paired_temporal = None
    try:
        paired_temporal = temporal_replay(evaluations, slots, cached)
    except (OSError, ValueError, TypeError, KeyError) as error:
        errors.append(f"temporal expert native replay: {error}")
    satisfied = all(s["status"] == "meets_reference" for s in evaluations.values()) and bool(cross_match and cross_match["passed"])
    regressions = {name: [metric for metric, delta in row["deltas"].items() if delta < -1e-7]
                   for name, row in evaluations.items() if row["status"] == "regression"}
    if cross_match and not cross_match["passed"]:
        regressions["independent_match"] = [name for name, row in cross_match["metrics"].items() if not row["passed"]]
    baseline_bytes = parameter_bytes(catalog)
    candidate_bytes = sum(m["bytes"] for m in slots.values()) if slots else None
    fsd = cached(reference / "sound/second/test.json")[0]["summary"]["FSD"]
    vgg = cached(reference / "sound/transfer/test.json")[0]
    narration = cached(reference / "asr-next/report.json")[0]["metrics"]["novel_strict_primary"]["selected"]
    retained = {
        "crowd_reaction": {"FSD50K": {"n": fsd["n"], "macro_AP": fsd["macro_AP"]["optimized"],
                                     "macro_F1": fsd["macro_F1"]["optimized"]},
                           "VGGSound": dict(n=vgg["rows"], **vgg["summary"]["optimized"])},
        "narration_asr": {"strict_novel_scripts": {k: narration[k] for k in ("n", "characters", "cer_raw", "cer_output")}},
    }
    return {
        "passed": satisfied and operating["passed"] and not errors and slots is not None, "errors": errors,
        "primary_benchmarks_passed": satisfied, "primary_metric_regressions": regressions,
        "raw_operating_points": operating,
        "definition": "Every listed metric must match or exceed the retrained teacher on the same samples. Absolute numerical tolerance 1e-7, no averaging across tasks. Audio and ASR require exact model and companion files.",
        "scope_limits": [
            "These comparisons characterize fixed datasets. They are not population-level guarantees.",
            "Tracker author/pretraining overlap is unknown. Graz action ground truth omits the ball. COCO lacks gym-specific keypoint labels.",
            "The 11 November 24 gym windows are date-disjoint; November 17 also contributed validation windows. Public state labels derive from event timestamps.",
            "The historical 6, earlier 40, additional 24 and final 40 VNL rallies are distinct clips from China vs Poland. The final 40 were blind for the trained shared-deep student. A subsequent task-routed model replays these same known clips to check output fidelity. The 114 public state windows reuse this match. The historical six have one block and no scoring-event annotations.",
            "Graz provides labels from a different match with 33 positive activity intervals. The primary comparison checks per-class interval recall at the native and teacher proposal budgets. Its annotations do not support event precision, scoring or contact timestamps.",
            "Local speech is synthesized narration, and no local crowd event timestamps were available.",
        ],
        "deployment": {"directory": str(directory), "primary_count": len(slots) if slots else None, "slots": slots,
                       "teacher_weight_bytes": baseline_bytes, "candidate_weight_bytes": candidate_bytes,
                       "weight_byte_reduction_fraction": 1 - candidate_bytes / baseline_bytes if slots else None},
        "shared_parameter_trace": sharing,
        "independent_match": cross_match,
        "paired_temporal_expert": paired_temporal,
        "retained_models": {slot: {"identity": "all_catalog_files_verified" if slots else "unverified",
                                  "reference": metrics,
                                  "candidate_evidence": "equivalence by identity of files; no metric recomputation" if slots else None}
                            for slot, metrics in retained.items()},
        "suites": evaluations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=TEACHERS)
    parser.add_argument("--deployment", type=Path, default=DEPLOYED)
    parser.add_argument("--evidence", type=Path, action="append", default=[])
    parser.add_argument("--network-trace", type=Path, help="Runtime module trace from this candidate's weights")
    parser.add_argument("--cross-match", type=Path, help="Directory with the frozen Graz vs Gleisdorf temporal check")
    parser.add_argument("--local-contacts", type=Path, help="Paired raw class predictions on the 17 frozen September/October windows")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.deployment.resolve() == DEPLOYED.resolve():
        if not args.evidence:
            args.evidence = [FINAL_AUDIT / (slot + ".json") for slot in ("court_perception", "rally_sequence")]
        args.network_trace = args.network_trace or FINAL_AUDIT / "network-trace.json"
        args.cross_match = args.cross_match or TRIAL / "temporal-experts/graz-replay"
        args.local_contacts = args.local_contacts or TRIAL / "audit/local-contact-class-experts.json"
    try:
        report = evaluate(args.reference, args.deployment, args.evidence, args.network_trace, args.cross_match, args.local_contacts)
    except (KeyError, ValueError, TypeError, OSError) as error:
        report = {"passed": False, "errors": [str(error)]}
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(f"{'PASS' if report['passed'] else 'FAIL'} {args.output}")
    else:
        print(output, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
