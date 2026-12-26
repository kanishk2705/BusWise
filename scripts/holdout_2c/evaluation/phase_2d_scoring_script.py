"""BusWise Phase 2D: one-time holdout scoring under the Phase 2C evaluation protocol v1.0.

The run has three stages, and each must pass completely before the next one starts.

1. PREFLIGHT (no model). It checks:
   - every input against its pinned SHA-256, the protocol included;
   - the frozen Phase 1.3 deliverables against their manifests, and the raw holdout files against their recorded
     hashes;
   - the label population: row count, unique IDs, finite bounds, flag types, and status, date and subgroup counts
     against the frozen reconciliation;
   - the history cap of the primary and alternative feature files;
   - that features join one-to-one to labels;
   - the frozen interface (27 features, frozen order, float32);
   - that the stored HA init equals a recompute with the frozen chain;
   - in execute mode, the LightGBM 4.7.0 distribution, read from package metadata without importing LightGBM.
2. MODEL. The frozen Phase 2B LightGBM model is loaded once, only with the preflight token. The model hash, the
   version pin, the feature names and the tree count are checked again.
3. SCORING, protocol v1.0 sections 3A-3G. The primary run and the sensitivity run use the same model. Scoring includes
   a full determinism re-predict, a bootstrap reproducibility check and a post-run re-verification of the inputs.

The default mode is a dry run: the preflight only, without importing LightGBM.

`--execute` requires all of the following:
- the protocol hash;
- `--reviewed-commit` equal to HEAD;
- the script, the frozen code, the tests and the schema tracked and unchanged against HEAD;
- the script's own SHA-256, equal to its blob at HEAD;
- no earlier scoring marker, unless this is a documented technical-failure rerun that must reproduce the earlier
  predictions byte for byte;
- an output folder that does not exist yet and lies outside every input folder.

The script never trains, refits, tunes or selects a model, and never changes labels, features, bounds or metrics.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for p in ("scripts/modelling", "scripts/modelling_2b", "scripts/audit"):
    sys.path.insert(0, os.path.join(REPO, p))
import phase_2a_common as C2A        # noqa: E402  frozen metric: interval_metrics, violation
import phase_2a_models as M2A        # noqa: E402  frozen HA chain: ha_predict / ha_init
import phase_2b_train as T2B         # noqa: E402  frozen feature order: BASE_FEATURES (imports no LightGBM)
import phase_2a_final_audit as A2A   # noqa: E402  frozen bootstrap: route_bootstrap

PROTOCOL_VERSION = "1.0"
PROTOCOL_MARKER = "**Protocol version 1.0 (frozen).**"
RESULTS = os.environ.get("BUSWISE_RESULTS", "/home/claude/results")
WORK = os.path.join(os.environ.get("CS_WORKDIR", "/root/claude-science-work/claude-042486f3"), ".cache")
SCRIPT_REL = "scripts/holdout_2c/evaluation/phase_2d_scoring_script.py"

# ---------------------------------------------------------------- pinned inputs: role -> (root, relative path, sha256)
# The model, labels and feature hashes are the ones written in protocol v1.0, section 1. The other hashes are
# the committed state at d96f813, the Phase 2C readiness commit.
PINNED = {
    "protocol": ("repo", "reports/phase_2c/phase_2c_evaluation_protocol.md", "c93f55618e9f37c8e00490dabd302f2d986dfc21cd2dabb62788e50764bdb480"),
    "model": ("results", "modelling_phase2b/final/refit_A/model.txt", "7369136956eb8e02f72aba6977dd0b7be3735107bc46e4498bdd9355415d208d"),
    "labels": ("results", "holdout_phase2c/tables/phase_2c_holdout_labels.parquet", "41c77fb0568c5464e637c755efc1157ad9abacc150fc73260b9c7bd268a00b1b"),
    "features_primary": ("work", "p2c/holdout_feature_rows_primary.parquet", "3fcea8a6971b9dc963147e4f87a4c84a8a357f1dc1928823e9bf6c2f47a7e5bf"),
    "features_alternative": ("work", "p2c/holdout_feature_rows_alternative.parquet", "f48a3875093f90428ee2207904dff2410553984b4de7839f8915273d259d04c8"),
    "freeze_record": ("repo", "reports/phase_2b/freeze/phase_2b_freeze_record.json", "4cacc43ee2b4568b458830f5c7693263afc38889c501255d81854fb034dace4e"),
    "config_2b": ("repo", "scripts/modelling_2b/phase_2b_config.json", "a23107f66310f65663e35c1c7cb1346ec954f50c94e833e216bb228c3f320f53"),
    "status_reconciliation": ("repo", "reports/phase_2c/review/phase_2c_status_reconciliation.csv", "646a3fb023edb4c37baba4d6183ef51fed58e2d68be8938f41b06e9c5b659009"),
    "code_phase_2a_common": ("repo", "scripts/modelling/phase_2a_common.py", "93f4703065cdb4583d8b71a87c27d77842f0f72db6f3a80bb253296545b6de88"),
    "code_phase_2a_models": ("repo", "scripts/modelling/phase_2a_models.py", "404c152f798845bd1ab8f3b57942aada159cb746d8d61dc31fa929207bac6822"),
    "code_phase_2b_train": ("repo", "scripts/modelling_2b/phase_2b_train.py", "081249dda72e61d3c481723e3a0feacf2a8c56a8f07210da765043ce96455a72"),
    "code_phase_2a_final_audit": ("repo", "scripts/audit/phase_2a_final_audit.py", "ce721648dd88d1a302c6165538cc42a902db566507e393e4ba6114abaf7d43f1"),
    "raw_hash_list": ("repo", "reports/phase_2b/holdout_raw_sha256.txt", "3a3ea638c9db77867e69c383d752591db06ea2c742e752557cd57392bd6535ae"),
    "manifest_1_3a": ("results", "routes_phase1_3a_corrections/phase_1_3a_deliverable_manifest.csv", "d6f38faffa65461d6ca4152990ffb4eed7f939ca6eda6fdbdac609655a43b13c"),
    "manifest_1_3b": ("results", "arrivals_phase1_3b_validation/phase_1_3b_manifest.csv", "de7d71262b726be866ec6ab9db0e1f8261a7d2b768ea2a96549cdbab9b007b7c"),
    "manifest_1_3c": ("results", "traveltimes_phase1_3c_validation/phase_1_3c_manifest_sha256.csv", "e140c7436d46c371a859f4aa667d9f29f4530c00c4ead0c8998fbf02364308e0"),
    # protocol 3G context (copied unchanged, labelled as not holdout)
    "context_validation": ("results", "modelling_phase2b/tables/phase_2b_validation_results.csv", "bf3f3c8baa7aeff803b48f11a85a0d9c92b024eef54bce6a4047dab4a48286a9"),
    "context_benchmark": ("results", "modelling_phase2b/tables/phase_2b_historical_benchmark.csv", "41b41c457cea4df753f4d44607cad7d4e32f0527914c9688dd293d95ce0fea1c"),
}
FROZEN_MANIFEST_ROOTS = {"manifest_1_3a": ("results", "routes_phase1_3a"), "manifest_1_3b": ("results", "arrivals_phase1_3b"),
                         "manifest_1_3c": ("results", "")}
RAW_DIR = ("work", "holdout_raw_2b")
# files that must be tracked by git and unchanged against HEAD for --execute
TRACKED_FOR_EXECUTE = [SCRIPT_REL, "scripts/modelling/phase_2a_common.py", "scripts/modelling/phase_2a_models.py", "scripts/modelling_2b/phase_2b_train.py",
                       "scripts/audit/phase_2a_final_audit.py", "tests/holdout_2d/test_phase_2d_scoring.py", "tests/holdout_2d/fixtures_2d.py",
                       "scripts/audit/phase_2d_scoring_mutations.py", "reports/phase_2d/phase_2d_scoring_output_schema.json",
                       "reports/phase_2c/phase_2c_evaluation_protocol.md", "reports/phase_2b/freeze/phase_2b_freeze_record.json",
                       "reports/phase_2c/review/phase_2c_status_reconciliation.csv", "reports/phase_2b/holdout_raw_sha256.txt"]

# ---------------------------------------------------------------- frozen expectations (protocol v1.0, Phase 2C reconciliation)
EXPECTED = {
    "n_labels": 3302804,
    "dates": {"2026-12-18": 539236, "2026-12-19": 549708, "2026-12-20": 594687, "2026-12-21": 550009, "2026-12-22": 554213, "2026-12-23": 514951},
    "status": {"strong_attachment": 1582097, "acceptable_with_caution": 729732, "partial_run": 649981, "ambiguous_attachment": 340994},
    "upper_le_0": 16,
    "subgroup_n": {"status_strong_attachment": 1582097, "status_acceptable_with_caution": 729732, "status_partial_run": 649981,
                   "status_ambiguous_attachment": 340994, "nonpositive_geometry": 3350, "nonpositive_geometry_upper_le_0": 16,
                   "unseen_segment_history": 1452},
    "history_cap": {"features_primary": "2026-12-18", "features_alternative": "2026-12-03"},
    "rounds": 790, "lightgbm_version": "4.7.0",
}
HA_CHAIN = ["segment x hour", "segment", "pace"]     # = phase_2a_models.ha_init (protocol 3B)
HA_MIN_COUNT = 3
BOOT_B, BOOT_SEED = 2000, 2026                      # protocol 3C (Phase 2A final-audit setting)
MODEL_KEY = "lightgbm_interval_phase2b"
HA_KEY = "historical_average"                         # the reference key route_bootstrap requires
SUBGROUPS = {                                         # protocol 3D (required)
    "status_strong_attachment": lambda D: D.attachment_status == "strong_attachment",
    "status_acceptable_with_caution": lambda D: D.attachment_status == "acceptable_with_caution",
    "status_partial_run": lambda D: D.attachment_status == "partial_run",
    "status_ambiguous_attachment": lambda D: D.attachment_status == "ambiguous_attachment",
    "nonpositive_geometry": lambda D: D.flag_nonpositive_segment_length,
    "nonpositive_geometry_upper_le_0": lambda D: D.flag_nonpositive_segment_length & (D.travel_time_upper_s <= 0),
    "unseen_segment_history": lambda D: D.segment_unseen_in_frozen_rows,
}
BREAKDOWNS = ["service_date", "quality_tier", "route_confidence", "ha_level", "cutoff_hour_ist", "non_positive_lower"]   # protocol 3E
CATEGORICAL = ["service_date", "route_id", "attachment_status", "run_class", "quality_tier", "route_confidence"]   # memory only
BOOL_FLAGS = ["non_positive_lower", "flag_nonpositive_segment_length", "segment_unseen_in_frozen_rows"]
LABEL_COLS = ["holdout_rid", "pair_id", "run", "route_id", "service_date", "attachment_status", "run_class", "quality_tier", "route_confidence",
              "cutoff_hour_ist", "travel_time_lower_s", "travel_time_upper_s"] + BOOL_FLAGS
FEATURE_KEYS = ["holdout_rid", "pair_id", "run", "route_id", "service_date", "attachment_status", "run_class", "quality_tier", "route_confidence",
                "cutoff_hour_ist", "flag_nonpositive_segment_length", "segment_unseen_in_frozen_rows"]
FEATURE_META = ["H", "ha_init", "ha_level", "h_segh_q50", "h_segh_n", "h_seg_q50", "h_seg_n", "h_pace_len"]
FORBIDDEN_INPUTS = ("seg", "route_code", "route_feature", "route_id", "holdout_rid", "rid")
LEDGER_GLOB = "phase_2d_scoring_started_*.json"


class PreflightError(RuntimeError):
    """Any failed precondition. Execution stops; nothing is repaired."""


class PreflightPassed:
    """Token: only `preflight` creates one, after every check has passed. The model loader requires it."""
    __slots__ = ("record", "_ok")

    def __init__(self, record, _key):
        if _key is not _TOKEN_KEY:
            raise PreflightError("PreflightPassed can only be created by preflight()")
        self.record, self._ok = record, True


_TOKEN_KEY = object()


def fail(msg):
    raise PreflightError(msg)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def roots(repo=REPO, results=RESULTS, work=WORK):
    return {"repo": repo, "results": results, "work": work}


def path_of(spec, R):
    root, rel = spec[0], spec[1]
    return os.path.join(R[root], rel) if rel else R[root]


def dist_version(name):
    """Installed distribution version from package metadata; the package itself is not imported."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


# ---------------------------------------------------------------- 1. preflight
def verify_pinned(pinned, R):
    out = {}
    for role, spec in pinned.items():
        p = path_of(spec, R)
        if not os.path.isfile(p):
            fail(f"input missing: {role} {p}")
        h = sha(p)
        if h != spec[2]:
            fail(f"input hash mismatch: {role} {p}: {h} != pinned {spec[2]}")
        out[role] = {"path": p, "sha256": h, "bytes": os.path.getsize(p)}
    return out


def verify_protocol(path, version=PROTOCOL_VERSION, marker=PROTOCOL_MARKER):
    text = open(path, encoding="utf-8").read()
    if marker not in text:
        fail(f"protocol {path} is not version {version} (marker missing)")
    for need in ("Primary history cutoff", "2026-12-18", "phase_2a_common.interval_metrics", "B = 2,000", "seed 2026"):
        if need not in text:
            fail(f"protocol {path} lacks '{need}'")
    return {"version": version, "marker_found": True}


def manifest_files(manifest_path, root):
    return [(os.path.join(root, r["file"]), r["sha256"]) for r in csv.DictReader(open(manifest_path)) if not r["file"].startswith("repo:")]


def verify_manifest(manifest_path, root):
    files = manifest_files(manifest_path, root)
    for p, h in files:
        if not os.path.isfile(p):
            fail(f"frozen file missing: {p} (manifest {manifest_path})")
        if sha(p) != h:
            fail(f"frozen file changed: {p} (manifest {manifest_path})")
    if not files:
        fail(f"manifest {manifest_path} lists no checkable file")
    return {"manifest": manifest_path, "files_checked": len(files)}


def raw_files(hash_list, raw_dir):
    return [(os.path.join(raw_dir, line.split()[1]), line.split()[0]) for line in open(hash_list) if line.strip()]


def verify_raw(hash_list, raw_dir):
    files = raw_files(hash_list, raw_dir)
    for p, h in files:
        if not os.path.isfile(p) or sha(p) != h:
            fail(f"raw holdout file missing or changed: {p}")
    if not files:
        fail("raw hash list is empty")
    return {"files_checked": len(files)}


def load_labels(path):
    schema = {f.name: str(f.type) for f in pq.read_schema(path)}
    for c in BOOL_FLAGS:
        if schema.get(c) != "bool":
            fail(f"label column {c} is not boolean")
    if not schema.get("cutoff_hour_ist", "").startswith("int"):
        fail("label column cutoff_hour_ist is not an integer type")
    L = pd.read_parquet(path, columns=LABEL_COLS)
    L["pair_id"] = L.pair_id.astype(str)
    for c in CATEGORICAL:
        L[c] = L[c].astype(str).astype("category")
    return L


def check_population(L, exp=EXPECTED):
    if len(L) != exp["n_labels"]:
        fail(f"label population changed: {len(L)} rows, expected {exp['n_labels']}")
    if not L.holdout_rid.is_unique:
        fail("duplicate holdout_rid in labels")
    lo, up = L.travel_time_lower_s.to_numpy(), L.travel_time_upper_s.to_numpy()
    if L.holdout_rid.isna().any() or not (np.isfinite(lo).all() and np.isfinite(up).all()):
        fail("missing identifier or non-finite bound in labels")
    if (lo > up).any():
        fail("a label has lower bound above its upper bound")
    for c in BOOL_FLAGS + ["cutoff_hour_ist"]:          # types are checked on the parquet schema in load_labels
        if L[c].isna().any():
            fail(f"label column {c} has nulls")
    if not (L.non_positive_lower.to_numpy() == (lo <= 0)).all():
        fail("non_positive_lower disagrees with lower <= 0")
    d = {str(k): int(v) for k, v in L.service_date.value_counts().items()}
    if d != exp["dates"]:
        fail(f"label counts by date differ from the frozen counts: {d}")
    s = {str(k): int(v) for k, v in L.attachment_status.value_counts().items()}
    if s != exp["status"]:
        fail(f"label counts by attachment status differ from the frozen counts: {s}")
    return {"n": len(L), "dates": d, "status": s}


def check_reconciliation(recon_path, exp=EXPECTED):
    """The frozen Phase 2C reconciliation must give the same per-status and per-status-per-date label counts."""
    st, sd = {}, {}
    for r in csv.DictReader(open(recon_path)):
        if r["record"] == "status" and float(r["passage_labels_in_label_file"] or 0) > 0:
            st[r["final_status"]] = int(float(r["passage_labels_in_label_file"]))
        if r["record"] == "status_by_date" and float(r["passage_labels"] or 0) > 0:
            sd[(r["final_status"], r["service_date"])] = int(float(r["passage_labels"]))
    if st != exp["status"]:
        fail(f"frozen reconciliation status counts differ from the expected counts: {st}")
    if not sd:
        fail("frozen reconciliation has no status-by-date counts")
    return st, sd


def check_subgroups(L, status_by_date, exp=EXPECTED):
    got = {k: int(f(L).sum()) for k, f in SUBGROUPS.items()}
    if got != exp["subgroup_n"]:
        fail(f"subgroup counts differ from the frozen counts: {got}")
    if int((L.travel_time_upper_s <= 0).sum()) != exp["upper_le_0"]:
        fail("count of labels with upper <= 0 changed")
    sbd = L.groupby(["attachment_status", "service_date"], observed=True).size().to_dict()
    if {(str(k[0]), str(k[1])): int(v) for k, v in sbd.items() if v > 0} != status_by_date:
        fail("label counts by status and date differ from the frozen reconciliation")
    return got


def load_features(path, role, names):
    schema = pq.read_schema(path)
    types = {f.name: str(f.type) for f in schema}
    miss = [c for c in names + FEATURE_KEYS + FEATURE_META if c not in types]
    if miss:
        fail(f"{role}: columns missing: {miss}")
    bad = [c for c in names if types[c] != "float"]
    if bad:
        fail(f"{role}: model columns not float32: {bad}")
    F = pd.read_parquet(path, columns=list(dict.fromkeys(FEATURE_KEYS + FEATURE_META + names)))
    for c in ("pair_id", "H", "ha_level"):
        F[c] = F[c].astype(str)
    for c in CATEGORICAL:
        F[c] = F[c].astype(str).astype("category")
    return F


def check_history_cap(F, role, exp=EXPECTED):
    """The two feature files differ only in their history cap; this makes them impossible to interchange."""
    cap = exp["history_cap"][role]
    want = np.minimum(F.service_date.to_numpy(dtype=object), cap)
    if not (F.H.to_numpy(dtype=object) == want).all():
        fail(f"{role}: history cap column H is not min(service_date, {cap}); primary and alternative feature files interchanged or altered")
    return cap


def check_join(L, F, role):
    if len(F) != len(L):
        fail(f"{role}: {len(F)} feature rows vs {len(L)} labels")
    if not F.holdout_rid.is_unique:
        fail(f"{role}: duplicate holdout_rid in features")
    if not np.array_equal(np.sort(L.holdout_rid.to_numpy()), np.sort(F.holdout_rid.to_numpy())):
        fail(f"{role}: features and labels do not hold the same holdout_rid set (missing or orphaned rows)")
    if not np.array_equal(L.holdout_rid.to_numpy(), F.holdout_rid.to_numpy()):
        fail(f"{role}: rows not aligned on holdout_rid after sorting")
    for c in FEATURE_KEYS:
        a, b = L[c].to_numpy(dtype=object if c in CATEGORICAL else None), F[c].to_numpy(dtype=object if c in CATEGORICAL else None)
        if len(a) != len(b) or not (a == b).all():
            fail(f"{role}: key field {c} differs between labels and features")
    return {"rows": len(F), "one_to_one": True, "key_fields_equal": FEATURE_KEYS}


def check_ha(F, role):
    """The stored ha_init (the model's init score and the HA reference) must agree with the frozen chain recompute.

    Phase 2C computed ha_init the way phase_2b_train.build_rows does: M.ha_init on the float64 history columns,
    before the float32 cast. The file stores those columns as float32, so a recompute from the file matches the
    stored value at float32 precision, and its HA level matches exactly. The stored float64 value is the one used,
    as in Phase 2B.
    """
    p, lv = M2A.ha_predict(F, HA_CHAIN, HA_MIN_COUNT)
    s = F.ha_init.to_numpy(np.float64)
    if not np.array_equal(p.astype(np.float32), s.astype(np.float32), equal_nan=True):
        fail(f"{role}: stored ha_init differs from the frozen HA chain recompute")
    if not (lv.astype(str) == F.ha_level.to_numpy(dtype=str)).all():
        fail(f"{role}: stored ha_level differs from the frozen HA chain recompute")
    if not (np.isfinite(s) & (s >= 1.0)).all():
        fail(f"{role}: non-finite or < 1 s HA value")
    return {"equal_to_recompute_at_float32": True, "bitwise_equal_rows": int((p == s).sum()), "levels_identical": True,
            "levels": {str(k): int(v) for k, v in pd.Series(lv).value_counts().items()}}


def interface_names(freeze_record_path, model_sha256, exp=EXPECTED):
    fr = json.load(open(freeze_record_path))
    names = list(fr["features"])
    for c in FORBIDDEN_INPUTS:
        if c in names:
            fail(f"{c} is a model input in the frozen interface")
    if names != list(T2B.BASE_FEATURES):
        fail("freeze-record features differ from phase_2b_train.BASE_FEATURES")
    if len(names) != 27 or len(set(names)) != 27:
        fail("frozen interface is not 27 distinct features")
    if fr.get("route_policy", {}).get("variant") != "none":
        fail("frozen model is not the no-route-feature variant")
    if fr.get("rounds") != exp["rounds"] or fr.get("lightgbm_version") != exp["lightgbm_version"]:
        fail("freeze record rounds or LightGBM version differ from the expected")
    if fr.get("model_sha256") != model_sha256:
        fail("freeze record model_sha256 differs from the pinned model hash")
    return names, fr


def model_header_names(model_path):
    """Reads the model file's feature_names= line as text. LightGBM is not imported."""
    with open(model_path) as f:
        for line in f:
            if line.startswith("feature_names="):
                return line.strip().split("=", 1)[1].split(" ")
    fail("model file has no feature_names line")


def preflight(R, pinned=PINNED, exp=EXPECTED, check_frozen=True, require_lightgbm=False, version_of=dist_version):
    """Every check runs before the model may be loaded. Returns (token, labels, features by role)."""
    rec = {"preflight_started_utc": utc()}
    rec["inputs"] = verify_pinned(pinned, R)
    rec["protocol"] = verify_protocol(rec["inputs"]["protocol"]["path"])
    if check_frozen:
        rec["frozen_manifests"] = {k: verify_manifest(rec["inputs"][k]["path"], path_of(v, R)) for k, v in FROZEN_MANIFEST_ROOTS.items()}
        rec["raw_holdout"] = verify_raw(rec["inputs"]["raw_hash_list"]["path"], path_of(RAW_DIR, R))
    if rec["inputs"]["features_primary"]["sha256"] == rec["inputs"]["features_alternative"]["sha256"]:
        fail("primary and alternative feature files are the same file")
    for role, mod in (("code_phase_2a_common", C2A), ("code_phase_2a_models", M2A), ("code_phase_2b_train", T2B), ("code_phase_2a_final_audit", A2A)):
        if role in rec["inputs"] and os.path.realpath(mod.__file__) != os.path.realpath(rec["inputs"][role]["path"]):
            fail(f"imported module {mod.__name__} ({mod.__file__}) is not the pinned file {rec['inputs'][role]['path']}")
    names, fr = interface_names(rec["inputs"]["freeze_record"]["path"], rec["inputs"]["model"]["sha256"], exp)
    if model_header_names(rec["inputs"]["model"]["path"]) != names:
        fail("model file feature names differ from the frozen interface")
    rec["interface"] = {"features": names, "n": len(names), "dtype": "float32"}
    v = version_of("lightgbm")
    rec["lightgbm_distribution"] = v
    if require_lightgbm and v != exp["lightgbm_version"]:
        fail(f"LightGBM distribution {v} installed; the frozen model needs {exp['lightgbm_version']}")
    L = load_labels(rec["inputs"]["labels"]["path"]).sort_values("holdout_rid", kind="stable").reset_index(drop=True)
    rec["population"] = check_population(L, exp)
    _, sbd = check_reconciliation(rec["inputs"]["status_reconciliation"]["path"], exp)
    rec["subgroups"] = check_subgroups(L, sbd, exp)
    feats = {}
    for role in ("features_primary", "features_alternative"):
        F = load_features(rec["inputs"][role]["path"], role, names).sort_values("holdout_rid", kind="stable").reset_index(drop=True)
        rec[role] = {"history_cap": check_history_cap(F, role, exp), "join": check_join(L, F, role), "ha": check_ha(F, role)}
        feats[role] = F[names + ["ha_init", "ha_level"]].copy()     # keys verified equal to the labels'; only model inputs kept
        del F
    rec["context_selected_experiment"] = fr.get("selection", {}).get("fraction_choice", {}).get("selected_experiment")
    rec["context"] = context(rec, rec["context_selected_experiment"])          # protocol 3G, built before any marker or model
    rec["preflight_finished_utc"] = utc()
    rec["all_preflight_checks_pass"] = True
    return PreflightPassed(rec, _TOKEN_KEY), L, feats


# ---------------------------------------------------------------- 2. model (only with a preflight token)
def load_frozen_model(token, model_path, names, booster_factory=None, exp=EXPECTED):
    if not isinstance(token, PreflightPassed) or not getattr(token, "_ok", False):
        fail("model load refused: preflight has not passed")
    if sha(model_path) != token.record["inputs"]["model"]["sha256"]:
        fail("model file changed after preflight")
    if booster_factory is None:
        import lightgbm as lgb
        if lgb.__version__ != exp["lightgbm_version"]:
            fail(f"LightGBM {lgb.__version__} != pinned {exp['lightgbm_version']}")
        check_module_origin(lgb, token.record)
        booster_factory = lambda p: lgb.Booster(model_file=p)  # noqa: E731
    bst = booster_factory(model_path)
    if list(bst.feature_name()) != names:
        fail("loaded model feature names differ from the frozen interface")
    if bst.num_trees() != exp["rounds"]:
        fail(f"loaded model has {bst.num_trees()} trees, expected {exp['rounds']}")
    return bst


def check_module_origin(mod, rec, dist_root=None):
    """The imported LightGBM must be the installed distribution's, not a file shadowing it on sys.path."""
    if dist_root is None:
        try:
            dist_root = str(importlib.metadata.distribution("lightgbm").locate_file(""))
        except importlib.metadata.PackageNotFoundError:
            fail("LightGBM distribution not installed")
    f = os.path.realpath(getattr(mod, "__file__", "") or "")
    root = os.path.realpath(dist_root)
    if not f.startswith(root + os.sep):
        fail(f"imported lightgbm ({f}) is not the installed distribution under {root}")
    rec["lightgbm_module_file"] = f
    rec["python_executable"] = sys.executable


# ---------------------------------------------------------------- 3. scoring
def prediction(ha, raw):
    """Exactly phase_2b_train.predict: pred = max(exp(log(ha_init) + raw_score), 1)."""
    return np.maximum(np.exp(np.log(ha) + raw), 1.0)


def score(bst, F, names, label):
    X = F[names].to_numpy(np.float32)        # as phase_2b_train.build_rows: R[BASE_FEATURES].to_numpy(np.float32)
    raw = np.asarray(bst.predict(X, raw_score=True), np.float64)
    ha = F.ha_init.to_numpy(np.float64)
    pm, ph = prediction(ha, raw), np.maximum(ha, 1.0)
    if raw.shape != (len(F),) or not np.isfinite(raw).all() or not np.isfinite(pm).all() or not (pm >= 1.0).all():
        fail(f"{label}: model output is not finite (or not one score per row)")
    return raw, pm, ph


def metric_pair(pm, ph, lo, up):
    return {MODEL_KEY: C2A.interval_metrics(pm, lo, up), HA_KEY: C2A.interval_metrics(ph, lo, up)}


def analysis(D, label, exp=EXPECTED):
    lo, up = D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy()
    pm, ph = D.pred_model.to_numpy(), D.pred_ha.to_numpy()
    out = {"analysis": label, "population": "all passage labels (no row removed)", "overall": metric_pair(pm, ph, lo, up)}
    B = pd.DataFrame({"route_code": D.route_id.to_numpy(dtype=object), "viol_" + MODEL_KEY: C2A.violation(pm, lo, up), "viol_" + HA_KEY: C2A.violation(ph, lo, up)})
    bs, n_routes = A2A.route_bootstrap(B, [HA_KEY, MODEL_KEY], BOOT_B, BOOT_SEED)
    out["bootstrap"] = {"method": "phase_2a_final_audit.route_bootstrap (paired, routes resampled with all rows)", "B": BOOT_B, "seed": BOOT_SEED,
                        "clusters": int(n_routes), "cluster_key": "route_id", "result": bs}
    out["subgroups"] = {}
    for k, f in SUBGROUPS.items():
        m = f(D).to_numpy()
        if int(m.sum()) != exp["subgroup_n"][k]:
            fail(f"{label}: subgroup {k} has {int(m.sum())} rows at scoring time")
        out["subgroups"][k] = metric_pair(pm[m], ph[m], lo[m], up[m])
    out["breakdowns"] = {}
    for col in BREAKDOWNS:
        g = {}
        for v, idx in D.groupby(col, sort=True, observed=True, dropna=False).indices.items():
            g[str(v)] = metric_pair(pm[idx], ph[idx], lo[idx], up[idx])
        if sum(x[MODEL_KEY]["n"] for x in g.values()) != len(D):
            fail(f"{label}: breakdown {col} does not cover every row")
        out["breakdowns"][col] = g
    return out


def prediction_frame(L, F, raw, pm, ph):
    D = L.copy()
    D["ha_level"] = F.ha_level.to_numpy()
    D["ha_init"] = F.ha_init.to_numpy()
    D["upper_le_0"] = D.travel_time_upper_s <= 0
    D["raw_score"] = raw
    D["pred_model"] = pm
    D["pred_ha"] = ph
    D["viol_model"] = C2A.violation(pm, D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy())
    D["viol_ha"] = C2A.violation(ph, D.travel_time_lower_s.to_numpy(), D.travel_time_upper_s.to_numpy())
    return D


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()).hexdigest()


def long_rows(res):
    rows = []

    def add(grouping, group, pair):
        for model, m in pair.items():
            rows.append({"analysis": res["analysis"], "grouping": grouping, "group": group, "model": model, **m})
    add("overall", "all", res["overall"])
    for k, p in res["subgroups"].items():
        add("subgroup", k, p)
    for col, g in res["breakdowns"].items():
        for v, p in g.items():
            add(col, v, p)
    return rows


def records(df):
    return df.to_dict(orient="records")


def context(rec, selected_experiment):
    """Protocol 3G: earlier figures copied unchanged, as the exact CSV text, from pinned files, and labelled. They are
    never holdout results."""
    V = pd.read_csv(rec["inputs"]["context_validation"]["path"], dtype=str, keep_default_na=False)
    HB = pd.read_csv(rec["inputs"]["context_benchmark"]["path"], dtype=str, keep_default_na=False)
    if selected_experiment is None or selected_experiment not in set(V.experiment):
        fail("frozen selected experiment missing from the Phase 2B validation results")
    return {"label": "CONTEXT ONLY - not holdout results",
            "phase_2b_validation": {"label": "validation (not holdout)", "experiment": selected_experiment,
                                    "source_sha256": rec["inputs"]["context_validation"]["sha256"], "rows": records(V[V.experiment == selected_experiment])},
            "phase_2b_historical_benchmark": {"label": "historical benchmark (already-examined test dates; not holdout)",
                                              "source_sha256": rec["inputs"]["context_benchmark"]["sha256"], "rows": records(HB)}}


def protected_dirs(R, pinned):
    d = {os.path.realpath(os.path.dirname(path_of(s, R))) for s in pinned.values()}
    d.add(os.path.realpath(path_of(RAW_DIR, R)))
    d.add(os.path.realpath(R["repo"]))
    for k, v in FROZEN_MANIFEST_ROOTS.items():
        mp = path_of(pinned[k], R)
        if os.path.isfile(mp):
            d |= {os.path.realpath(os.path.dirname(p)) for p, _ in manifest_files(mp, path_of(v, R))}
    return d


def check_outdir(out, R, pinned, ledger_dir=None):
    out = os.path.realpath(out)
    if os.path.exists(out) or os.path.exists(out + ".partial"):
        fail(f"output folder {out} (or {out}.partial) exists; the one-time run writes only to a new folder")
    if ledger_dir is not None:
        led = os.path.realpath(ledger_dir)
        if out == led or led.startswith(out + os.sep):
            fail(f"output folder {out} is the ledger folder or contains it")
    for d in protected_dirs(R, pinned):
        if out == d or out.startswith(d + os.sep):
            fail(f"output folder {out} lies inside the protected input folder {d}")
    return out


def write_new(path, writer):
    with open(path, "xb") as f:      # exclusive create: never overwrites
        writer(f)
    return {"path": path, "sha256": sha(path), "bytes": os.path.getsize(path)}


def dump(obj):
    return json.dumps(obj, indent=1, allow_nan=False).encode()


def run_scoring(token, L, feats, out, R, pinned=PINNED, booster_factory=None, determinism_rows=None, exp=EXPECTED, check_frozen=True, expect_predictions=None):
    rec = token.record
    names = rec["interface"]["features"]
    ctx = rec["context"]
    if booster_factory is None and not rec.get("ledger_marker"):
        fail("the real model may only be scored through one_time_run (no ledger marker)")
    bst = load_frozen_model(token, rec["inputs"]["model"]["path"], names, booster_factory, exp)   # loaded once
    if rec.get("ledger_marker"):
        write_new(rec["ledger_marker"].replace(".json", ".model_loaded.json"), lambda f: f.write(dump({"model_loaded_utc": utc()})))
    rec["model"] = {"loaded_after_preflight": True, "loaded_utc": utc(), "trees": int(bst.num_trees()), "feature_names_match": True}
    results, frames = {}, {}
    for role, label in (("features_primary", "primary"), ("features_alternative", "sensitivity")):
        F = feats[role]
        raw, pm, ph = score(bst, F, names, label)
        k = len(F) if determinism_rows is None else min(determinism_rows, len(F))
        raw2 = np.asarray(bst.predict(F[names].iloc[:k].to_numpy(np.float32), raw_score=True), np.float64)
        if not np.array_equal(raw[:k], raw2):
            fail(f"{label}: predictions are not deterministic")
        D = prediction_frame(L, F, raw, pm, ph)
        if len(D) != exp["n_labels"] or not np.array_equal(D.holdout_rid.to_numpy(), L.holdout_rid.to_numpy()):
            fail(f"{label}: population changed during scoring")
        res = analysis(D, label, exp)
        if json.dumps(analysis(D, label, exp)["bootstrap"], sort_keys=True) != json.dumps(res["bootstrap"], sort_keys=True):
            fail(f"{label}: bootstrap is not reproducible")
        res["history_cap"] = rec[role]["history_cap"]
        res["features_sha256"] = rec["inputs"][role]["sha256"]
        res["prediction_sha256"] = {"model": arr_sha(pm), "ha": arr_sha(ph), "raw_score": arr_sha(raw)}
        res["determinism_check_rows"] = k
        if label == "sensitivity":
            res["note"] = "SENSITIVITY ANALYSIS (history cap 2026-12-03). Not the primary result; never used to choose or replace it."
        results[label], frames[label] = res, D
    if expect_predictions is not None:      # technical-failure rerun: must reproduce the earlier run byte for byte
        if not expect_predictions or any(results[k]["prediction_sha256"] != v for k, v in expect_predictions.items()):
            fail("rerun predictions differ from the earlier run")
        rec["rerun_reproduces_earlier_predictions"] = True
    # nothing may have changed while scoring
    rec["inputs_after_run"] = {k: v["sha256"] for k, v in verify_pinned(pinned, R).items()}
    if check_frozen:
        rec["frozen_after_run"] = {k: verify_manifest(path_of(pinned[k], R), path_of(v, R)) for k, v in FROZEN_MANIFEST_ROOTS.items()}
        rec["raw_after_run"] = verify_raw(path_of(pinned["raw_hash_list"], R), path_of(RAW_DIR, R))
    if rec.get("script_sha256") and sha(os.path.abspath(__file__)) != rec["script_sha256"]:
        fail("scoring script changed during the run")
    final, out = out, out + ".partial"          # everything is written here, then renamed: `final` exists only when complete
    os.makedirs(out)
    files = {}
    for label, D in frames.items():
        files[f"phase_2d_predictions_{label}.parquet"] = write_new(os.path.join(out, f"phase_2d_predictions_{label}.parquet"), lambda f, D=D: D.to_parquet(f, index=False))
    metrics = {"protocol_version": PROTOCOL_VERSION, "primary": results["primary"], "sensitivity": results["sensitivity"], "context": ctx}
    files["phase_2d_holdout_metrics.json"] = write_new(os.path.join(out, "phase_2d_holdout_metrics.json"), lambda f: f.write(dump(metrics)))
    LR = pd.DataFrame(long_rows(results["primary"]) + long_rows(results["sensitivity"]))
    files["phase_2d_holdout_metrics_long.csv"] = write_new(os.path.join(out, "phase_2d_holdout_metrics_long.csv"), lambda f: f.write(LR.to_csv(index=False).encode()))
    rec["outputs"] = {k: dict(v, path=os.path.join(final, k)) for k, v in files.items()}
    rec["prediction_sha256"] = {k: results[k]["prediction_sha256"] for k in results}
    rec["environment"] = {"python": sys.version.split()[0], "platform": platform.platform(),
                          **{k: dist_version(k) for k in ("numpy", "pandas", "pyarrow", "lightgbm")},
                          "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    rec["finished_utc"] = utc()
    files["phase_2d_run_record.json"] = write_new(os.path.join(out, "phase_2d_run_record.json"), lambda f: f.write(json.dumps(rec, indent=1, default=str).encode()))
    lines = "file,bytes,sha256\n" + "".join(f"{os.path.basename(v['path'])},{v['bytes']},{v['sha256']}\n" for v in files.values())
    write_new(os.path.join(out, "phase_2d_outputs_sha256.csv"), lambda f: f.write(lines.encode()))       # written last
    os.rename(out, final)
    return results


# ---------------------------------------------------------------- one-time ledger
def ledger_markers(ledger_dir):
    return sorted(m for m in glob.glob(os.path.join(ledger_dir, LEDGER_GLOB)) if not m.endswith(".model_loaded.json"))


def earlier_predictions(marker_path):
    """Prediction hashes an earlier attempt left behind, from its metrics file or, failing that, its prediction files.
    None if the attempt wrote no predictions."""
    try:
        return _earlier_predictions(marker_path)
    except (OSError, ValueError, KeyError, TypeError) as e:
        fail(f"cannot read what the earlier attempt left ({os.path.basename(marker_path)}: {type(e).__name__}: {e}); "
             "resolve this by hand and amend the protocol before any rerun")
    except Exception as e:  # noqa: BLE001  (e.g. pyarrow errors on a truncated parquet)
        fail(f"cannot read what the earlier attempt left ({os.path.basename(marker_path)}: {type(e).__name__}); "
             "resolve this by hand and amend the protocol before any rerun")


def _earlier_predictions(marker_path):
    m = json.load(open(marker_path))
    for d in (m["out"], m["out"] + ".partial"):
        mp = os.path.join(d, "phase_2d_holdout_metrics.json")
        if os.path.isfile(mp):
            M = json.load(open(mp))
            return {k: M[k]["prediction_sha256"] for k in ("primary", "sensitivity")}
        got = {}
        for k in ("primary", "sensitivity"):
            pp = os.path.join(d, f"phase_2d_predictions_{k}.parquet")
            if os.path.isfile(pp):
                P = pd.read_parquet(pp, columns=["pred_model", "pred_ha", "raw_score"])
                got[k] = {"model": arr_sha(P.pred_model), "ha": arr_sha(P.pred_ha), "raw_score": arr_sha(P.raw_score)}
        if got:
            return got
    return None


def check_ledger(ledger_dir, rerun_reason=None):
    """A first run needs an empty ledger. A rerun needs a documented technical reason and is refused once any run has
    finished. If an earlier attempt left predictions, the rerun must reproduce them byte for byte."""
    existing = ledger_markers(ledger_dir)
    finished = sorted(glob.glob(os.path.join(ledger_dir, "phase_2d_scoring_finished_*.record.json")))
    if existing and not rerun_reason:
        fail(f"scoring has already started once ({os.path.basename(existing[0])}); a rerun needs --rerun-after-technical-failure")
    if rerun_reason and not existing:
        fail("--rerun-after-technical-failure given but no earlier scoring marker exists")
    if finished:
        fail(f"a scoring run has already finished ({os.path.basename(finished[0])}); a re-score is not a technical rerun and needs a protocol amendment")
    expect = None
    for m in existing:
        e = earlier_predictions(m)
        if e is None:
            continue
        if expect is not None and e != expect:
            fail("earlier attempts left different predictions")
        expect = e
    return existing, expect


def one_time_run(R, out, pinned=PINNED, exp=EXPECTED, booster_factory=None, check_frozen=True, extra=None, determinism_rows=None,
                 require_lightgbm=False, ledger_dir=None, rerun_reason=None, version_of=dist_version):
    """Fixed order: ledger and output-folder checks, the full preflight (including the 3G context), a started marker,
    the model load (inside run_scoring), then scoring."""
    if booster_factory is None and not (extra or {}).get("git"):
        fail("the real model may only be scored through --execute (git gate record missing)")
    ledger_dir = ledger_dir or os.path.join(R["results"], "holdout_phase2d")
    earlier, expect = check_ledger(ledger_dir, rerun_reason)
    out = check_outdir(out, R, pinned, ledger_dir)
    token, L, feats = preflight(R, pinned, exp, check_frozen, require_lightgbm, version_of)
    for k, v in (extra or {}).items():
        token.record[k] = v
    token.record["earlier_markers"] = [os.path.basename(m) for m in earlier]
    token.record["rerun_reason"] = rerun_reason
    token.record["rerun_expected_predictions"] = expect
    os.makedirs(ledger_dir, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    marker = os.path.join(ledger_dir, f"phase_2d_scoring_started_{stamp}.json")
    token.record["ledger_marker"] = marker
    write_new(marker, lambda f: f.write(dump({"started_utc": utc(), "out": out, "rerun_reason": rerun_reason, "git_head": token.record.get("git_head"),
                                               "env": {k: os.environ.get(k) for k in ("BUSWISE_RESULTS", "CS_WORKDIR")}})))
    res = run_scoring(token, L, feats, out, R, pinned, booster_factory, determinism_rows, exp, check_frozen, expect)
    write_new(os.path.join(ledger_dir, f"phase_2d_scoring_finished_{stamp}.record.json"),
              lambda f: f.write(dump({"out": out, "run_record_sha256": sha(os.path.join(out, "phase_2d_run_record.json")),
                                      "metrics_prediction_sha256": {k: res[k]["prediction_sha256"] for k in res}, "finished_utc": utc()})))
    return res


# ---------------------------------------------------------------- git gate (execute only)
def git(repo, *args):
    p = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if p.returncode != 0:
        fail(f"git {' '.join(args)} failed in {repo}: {p.stderr.decode(errors='replace').strip()[:200]}")
    return p.stdout


def verify_git(repo, reviewed_commit, tracked=TRACKED_FOR_EXECUTE, script_rel=SCRIPT_REL, no_untracked_in=("scripts", "tests")):
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if not reviewed_commit or head != reviewed_commit:
        fail(f"HEAD {head} is not the reviewed commit {reviewed_commit}")
    for rel in tracked:
        git(repo, "ls-files", "--error-unmatch", "--", rel)
    p = subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", *tracked], capture_output=True)
    if p.returncode != 0:
        fail("a reviewed file differs from HEAD")
    if git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        fail("git worktree has uncommitted changes to tracked files")
    if git(repo, "status", "--porcelain", "--untracked-files=all", "--", *no_untracked_in).strip():
        fail(f"untracked files under {', '.join(no_untracked_in)} (they could shadow imported modules)")
    blob = git(repo, "show", f"HEAD:{script_rel}")
    if hashlib.sha256(blob).hexdigest() != sha(os.path.join(repo, script_rel)):
        fail("the scoring script differs from its blob at HEAD")
    return {"head": head, "tracked_and_clean": tracked, "script_blob_sha256": hashlib.sha256(blob).hexdigest()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="preflight only (default); never imports LightGBM")
    g.add_argument("--execute", action="store_true", help="the one-time scoring run")
    ap.add_argument("--protocol-sha256", help="required with --execute")
    ap.add_argument("--script-sha256", help="required with --execute: this file's hash at the reviewed commit")
    ap.add_argument("--reviewed-commit", help="required with --execute: the full commit hash that was reviewed and approved")
    ap.add_argument("--out", default=os.path.join(RESULTS, "holdout_phase2d", "scoring"))
    ap.add_argument("--rerun-after-technical-failure", metavar="REASON", help="only after a documented technical failure")
    ap.add_argument("--preflight-report", help="dry run: where to write the preflight record (new file)")
    a = ap.parse_args(argv)
    R = roots()
    T0 = time.time()
    if a.execute:
        if a.protocol_sha256 != PINNED["protocol"][2]:
            fail("--protocol-sha256 does not match the pinned protocol v1.0 hash")
        if a.script_sha256 != sha(os.path.abspath(__file__)):
            fail("--script-sha256 does not match this script (not the reviewed version)")
        if os.environ.get("BUSWISE_RESULTS") not in (None, "/home/claude/results"):
            fail("BUSWISE_RESULTS is set to a non-default results root; the one-time run uses the default ledger")
        g_rec = verify_git(REPO, a.reviewed_commit)
        res = one_time_run(R, a.out, require_lightgbm=True, rerun_reason=a.rerun_after_technical_failure,
                           extra={"git": g_rec, "git_head": g_rec["head"], "script_sha256": a.script_sha256, "protocol_sha256_argument": a.protocol_sha256})
        print(json.dumps({"primary_overall": res["primary"]["overall"], "seconds": round(time.time() - T0, 1), "out": a.out}, indent=1))
        return 0
    token, L, feats = preflight(R)
    rep = dict(token.record, mode="dry-run (preflight only; model not loaded; no predictions)", seconds=round(time.time() - T0, 1),
               lightgbm_imported="lightgbm" in sys.modules, script_sha256=sha(os.path.abspath(__file__)), python_executable=sys.executable,
               distributions={k: dist_version(k) for k in ("numpy", "pandas", "pyarrow", "lightgbm")})
    if a.preflight_report:
        write_new(a.preflight_report, lambda f: f.write(json.dumps(rep, indent=1, default=str).encode()))
    print(json.dumps({"all_preflight_checks_pass": True, "seconds": rep["seconds"], "lightgbm_imported": "lightgbm" in sys.modules,
                      "lightgbm_distribution": token.record["lightgbm_distribution"]}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PreflightError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        sys.exit(2)
