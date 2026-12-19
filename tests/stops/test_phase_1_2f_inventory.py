"""Invariant tests for the Phase 1.2F approved stop inventory.

Run:  BUSWISE_GTFS=... BUSWISE_P12A=... BUSWISE_P12B=... BUSWISE_P12C=... BUSWISE_P12D=... BUSWISE_P12E=... \
      BUSWISE_P12F=... python -m pytest tests/stops/test_phase_1_2f_inventory.py -q
Each variable is a folder: GTFS v32, then the output folders of Phases 1.2A-1.2F. The tests read files only.
"""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "stops", "phase_1_2f.py")
sys.path.insert(0, os.path.dirname(SCRIPT))
import phase_1_2f  # noqa: E402

ENV = {k: os.environ.get(f"BUSWISE_{k}") for k in ["GTFS", "P12A", "P12B", "P12C", "P12D", "P12E", "P12F"]}
needs_data = pytest.mark.skipif(not all(ENV.values()), reason="set BUSWISE_GTFS, BUSWISE_P12A ... BUSWISE_P12F to run data tests")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---- policy unit tests (no data needed)
def test_policy_approves_only_p1_without_caution():
    assert phase_1_2f.decide("P1", "none")[:2] == ("approve", True)
    assert phase_1_2f.decide("P1", "minor")[:2] == ("defer", False)
    assert phase_1_2f.decide("P1", "major")[:2] == ("defer", False)
    assert phase_1_2f.decide("P2", "none")[:2] == ("defer", False)
    assert phase_1_2f.decide("P2", "minor")[:2] == ("defer", False)
    assert phase_1_2f.decide("group", None)[:2] == ("accept_group", False)
    assert phase_1_2f.decide("info", None)[:2] == ("keep_separate", False)


def test_policy_rejects_unknown_cases():
    with pytest.raises(ValueError):
        phase_1_2f.decide("P1", "unknown")
    with pytest.raises(ValueError):
        phase_1_2f.decide("P3", None)


# ---- data fixtures
@pytest.fixture(scope="module")
def data():
    rd = lambda p, **k: pd.read_csv(p, float_precision="round_trip", **k)
    inv = rd(os.path.join(ENV["P12F"], "stop_inventory_phase_1_2f_approved.csv"),
             dtype={"gtfs_stop_id": str, "gtfs_stop_code": str, "gtfs_stop_lat_original": str, "gtfs_stop_lon_original": str,
                    "physical_stop_group_id": str, "excluded_pair_id": str, "proposal_gps_candidate_id": str}, keep_default_na=False, na_values=[""])
    inv["physical_stop_group_id"] = inv.physical_stop_group_id.fillna("")
    inv["excluded_pair_id"] = inv.excluded_pair_id.fillna("")
    log = rd(os.path.join(ENV["P12F"], "phase_1_2f_decision_log.csv"), dtype={"stop_or_group_id": str, "member_stop_ids": str})
    reg = rd(os.path.join(ENV["P12E"], "phase_1_2e_approval_register.csv"), dtype={"gtfs_stop_id": str})
    stops = pd.read_csv(os.path.join(ENV["GTFS"], "stops.txt"), dtype=str).set_index("stop_id")
    cand = rd(os.path.join(ENV["P12A"], "candidate_stops.csv"), usecols=["candidate_id", "lat", "lon"]).set_index("candidate_id")
    pairs = pd.read_csv(os.path.join(ENV["P12B"], "opposite_direction_pairs.csv"), dtype={"stop_id_1": str, "stop_id_2": str})
    stt_ids = set(pd.read_csv(os.path.join(ENV["GTFS"], "stop_times.txt"), dtype=str, usecols=["stop_id"]).stop_id)
    return dict(inv=inv, I=inv.set_index("gtfs_stop_id"), log=log, reg=reg, stops=stops, cand=cand, pairs=pairs, stt_ids=stt_ids)


@needs_data
def test_01_all_6862_official_stops_once(data):
    inv, stops = data["inv"], data["stops"]
    assert len(inv) == 6862 and inv.gtfs_stop_id.is_unique and set(inv.gtfs_stop_id) == set(stops.index)


@needs_data
def test_02_exactly_17_corrections_applied_and_they_are_the_no_caution_p1(data):
    inv, reg = data["inv"], data["reg"]
    p1 = reg[reg.review_priority == "P1"]
    assert inv.coordinate_correction_applied.sum() == 17
    assert set(inv.gtfs_stop_id[inv.coordinate_correction_applied]) == set(p1.gtfs_stop_id[p1.caution_level == "none"])


@needs_data
def test_03_all_54_minor_p1_deferred(data):
    I, reg = data["I"], data["reg"]
    minor = reg.gtfs_stop_id[(reg.review_priority == "P1") & (reg.caution_level == "minor")]
    assert len(minor) == 54
    assert (I.loc[minor, "coordinate_decision"] == "defer").all() and not I.loc[minor, "coordinate_correction_applied"].any()


@needs_data
def test_04_r100_deferred(data):
    I, reg = data["I"], data["reg"]
    sid = reg.gtfs_stop_id[reg.item_id == "R100"].iloc[0]
    r = I.loc[sid]
    assert r.coordinate_decision == "defer" and not r.coordinate_correction_applied
    assert r.working_lat == r.official_lat and r.working_lon == r.official_lon


@needs_data
def test_05_all_7_p2_deferred(data):
    I, reg = data["I"], data["reg"]
    p2 = reg.gtfs_stop_id[reg.review_priority == "P2"]
    assert len(p2) == 7
    assert (I.loc[p2, "coordinate_decision"] == "defer").all() and not I.loc[p2, "coordinate_correction_applied"].any()


@needs_data
def test_06_20_groups_with_40_members(data):
    g = data["inv"][data["inv"].physical_stop_group_id != ""]
    assert g.physical_stop_group_id.nunique() == 20 and len(g) == 40
    assert (g.groupby("physical_stop_group_id").size() == 2).all()
    assert (g.physical_group_status.str.startswith("accepted")).all()


@needs_data
def test_07_no_excluded_or_opposite_pair_grouped(data):
    inv, pairs = data["inv"], data["pairs"]
    g = inv[inv.physical_stop_group_id != ""]
    excluded = inv[inv.excluded_pair_id != ""]
    assert len(excluded) == 20 and excluded.excluded_pair_id.nunique() == 10
    assert not set(excluded.gtfs_stop_id) & set(g.gtfs_stop_id)
    pairset = {frozenset(p) for p in zip(pairs.stop_id_1, pairs.stop_id_2)}
    for _, m in g.groupby("physical_stop_group_id").gtfs_stop_id:
        assert frozenset(m) not in pairset


@needs_data
def test_08_gtfs_ids_names_codes_and_timetable_refs_unchanged(data):
    I, stops = data["I"], data["stops"]
    assert data["stt_ids"] <= set(I.index)
    assert (I.loc[stops.index, "gtfs_stop_code"].to_numpy() == stops.stop_code.to_numpy()).all()
    assert (I.loc[stops.index, "stop_name"].to_numpy() == stops.stop_name.to_numpy()).all()
    fp = json.load(open(os.path.join(ENV["P12F"], "fingerprints.json")))
    assert fp["after"]["gtfs_v32"]["stop_times.txt"] == sha(os.path.join(ENV["GTFS"], "stop_times.txt"))
    assert fp["after"]["gtfs_v32"]["stops.txt"] == sha(os.path.join(ENV["GTFS"], "stops.txt"))


@needs_data
def test_09_non_approved_working_coordinates_equal_official(data):
    na = data["inv"][~data["inv"].coordinate_correction_applied]
    assert len(na) == 6845
    assert (na.working_lat == na.official_lat).all() and (na.working_lon == na.official_lon).all()
    assert (na.working_coordinate_source == "official GTFS v32").all()


@needs_data
def test_10_approved_working_coordinates_equal_gps_exactly(data):
    ap = data["inv"][data["inv"].coordinate_correction_applied]
    c = data["cand"].loc[ap.proposal_gps_candidate_id]
    assert (ap.working_lat.to_numpy() == c.lat.to_numpy()).all() and (ap.working_lon.to_numpy() == c.lon.to_numpy()).all()
    assert np.allclose(ap.working_lat, ap.proposed_lat, atol=1e-9, rtol=0)
    assert (ap.working_lat != ap.official_lat).all()


@needs_data
def test_11_original_gtfs_coordinates_preserved(data):
    I, stops = data["I"], data["stops"]
    assert (I.loc[stops.index, "gtfs_stop_lat_original"].to_numpy() == stops.stop_lat.to_numpy()).all()
    assert (I.loc[stops.index, "gtfs_stop_lon_original"].to_numpy() == stops.stop_lon.to_numpy()).all()
    assert (I.loc[stops.index, "official_lat"].to_numpy() == stops.stop_lat.map(float).to_numpy()).all()
    assert (I.loc[stops.index, "official_lon"].to_numpy() == stops.stop_lon.map(float).to_numpy()).all()


@needs_data
def test_12_no_source_file_modified():
    fp = json.load(open(os.path.join(ENV["P12F"], "fingerprints.json")))
    assert fp["unchanged"] and fp["before"] == fp["after"]
    dirs = {"gtfs_v32": ENV["GTFS"], "phase_1_2b": ENV["P12B"], "phase_1_2c": ENV["P12C"], "phase_1_2d": ENV["P12D"], "phase_1_2e": ENV["P12E"]}
    for k, d in dirs.items():
        for rel, h in fp["before"][k].items():
            assert sha(os.path.join(d, rel)) == h, f"{k}/{rel} changed"
    for rel, h in fp["before"]["phase_1_2a"].items():
        assert sha(os.path.join(ENV["P12A"], rel)) == h


@needs_data
def test_decision_log_matches_inventory(data):
    log, inv = data["log"], data["inv"]
    assert len(log) == 109 and log.item_id.is_unique
    assert log.decision.value_counts().to_dict() == {"defer": 62, "accept_group": 20, "approve": 17, "keep_separate": 10}
    assert log.coordinates_applied.sum() == 17
    assert set(log.stop_or_group_id[log.coordinates_applied]) == set(inv.gtfs_stop_id[inv.coordinate_correction_applied])
    assert set(log.stop_or_group_id[log.decision == "accept_group"]) == set(inv.physical_stop_group_id[inv.physical_stop_group_id != ""])
    assert (log.decision_rationale.str.len() > 0).all() and (log.evidence_basis.str.len() > 0).all()


@needs_data
def test_deferred_proposals_keep_their_evidence(data):
    d = data["inv"][data["inv"].coordinate_decision == "defer"]
    assert len(d) == 62
    assert d.proposed_lat.notna().all() and d.proposal_gps_candidate_id.str.startswith("C").all()
    assert (d.coordinate_evidence_basis.str.len() > 0).all()


@needs_data
def test_rerun_reproduces_outputs_byte_for_byte(tmp_path):
    args = [sys.executable, SCRIPT, "--gtfs-dir", ENV["GTFS"], "--p12a", ENV["P12A"], "--p12b", ENV["P12B"], "--p12c", ENV["P12C"],
            "--p12d", ENV["P12D"], "--p12e", ENV["P12E"], "--out", str(tmp_path)]
    subprocess.run(args, check=True, capture_output=True)
    for f in ["stop_inventory_phase_1_2f_approved.csv", "phase_1_2f_decision_log.csv"]:
        assert sha(tmp_path / f) == sha(os.path.join(ENV["P12F"], f)), f
