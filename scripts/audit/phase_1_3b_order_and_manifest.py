"""Phase 1.3B: (1) event order along each run, judged on the time bounds rather than the midpoint convention;
(2) SHA-256 manifest of the delivered files. Reads files only.

Order check: for consecutive events of a run (by scheduled stop order), the later stop's event interval
[min lower bound, max upper bound] lying entirely before the earlier stop's interval would be a real order violation;
an earlier midpoint alone is within the stated uncertainty when the intervals overlap.
"""

import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p13b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo_c = ["arrival_lower_ts", "departure_lower_ts", "passage_lower_ts", "arrival_upper_ts", "passage_upper_ts"]
    hi_c = ["arrival_upper_ts", "departure_upper_ts", "passage_upper_ts", "departure_lower_ts", "arrival_lower_ts"]
    pairs = mid_back = strict = 0
    for f in sorted(glob.glob(os.path.join(a.p13b, "evidence", "events_b*.parquet"))):
        E = pd.read_parquet(f, columns=["run", "scheduled_order", "event_ts_repr"] + sorted(set(lo_c + hi_c))).sort_values(["run", "scheduled_order"])
        lo = E[lo_c].min(axis=1).to_numpy()
        hi = E[hi_c].max(axis=1).to_numpy()
        same = E.run.to_numpy()[1:] == E.run.to_numpy()[:-1]
        pairs += int(same.sum())
        mid_back += int(((np.diff(E.event_ts_repr.to_numpy()) < 0) & same).sum())
        strict += int(((hi[1:] < lo[:-1]) & same).sum())
    order = {"consecutive_event_pairs": pairs, "later_stop_with_earlier_midpoint": mid_back,
             "later_stop_interval_entirely_before_earlier_stop_interval": strict}
    chk = json.load(open(os.path.join(a.p13b, "phase_1_3b_checks.json")))
    rows = []
    for p in sorted(glob.glob(os.path.join(a.p13b, "**", "*"), recursive=True)):
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, a.p13b)
        n, unit = None, ""
        if p.endswith(".parquet"):
            n, unit = pq.ParquetFile(p).metadata.num_rows, "rows"
        elif p.endswith(".csv"):
            n, unit = sum(1 for _ in open(p)) - 1, "rows"
        elif rel == "stop_arrival_events.csv.gz":
            n, unit = chk["visit_rows_events"], "rows (from checks; equal to the parquet rows, tested)"
        elif rel == "stop_arrival_event_exceptions.csv.gz":
            n, unit = chk["exception_rows_total"], "rows (from checks)"
        rows.append({"file": rel, "count": n, "unit": unit, "bytes": os.path.getsize(p), "sha256": sha(p)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "phase_1_3b_manifest.csv"), index=False)
    json.dump(order, open(os.path.join(a.out, "phase_1_3b_event_order.json"), "w"), indent=1)
    print(json.dumps(order, indent=1))
    print(pd.DataFrame(rows)[["file", "count", "bytes"]].to_string())


if __name__ == "__main__":
    main()
