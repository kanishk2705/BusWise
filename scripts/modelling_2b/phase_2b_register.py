"""Phase 2B feature availability register: Phase 2A register rows for the features the frozen model uses, with the
Phase 2B status of every feature (including route identity variants and report-only fields)."""
import argparse
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2a-register", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = pd.read_csv(a.p2a_register)
    rec = json.load(open(a.freeze))
    used = set(rec["features"])
    route = rec["route_policy"]["variant"]
    st = []
    for f in R.feature:
        if f in used:
            st.append("used by frozen Phase 2B model (unchanged from Phase 2A)")
        elif f == "route_code":
            st.append("not used in Phase 2B: Phase 2A dictionary was built from all partitions' IDs; replaced by training-only variants, and no-route was selected on validation"
                      if route == "none" else "not used in Phase 2B: replaced by training-only route_feature")
        else:
            st.append(R.loc[R.feature == f, "used_by"].iloc[0] if "REPORT" in str(R.loc[R.feature == f, "group"].iloc[0]) else "not used by Phase 2B model")
    R["phase_2b_status"] = st
    extra = [{"feature": "route_feature (categorical_train_dict)", "group": "static", "source": "route_id -> integer code from that fit's training rows only; any other route -> reserved unseen code",
              "time_reference": "training rows only", "why_available_at_prediction_time": "a bus's route is known when it is tracked; the dictionary is fixed at training time",
              "used_by": "Phase 2B experiment E2_cat (not selected)", "leakage_test": "test_route_dictionaries_are_training_only; mutation 'validation route added to dictionary'",
              "phase_2b_status": "compared on validation; not selected"},
             {"feature": "route_feature (grouped_regularised)", "group": "static", "source": "as above, routes with < 1000 training rows pooled as 'rare'; unseen code separate; min_data_per_group 500, cat_smooth 50, max_cat_threshold 16",
              "time_reference": "training rows only", "why_available_at_prediction_time": "as above", "used_by": "Phase 2B experiment E2_grp (not selected)",
              "leakage_test": "test_route_dictionaries_are_training_only; mutation 'large route pooled as rare'",
              "phase_2b_status": "compared on validation; not selected" if route != "grouped_regularised" else "used by frozen Phase 2B model"}]
    R = pd.concat([R, pd.DataFrame(extra)], ignore_index=True)
    R.to_csv(a.out, index=False)
    print(R[["feature", "phase_2b_status"]].to_string())


if __name__ == "__main__":
    main()
