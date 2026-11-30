"""Join project use to the flight census; propagate documented exposure across physical log aliases."""
from collections import defaultdict
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
LABEL = {1: "no_documented_exposure_and_technical_basis", 2: "documented_project_exposure",
         3: "observation_or_platform_incompatible", 4: "history_or_admissibility_unresolved"}


def classify():
    flights = pd.read_csv(HERE / "flights.csv", keep_default_na=False)
    paths = pd.read_csv(HERE / "log_paths.csv", keep_default_na=False)
    uncertain_aliases = paths[paths.identity_basis.isin(["suspected_copy_name_and_size", "protected_unknown_identity"])]
    uncertain_aliases.assign(category=4, reason="protected copy without verified content identity").to_csv(
        HERE / "unverified_aliases.csv", index=False)
    uses = pd.read_csv(HERE / "usage_by_log.csv", keep_default_na=False)
    if uses.exposure.dtype != bool:
        raise ValueError("exposure column must contain explicit booleans")
    identity = defaultdict(set)
    for f in flights.itertuples():
        for key in (f.sha256, f.flight_id, f.qgc_relative):
            if key:
                identity[key].add(f.physical_log_id)
    for p in paths.itertuples():
        if p.physical_log_id and p.qgc_relative:
            identity[p.qgc_relative].add(p.physical_log_id)
    evidence = defaultdict(list)
    unmatched = []
    for use in uses.itertuples(index=False):
        physical = set().union(*(identity[k] for k in (use.sha256, use.flight_id, use.log_path) if k))
        if len(physical) > 1:
            raise ValueError(f"ambiguous normalized identity for {use.log_path}")
        if physical:
            evidence[next(iter(physical))].append(use)
        else:
            unmatched.append(use._asdict())
    # Some archived roles can refer to logs no longer present on this server.
    pd.DataFrame(unmatched, columns=uses.columns).to_csv(HERE / "historical_roles_outside_catalog.csv", index=False)
    records = []
    for flight in flights.itertuples(index=False):
        history = evidence[flight.physical_log_id]
        positive = [u for u in history if u.exposure]
        classes = sorted({u.role_class for u in history})
        identity_known = bool(flight.sha256) and not str(flight.recovery_relation).endswith("unresolved")
        if positive:
            category = 2
        elif flight.compatibility == "incompatible":
            category = 3
        elif (flight.compatibility == "basis_confirmed" and identity_known and
              "uncertain_use" not in classes and not flight.protected_raw):
            category = 1
        else:
            category = 4
        direct = [u for u in positive if u.flight_id == flight.flight_id]
        records.append(dict(**flight._asdict(), category=category, category_label=LABEL[category],
            exposure_at_physical_log=bool(positive), exact_segment_role_documented=bool(direct),
            exposure_basis="exact_segment" if direct else "physical_log_or_alias" if positive else "no_documented_positive",
            history_classes="|".join(classes), role_studies="|".join(sorted({u.study for u in positive})),
            training=any(u.role_class=="training" for u in history),
            selection=any(u.role_class=="model_selection" for u in history),
            performance=any(u.role_class=="performance" for u in history),
            research_decision=any(u.role_class=="research_decision" for u in history),
            history_evidence_rows=len(history)))
    table = pd.DataFrame(records)
    table.to_csv(HERE / "flight_audit.csv", index=False)
    table.loc[table.category == 1].to_csv(HERE / "independent_candidates.csv", index=False)
    table.groupby(["category","category_label","compatibility"]).agg(
        records=("flight_id","size"), physical_logs=("physical_log_id","nunique")
    ).to_csv(HERE / "category_summary.csv")
    table.assign(month=table.date.str[:7].replace("", "unknown")).groupby(["month","category"]).agg(
        records=("flight_id","size"), physical_logs=("physical_log_id","nunique")
    ).to_csv(HERE / "monthly_summary.csv")
    status = dict(records=len(table), distinct_physical_log_keys=table.physical_log_id.nunique(),
        unresolved_copy_paths=len(uncertain_aliases),
        records_by_category={str(i): int(table.category.eq(i).sum()) for i in LABEL},
        independent_candidate_physical_logs=table.loc[table.category == 1,"physical_log_id"].nunique(),
        archived_role_records=len(uses), archived_role_records_outside_catalog=len(unmatched))
    (HERE/"availability.json").write_text(json.dumps(status, indent=2)+"\n")
    return table


if __name__ == "__main__":
    classify()
