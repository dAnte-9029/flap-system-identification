"""Resolve an evaluation identity and its authorization before any observation access."""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "periodic_architecture_v5"
sys.path.insert(0, str(V5))
from frozen import ROOT, registry, sha
from run_frozen import check_lock

LOCK = "e2e35864db3a8b92e8eff7e25633bab063ed9b065f1b61779574e4c3ce74acbd"
BASELINE = "61a906970272d280892dd28a3b7ebe1887c29788"
V5_RESULTS = V5 / "results"
HISTORICAL = "historical_holdout"
VALIDATION = "development_replay"


@dataclass
class Scope:
    name: str
    partition: str
    dataset: Path
    members: list
    roster_hash: str
    permission: dict


def resolve(name, authorization=None, *, metadata_only=False):
    if name not in (VALIDATION, HISTORICAL):
        raise ValueError("unknown evaluation identity")
    if sha(V5_RESULTS / "protocol_lock.json") != LOCK:
        raise ValueError("Phase V protocol lock differs from the published revision")
    check_lock()
    if sha(V5_RESULTS / "validation/primary.csv") != "4a8013533718df32363fc296abcbed0d7109ea67bdbb0f8a6660c289eaf09e06":
        raise ValueError("frozen development endpoint table differs")
    if json.loads((V5_RESULTS / "audit_status.json").read_text())["clearance"] != "not_passed":
        raise ValueError("unexpected change to the original independence audit")
    roster = HERE / "historical_roster.csv"
    digest = sha(roster)
    if digest != "968d8694fe118cbc60c8012027c863f93018ea75f4105be1b56d43ff001b68c5":
        raise ValueError("historical roster differs")
    if name == HISTORICAL:
        if authorization is None and not metadata_only:
            raise PermissionError("historical holdout requires separate explicit user authorization")
        permission = {"evaluation": HISTORICAL, "approved": False}
        if authorization is not None:
            permission = json.loads(Path(authorization).read_text())
            required = {"evaluation": HISTORICAL, "protocol_lock_sha256": LOCK, "roster_sha256": digest}
            if (permission.get("approved") is not True or any(permission.get(k) != v for k, v in required.items())
                    or not isinstance(permission.get("user_instruction"), str) or not permission["user_instruction"].strip()):
                raise PermissionError("authorization does not identify this frozen historical cohort and purpose")
        part = "test"
    else:
        if authorization is not None:
            raise ValueError("development replay does not consume a holdout authorization")
        part = "validation"
        permission = {"evaluation": VALIDATION}

    version, root = registry("velocity_rate")
    if version != "velocity_rate_multistep_v1":
        raise ValueError(version)
    if sha(root / "flight_provenance.json") != sha(ROOT / "dataset" / version / "flight_provenance.json"):
        raise ValueError("registered provenance metadata differs from the frozen identity")
    records = json.loads((root / "flight_provenance.json").read_text())
    members = [row for row in records if row["split"] == part and row["sampling_group"] == "main_50hz"]
    if name == HISTORICAL:
        fields = ["flight_id", "sha256", "flight_date", "log_path", "flight_index"]
        fixed = pd.read_csv(roster)
        registered = pd.DataFrame(members)[fields]
        audited = pd.read_csv(V5_RESULTS / "audit_flights.csv").query("historic_performance and six_axis_candidate")[fields]
        for table in (registered, audited):
            pd.testing.assert_frame_equal(fixed, table.sort_values("flight_id").reset_index(drop=True))
        if fixed.flight_date.value_counts().to_dict() != {"2026-09-08": 6, "2026-09-19": 22}:
            raise ValueError("invalid historical date population")
    return Scope(name, part, root, members, digest if name == HISTORICAL else "", permission)
