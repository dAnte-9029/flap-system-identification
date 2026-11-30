"""Record the preregistered inputs and implementation; refuse a changed existing freeze."""
from frozen import *
from registered_claims import claims


def main():
    csv=OUT/"registered_comparisons.csv"
    declarations=claims().to_csv(index=False).encode()
    if csv.exists() and csv.read_bytes()!=declarations:raise ValueError("claim registry is already frozen")
    if not csv.exists():csv.write_bytes(declarations)
    files=[*HERE.glob("*.py"),HERE/"protocol_zh.md",HERE/"research.yaml",HERE/"independence_zh.md",HERE/"evidence_zh.md",
           OUT/"model_lock.json",OUT/"frozen_models.csv",csv,OUT/"audit_status.json",
           ROOT/"configs/data/velocity_rate_dataset_registry.yaml",ROOT/"configs/data/velocity_rate_multistep_v1.yaml",
           ROOT/"dataset/velocity_rate_multistep_v1/dataset_manifest.json",ROOT/"dataset/velocity_rate_multistep_v1/split_manifest.json",
           ROOT/"dataset/velocity_rate_multistep_v1/flight_provenance.json",HERE.parent/"history_slow_fast_v1/prepare.py",
           HERE.parent/"controlled_slow_fast_v1/controls.py",HERE.parent/"controlled_slow_fast_v1/backbones.py",
           *[V1/f for f in ("common.py","prepare.py","model.py","diagnose.py")],
           *[V2/f for f in ("protocol.py","learner.py","score.py","summarize.py")],
           *[V3/f for f in ("study.py","model_data.py","forecast.py","evaluate.py","build_data.py")]]
    content=dict(base=BASE,files={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))})
    path=OUT/"protocol_lock.json"
    if path.exists() and json.loads(path.read_text())!=content:raise ValueError("existing protocol lock differs")
    if not path.exists():dump(path,content)
if __name__=="__main__":main()
