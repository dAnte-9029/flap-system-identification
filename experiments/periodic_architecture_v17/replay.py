"""Score only new predictions, using V6 projections and the V3 native evaluator."""
import os
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V11 = HERE.parent/"periodic_architecture_v11"
sys.path.append(str(V11))


def fenced():
    from scoped_replay import restrict
    restrict()
    os.environ["V17_FENCED"] = "1"
    os.execv(sys.executable,[sys.executable,"-Bu",str(HERE/"replay.py"),"historical_holdout"])


if __name__=="__main__" and sys.argv[1]=="historical_holdout":
    assert (HERE/"results/development/checks.json").is_file()
    try:
        (HERE.parents[1]/"AGENTS.md").read_bytes()
    except PermissionError:
        assert os.environ.get("V17_FENCED")=="1"
    else:
        assert not os.environ.get("V17_FENCED")
    if not os.environ.get("V17_FENCED"):
        from subprocess import check_call
        check_call([sys.executable,"-c","from freeze import table; table('historical_holdout')"],cwd=HERE)
        fenced()

from freeze import OUT, RESULT, ARCHIVE, MODELS, SEEDS, POPS, np, pd, torch
sys.path.insert(0,str(HERE.parent/"periodic_architecture_v8"))


def projection(pop):
    sys.path.insert(0,str(V11))
    from archive import roster, digest
    from archives import population
    from study import CACHE
    dev = pop == "development"
    if not dev:
        assert os.environ.get("V17_FENCED")=="1"
    flights, _, _ = roster(pop)
    native, official, _ = population(pop)
    record = json.loads((V11/"results"/pop/"inputs.json").read_text())
    assert record["scoped_only"] and record["population"] == pop
    files = { (V11/k).resolve():v for k,v in record["files"].items() }
    source = native.parents[1]/"source"
    projected = [p for p in files if p.parent == source and p.suffix == ".parquet"]
    assert len(projected) == 9
    def verify(path):
        assert path.resolve() == path and digest(path) == files[path], path
    for path in [*projected, native/"windows.parquet", native/"hRAW.npy",native/"hAVG.npy",native/"u.npy"]:
        verify(path)
    ids = pd.read_parquet(native/"windows.parquet")
    assert sorted(ids.flight.unique()) == flights and ids.window.nunique() == len(ids) == (2851 if dev else 3382)
    pd.testing.assert_frame_equal(ids,pd.read_parquet(official/"windows.parquet"))
    if dev:
        pd.testing.assert_frame_equal(ids,pd.read_parquet(CACHE/"validation/windows.parquet"))
    for trace in ids.trace.unique():
        verify(native/f"{trace}.npz")
    periods = (official if dev else HERE.parent/"periodic_architecture_v6/results"/pop)/"periods.parquet"
    return native, ids, periods


def infer(pop, native, rows):
    from model_data import ExplicitPredictor
    from build_data import sha
    dest = OUT/pop/"predictions"
    dest.mkdir(parents=True,exist_ok=True)
    raw,avg,u = [np.load(native/(name+".npy"),mmap_mode="r") for name in ("hRAW","hAVG","u")]
    assert u.shape == (len(raw),100,4)
    receipts = []
    for r in rows.itertuples():
        file = HERE.parents[1]/r.weight
        assert sha(file)==r.weight_sha256
        device = next(i for i in range(2) if str(torch.cuda.get_device_properties(i).uuid)==r.device_uuid)
        torch.cuda.set_device(device)
        state = torch.load(file,map_location="cpu",weights_only=True)["state"]
        net = ExplicitPredictor(r.architecture,state["mean"],state["scale"])
        net.load_state_dict(state)
        net.to(device).eval()
        hist = avg if r.configuration=="C3" else raw
        origin = (raw if r.configuration=="C1" else avg)[:,-1,:6]
        output = dest/(r.id+".npy")
        marker = output.with_suffix(".json")
        if marker.exists():
            assert json.loads(marker.read_text()) == [r.weight_sha256,sha(output)]
        else:
            with torch.inference_mode():
                y = np.concatenate([net(*(torch.tensor(x[i:i+256],device=device) for x in
                                        (hist,u,origin))).cpu().numpy() for i in range(0,len(raw),256)])
            assert y.shape==(len(raw),101,6) and np.isfinite(y).all()
            np.testing.assert_allclose(y[:,0],origin,atol=2e-6)
            np.save(output,y)
            marker.write_text(json.dumps([r.weight_sha256,sha(output)]))
        receipts.append([r.id,*json.loads(marker.read_text())])
    pd.DataFrame(receipts,columns=["id","weight_sha256","prediction_sha256"]).to_csv(RESULT/pop/"predictions.csv",index=False)
    return dest


def replay(pop):
    sys.path.insert(0,str(HERE.parent/"periodic_architecture_v3"))
    import evaluate
    dest = RESULT/pop
    dest.mkdir(exist_ok=True)
    native,ids,periods = projection(pop)
    matrix = pd.read_csv(RESULT/"matrix_180.csv")
    rows = matrix.query("train_steps==75")
    assert len(rows)==45
    predictions = infer(pop,native,rows)
    evaluate.MEASURES = [("full",0.,2.)]
    evaluate.evaluate("C",144,member_pairs=[(m,s,75) for m in MODELS for s in SEEDS],
        prediction_file=lambda stage,epoch,m,a,s,n: predictions/f"{m}_{a}_{s}_n{n}.npy",
        destination=dest, native_dir=native, period_file=periods,compare_phase_ii_best=False)
    def support(path):
        return pd.read_csv(path).query("variant=='moving' and scope=='full' and horizon==2").sort_values("flight").reset_index(drop=True)
    new = support(dest/"support.csv")
    pd.testing.assert_frame_equal(new,support(ARCHIVE/pop/"supplement/support.csv"))
    assert new.windows_v.sum()==new.windows_w.sum()==len(ids)
    new.to_csv(dest/"support.csv",index=False)
    path = dest/"flight_mse.parquet"
    retain_moving(path)


def retain_moving(path):
    frame = pd.read_parquet(path).query("variant=='moving'")
    frame.to_parquet(path,index=False)
    receipt = path.parent/"verification.json"
    check = json.loads(receipt.read_text())
    check["before_variant_filter"] = check["rows"]
    check["rows"] = len(frame)
    receipt.write_text(json.dumps(check,indent=2)+"\n")


if __name__=="__main__":
    assert sys.argv[1] in POPS
    replay(sys.argv[1])
