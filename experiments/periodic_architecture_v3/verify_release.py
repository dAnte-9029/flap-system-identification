"""Independently reconstruct the principal contrasts from flight tables and check the release."""
import json
import subprocess
import numpy as np
import pandas as pd
import torch
from model_data import ExplicitPredictor, features, stats
from study import OUT, ROOT, V2, OLD, HERE, CACHE, MAPPING, MODELS, SEEDS, jobs, reused, snapshot, dump
from build_data import sha


def check_common_support(c, d):
    cols = ["flight", "scope", "start", "horizon", "windows_v", "windows_w", "points_v", "points_w"]
    def support(stage):
        df = pd.read_csv(stage/"support.csv").query("variant == 'moving'")
        return df[cols].sort_values(cols[:4]).reset_index(drop=True)
    pd.testing.assert_frame_equal(support(c), support(d))


def frozen_prefix(path, model, arm):
    weights = torch.load(path, map_location="cpu", weights_only=True)["state"]
    mean, scale = stats(arm)
    np.testing.assert_array_equal(weights["mean"].numpy(), mean)
    np.testing.assert_array_equal(weights["scale"].numpy(), scale)
    net = ExplicitPredictor(model, weights["mean"], weights["scale"])
    net.load_state_dict(weights)
    net.eval()
    h, initial = features("validation", arm)
    u = np.load(CACHE/"validation/u.npy", mmap_mode="r")
    sample = np.linspace(0, len(h)-1, 7, dtype=int)
    history, start, controls = [torch.from_numpy(x[sample]) for x in (h, initial, u)]
    with torch.inference_mode():
        full = net(history, controls, start)
        max_error = 0.
        for n in (10, 25, 50):
            truncated = net(history, controls[:, :n], start)
            error = (truncated-full[:, :n+1]).abs().max().item()
            torch.testing.assert_close(truncated, full[:, :n+1], atol=2e-6, rtol=1e-6)
            max_error = max(max_error, error)
    return max_error


def verify_contrasts(folder, contrast, reference, contender):
    df = pd.read_parquet(folder/"flight_mse.parquet").query("variant=='moving' and scope=='full' and horizon==2")
    primary = pd.read_csv(folder/"primary_vD.csv")
    flights = sorted(df.flight.unique())
    draws = np.random.default_rng(17).multinomial(len(flights), np.repeat(1/len(flights), len(flights)), 2000)
    weights = np.concatenate([np.ones((1,len(flights))),draws]) / len(flights)
    arrays = {}
    for (model,steps), group in df[df.path==reference].groupby(["model","train_steps"]):
        by_seed = []
        for seed in SEEDS:
            paths = df[(df.model==model) & (df.train_steps==steps) & (df.seed==seed)].pivot(index="flight",columns="path",values="vD").loc[flights]
            gain = np.sqrt(weights @ paths[reference].to_numpy()) - np.sqrt(weights @ paths[contender].to_numpy())
            by_seed.append(gain)
        arrays[(model,steps)] = np.stack(by_seed)
    def compare(which, model, steps, ref, values):
        row = primary[(primary.kind==which)&(primary.name==contrast)&(primary.model==model)&(primary.train_steps==steps)&(primary.reference_steps==ref)].iloc[0]
        point = values.mean(0)
        expected = [point[0], *np.quantile(point[1:],[.025,.975]), *values[:,0]]
        np.testing.assert_allclose(row[["value","lo","hi","seed_17","seed_29","seed_43"]].to_numpy(float),expected,rtol=1e-10,atol=1e-12)
    for (model,steps), values in arrays.items():
        compare("paired_gain",model,steps,0,values)
        if model=="tcn":
            compare("architecture_difference","TCN_minus_GRU",steps,0,values-arrays["gru",steps])
        for shorter in (25,50):
            if shorter>=steps: continue
            change=values-arrays[model,shorter]
            compare("horizon_interaction",model,steps,shorter,change)
            if model=="tcn":
                compare("three_way_interaction","TCN_minus_GRU",steps,shorter,change-(arrays["gru",steps]-arrays["gru",shorter]))
    return len(arrays)


def main():
    torch.set_num_threads(1)
    inputs = pd.read_csv(OUT/"input_hashes.csv")
    for record in inputs.itertuples():
        path = HERE / record.path
        assert sha(path) == record.sha256, path
    runs = pd.read_csv(OUT/"runs.csv")
    assert len(jobs("C"))==36 and len(jobs("D"))==12 and len(reused())==18
    end = {s:json.loads((OUT/f"{s}_done.json").read_text())["epoch"] for s in ("C","D")}
    checks=0
    prefix_records=[]
    for stage,final in end.items():
        members = jobs(stage) + (reused() if stage=="C" else [])
        for epoch in sorted({144,final}):
            folder=OUT/f"{stage}_{epoch}"
            files=pd.read_csv(OUT/f"{stage}_{epoch}_artifacts.csv")
            assert len(files)==len(members)
            for model,arm,seed,steps in members:
                row=files[(files.model==model)&(files.arm==arm)&(files.seed==seed)&(files.train_steps==steps)].iloc[0]
                assert sha(snapshot(model,arm,seed,steps,epoch))==row.weight_sha256
                prefix_records.append(dict(stage=stage,budget=epoch,model=model,arm=arm,seed=seed,train_steps=steps,
                    max_prefix_error=frozen_prefix(snapshot(model,arm,seed,steps,epoch), model, arm)))
            group=runs[(runs.stage==stage)&(runs.budget_epoch==epoch)]
            assert len(group)==len(members) and group.updates.eq(epoch*41).all()
            if epoch==final: assert group.plateau.all()
            if stage=="C":
                for name,a,b in [("C2_over_C3","C3","C2"),("C1_over_C3","C3","C1_avg"),("C1_over_C2","C2","C1_avg")]:
                    checks+=verify_contrasts(folder,name,a,b)
            else:checks+=verify_contrasts(folder,"D2_over_D1","D1","D2")
    check_common_support(OUT/f"C_{end['C']}",OUT/f"D_{end['D']}")
    # The frozen validation timing table is an additional read-only input to the fixed-period sensitivity runs.
    path=V2/"results/validation_history_support.parquet"
    expected=subprocess.check_output(["git","rev-parse","bdbb9a29be70:"+str(path.relative_to(ROOT))],cwd=ROOT,text=True).strip()
    current=subprocess.check_output(["git","hash-object",str(path)],cwd=ROOT,text=True).strip()
    assert current==expected and sha(path)==sha(OLD/"results/validation_history_support.parquet")
    pd.DataFrame(prefix_records).to_csv(OUT/"frozen_prefix.csv",index=False)
    dump(OUT/"release_checks.json",dict(new_training=48,reused=18,common_epoch=144,final_epoch=end,
         independent_primary_model_horizon_contrasts=checks,identical_native_support=True,verified_input_hashes=len(inputs),
         validation_timing_table=str(path.relative_to(ROOT)),validation_timing_sha256=sha(path),
         archived_weight_files=len(pd.read_csv(OUT/"weights_sha256.csv")),seed_order=SEEDS,
         frozen_prefix_max_error=max(row["max_prefix_error"] for row in prefix_records)))
if __name__=="__main__":
    main()
