"""Run the manifest checkpoints with the frozen historical inference and scoring algorithms."""
import json

import numpy as np
import pandas as pd
import torch

from scope import V5_RESULTS, VALIDATION, sha
from frozen import V3
from construct import source
from learner import ExplicitPredictor

evaluate = source("native_evaluation", V3 / "evaluate.py").evaluate


def predict(scope, native, result, predictions):
    manifest = V5_RESULTS / "frozen_models.csv"
    lock = json.loads((V5_RESULTS / "model_lock.json").read_text())
    members = pd.read_csv(manifest)
    if sha(manifest) != lock["manifest_sha256"] or len(members) != members.sha256.nunique() or len(members) != 105:
        raise ValueError("frozen checkpoint manifest differs")
    raw, avg, control = [np.load(native / (key+".npy"), mmap_mode="r") for key in ("hRAW","hAVG","u")]
    inputs = {"RAW": raw, "AVG": avg,
              "AVG+Zero": np.concatenate((avg, np.zeros_like(avg[:, :, :6])), -1),
              "AVG+Residual": np.concatenate((avg, raw[:, :, :6] - avg[:, :, :6]), -1)}
    predictions.mkdir()
    records = []
    for member in members.itertuples():
        checkpoint = V5_RESULTS.parents[2] / member.weight
        if sha(checkpoint) != member.sha256:
            raise ValueError(f"weight changed for {member.id}")
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state"]
        for key in ("mean", "scale"):
            np.testing.assert_array_equal(state[key].numpy(), json.loads(getattr(member, key)))
        device = torch.device("cuda", member.device)
        if str(torch.cuda.get_device_properties(device).uuid) != member.uuid:
            raise ValueError(f"physical inference GPU changed for {member.id}")
        torch.cuda.set_device(device)
        net = ExplicitPredictor(member.model, state["mean"], state["scale"])
        net.load_state_dict(state)
        net.to(device).eval()
        h = inputs[member.history]
        initial = inputs[member.initial][:, -1, :6]
        chunks = []
        with torch.inference_mode():
            for offset in range(0, len(h), 256):
                selection = slice(offset, offset + 256)
                x, u, y0 = [torch.tensor(a[selection], device=device) for a in (h, control, initial)]
                chunks.append(net(x, u, y0).cpu().numpy())
        pred = np.concatenate(chunks)
        if pred.shape != (len(h), 101, 6) or not np.isfinite(pred).all():
            raise ValueError(f"invalid prediction from {member.id}")
        np.testing.assert_allclose(pred[:, 0], initial, atol=2e-6)
        path = predictions / (member.id + ".npy")
        np.save(path, pred)
        digest = sha(path)
        if scope.name == VALIDATION and digest != member.validation_prediction_sha256:
            raise ValueError(f"validation replay mismatch for {member.id}")
        records.append(dict(id=member.id, weight_sha256=member.sha256, prediction_sha256=digest))
    pd.DataFrame(records).to_csv(result / "predictions.csv", index=False)

    def prediction_file(stage, epoch, model, arm, seed, steps):
        return predictions / f"{model}_{arm}_{seed}_n{steps}.npy"

    for family in ("C", "D"):
        chosen = members.loc[members.arm.str.startswith(family), ["model","seed","train_steps"]]
        pairs = list(chosen.drop_duplicates().itertuples(index=False, name=None))
        evaluate(family, 144, member_pairs=pairs, native_dir=native, period_file=result/"periods.parquet",
                 prediction_file=prediction_file, destination=result/family, compare_phase_ii_best=False)
