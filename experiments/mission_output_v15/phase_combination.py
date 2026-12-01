"""Reuse the matched V11 trainer for the missing Mission arms on physical GPU0."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mission_history_v13"))
from train_history import HistoryModel, Predictor, fit
from archive import predict
from metrics import array, roster

COMBINED = "HistorySkipPhase"


def data(split):
    frame = roster(split)
    batch = {key: array(f"{split}_{key}").copy() for key in ("y", "u", "head", "phase", "pos", "psi")}
    origin = batch["phase"]
    batch["phase"] = np.broadcast_to(origin[:, None], (len(frame), 26, 2)).copy()
    batch["extra"] = np.empty((len(frame), 0), dtype="f4")
    return batch, frame


def combined_model(net=None):
    return Predictor(HistoryModel("full") if net is None else net, "P2")


def train_arms(arms):
    """Run the shared V11 trainer with local checkpoint and network dispatch."""
    fit.gpu()
    original_checkpoint = fit.checkpoint
    original_network = fit.network
    original_predictor = fit.Predictor
    fit.HOME_DIR = HERE
    fit.RESULT = HERE / "training_eval"
    for directory in ("logs", "weights", "training_eval", "predictions"):
        (HERE / directory).mkdir(exist_ok=True)
    fit.checkpoint = lambda name, seed, step: (
        HERE / "weights" / f"{name}_{seed}_{step}.pt"
        if name in arms else original_checkpoint(name, seed, step)
    )
    fit.network = lambda name: arms[name][0]() if name in arms else original_network(name)
    fit.Predictor = lambda net, name: original_predictor(net, arms[name][1] if name in arms else name)

    train, training_rows = data("train")
    dev, development_rows = data("dev")
    args = fit.input_args(dev)
    for name in arms:
        for seed in fit.SEEDS:
            for end in (4800, 8000):
                if not fit.checkpoint(name, seed, end).exists():
                    fit.fit(name, seed, end, train, training_rows, dev, development_rows, args)
            path = fit.checkpoint(name, seed, 8000)
            ck = torch.load(path, map_location="cpu", weights_only=False)
            p2 = torch.load(original_checkpoint("P2", seed, 8000), map_location="cpu", weights_only=False)
            assert ck["sample_sha"] == p2["sample_sha"]
            assert ck["stats"] == p2["stats"] and ck["clock"] == p2["clock"]
            assert ck["step"] == 8000 and all(int(state["step"]) == 8000 for state in ck["optimizer"]["state"].values())
            model = fit.Predictor(fit.network(name), name).cuda().eval()
            model.net.load_state_dict(ck["network"])
            pred = predict(model, dev)
            assert np.isfinite(pred).all()
            np.save(HERE / "predictions" / f"{name}_{seed}.npy", pred)
            pd.DataFrame(ck["logs"]).to_csv(HERE / "logs" / f"{name}_{seed}.csv", index=False)


if __name__ == "__main__":
    train_arms({COMBINED: (lambda: HistoryModel("full"), "P2")})
