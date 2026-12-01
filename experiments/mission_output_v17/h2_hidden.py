"""Recover final TCN features of the same V2 used to archive each held date."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
V16 = HERE.parent / "mission_angular_v16"
sys.path.insert(0, str(V16))
from v16 import AB_PHASE, data, fit, wrapper


@torch.inference_mode()
def main():
    fit.gpu()
    batch, roster = data("train")
    out = HERE / ".h2cache"
    out.mkdir(exist_ok=True)
    for fold in range(3):
        source = torch.load(V16/"weights"/f"{AB_PHASE}_fold{fold}.pt", map_location="cpu", weights_only=False)
        clock = pd.read_json(V16/"results"/f"clock{fold}.json", typ="series")
        model = wrapper(AB_PHASE, 17, source["stats"], clock)
        model.net.load_state_dict(source["network"])
        snapshots = []
        def save_hidden(module, inputs):
            snapshots.append(inputs[0].detach().cpu().numpy())
        hook = model.net.baseline.base.output.register_forward_pre_hook(save_hidden)
        with np.load(V16/"predictions"/f"{AB_PHASE}_fold{fold}.npz") as archive:
            ids = archive["rows"]
            np.testing.assert_array_equal(ids, np.flatnonzero(roster.fold==fold))
            ref = archive["pred"]
            for offset in range(0, len(ids), 256):
                subset = ids[offset:offset+256]
                args = fit.input_args({k:v[subset] for k,v in batch.items()})
                pred = model(*args).cpu().numpy()
                np.testing.assert_allclose(pred, ref[offset:offset+len(subset)], atol=1.5e-5, rtol=1e-5)
        hook.remove()
        np.save(out/f"hidden{fold}.npy", np.concatenate(snapshots))
        print("fold",fold,"origins",len(ids),flush=True)


if __name__ == "__main__":
    main()
