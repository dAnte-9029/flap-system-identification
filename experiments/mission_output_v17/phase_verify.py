"""Check the label-free deployment entry point, prefix causality, and frozen metrics."""
from phase_task import *


def main():
    fit.gpu()
    b, r, rows = dataset("dev")
    unit = np.arange(min(128, len(r)))
    for seed in SEEDS:
        model = original(AB_PHASE, seed)
        state = np.load(ROOT/"weights"/f"h1_dev{seed}.npz")
        saved = np.load(ROOT/"predictions"/f"h1_dev{seed}.npz")
        np.testing.assert_array_equal(rows, saved["rows"])
        args = fit.input_args({k: v[unit] for k,v in b.items()})
        phase = torch.tensor(b["phase"][unit, :26], device=args[0].device)
        native = model.angles(args[2],phase[:,-1]).float()
        for variant in ("C0","C1","C2","C3"):
            original_pred, phi = calibrated_forecast(model,state,variant,*args[:3],phase)
            if variant=="C0":
                np.testing.assert_allclose(original_pred.cpu().numpy(),archived(AB_PHASE,seed)[rows[unit]],atol=1.5e-5)
            else:
                np.testing.assert_allclose((phi-native).cpu().numpy(),saved[variant][unit],atol=5e-6)
            for k in (1,10,25,49):
                changed=args[2].clone()
                changed[:,26+k:]+=2
                pred,angle=calibrated_forecast(model,state,variant,args[0],args[1],changed,phase)
                torch.testing.assert_close(pred[:,:k],original_pred[:,:k],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(angle[:,:k],phi[:,:k],atol=1e-5,rtol=1e-5)
    print("3 seeds x 4 objectives x 4 control-prefix perturbations; archived shifts and original V2 reproduced")


if __name__=="__main__": main()
