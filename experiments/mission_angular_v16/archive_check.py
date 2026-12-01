"""Verify held-command deployment from the saved bank and archive the diagnostic clocks."""
from hold_model import HeldCommandMemory
from phase_intervention import realign
from v16 import *


@torch.inference_mode()
def main():
    fit.gpu()
    batch, roster = data('dev')
    ids = np.flatnonzero(roster.scope == 'new_mission')
    archive = np.load(PRED / 'hold_retrieval.npz')
    np.testing.assert_array_equal(ids, archive['rows'])
    bank = np.load(HERE / 'weights/hold_library.npz')
    model = HeldCommandMemory(bank)
    b = {k: v[ids] for k, v in batch.items()}
    inputs = (b['y'][:, :26], b['u'][:, :26], b['u'][:, 26], b['phase'][:, 25])
    for seed in SEEDS:
        base = np.load(PRED / f'hold_base_{seed}.npy')
        pred = model.apply(base, *inputs)
        np.testing.assert_array_equal(pred[:, :10], base[:, :10])
        np.testing.assert_array_equal(pred[:, :, [0,1,2,3,4,6,7]], base[:, :, [0,1,2,3,4,6,7]])
        np.testing.assert_allclose(pred[:, 10:, 5], base[:, 10:, 5] + archive['correction'][:, 10:], atol=1e-6)
        np.save(PRED / f'hold_corrected_p_{seed}.npy', pred[:, :, 5])
    args = fit.input_args(b)
    net = original(AB_PHASE, 17)
    truth = realign(roster.iloc[ids].reset_index(drop=True))
    np.savez_compressed(PRED / 'phase_inputs.npz', rows=ids, t_us=roster.iloc[ids].t_us.to_numpy(),
                        measured=truth, native=net.angles(args[2],args[3]).cpu().numpy(),
                        constant=net.angles(args[2],args[3],hold=True).cpu().numpy())
    print(f'{len(ids)} development origins, {len(bank["rows"])} donors, all three seeds reproduced')


if __name__ == '__main__':
    main()
