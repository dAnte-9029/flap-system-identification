"""Paired late roll corrections, including movement strata and the incremental lookup cost."""
from time import perf_counter
from hold_model import HeldCommandMemory
from v16 import *


def main():
    batch, frame = data('dev')
    rows = np.load(PRED / 'hold_retrieval.npz')['rows']
    roster = frame.iloc[rows].reset_index(drop=True)
    y = batch['y'][rows, 26:]
    kinds, _, _ = strata(roster, batch['y'][rows, 25:26], y)
    records = []
    for seed in SEEDS:
        base = np.load(PRED / f'hold_base_{seed}.npy', mmap_mode='r')[:, :, 5]
        pred = np.load(PRED / f'hold_corrected_p_{seed}.npy', mmap_mode='r')
        e, change = y[:, :, 5] - base, pred - base
        for (date, flight, kind), ii in roster.assign(kind=kinds).groupby(['date','flight','kind']).indices.items():
            for lo, hi in [(10,25),(25,50)]:
                target, delta = e[ii, lo:hi].ravel(), change[ii, lo:hi].ravel()
                records.append((seed,date,flight,kind,lo+1,hi,len(ii),delta@target,delta@delta,target@target))
    fields = 'seed date flight kind first last n dot delta_sse base_sse'.split()
    pd.DataFrame(records,columns=fields).to_csv(OUT / 'hold_correction.csv.gz', index=False)
    bank = HeldCommandMemory(np.load(HERE / 'weights/hold_library.npz'))
    elapsed = []
    for j in rows[:201]:
        tick = perf_counter()
        bank.retrieve(batch['y'][j:j+1,:26], batch['u'][j:j+1,:26], batch['u'][j:j+1,26], batch['phase'][j:j+1,25])
        elapsed.append((perf_counter()-tick)*1000)
    print('single CPU BLAS thread, 200 warmed single-origin lookups, ms median/p95', np.percentile(elapsed[1:],[50,95]))


if __name__ == '__main__':
    main()
