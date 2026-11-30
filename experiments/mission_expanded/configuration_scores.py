"""Flight-level clock scores by configuration, and integration of measured velocities."""
from data import load, rows
from paths import OUT, np, pd
from support import HORIZONS, rotate


def main():
    roster = rows()
    flights = roster[['flight', 'config']].drop_duplicates()
    clocks = pd.read_csv(OUT / 'clock_scores.csv.gz').merge(
        flights, on='flight', validate='many_to_one'
    )
    new = clocks.loc[(clocks.split == 'dev') & (clocks.date != '2026-09-07')]
    groups = ['mode', 'config', 'clock']
    metrics = ['hz_rmse', 'mean_hz_rmse', 'span_hz_rmse', 'phase1_deg', 'phase2_deg',
               'end1_deg', 'end2_deg']
    per_day = new.groupby(groups + ['date'])[metrics].mean()
    scores = per_day.groupby(groups).mean()
    scores['dates'] = new.groupby(groups).date.nunique()
    scores['flights'] = new.groupby(groups).flight.nunique()
    scores.to_csv(OUT / 'clock_configurations.csv')

    out = []
    for flight, group in roster.loc[roster.split == 'dev'].groupby('flight'):
        b, r = load(group)
        ned = rotate(b['y'][:, 26:, 2:5], -b['psi'])
        offset_error = (0.02 * ned).cumsum(axis=1) - b['pos']
        for (date, mode), ix in r.groupby(['date', 'mode']).indices.items():
            for horizon, sl in HORIZONS.items():
                sq_error = np.square(offset_error[ix, sl], dtype=np.float64).sum(axis=-1)
                out.append(dict(flight=flight, date=date, mode=mode, n=len(ix), horizon=horizon,
                                rmse_m=np.sqrt(sq_error.mean())))
    pd.DataFrame(out).to_csv(OUT / 'measured_velocity_integration.csv', index=False)


if __name__ == '__main__':
    main()
