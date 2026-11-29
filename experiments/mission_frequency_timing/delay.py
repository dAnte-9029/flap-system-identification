"""Train-only profile of the positive single-delay model on the v4 rollout objective."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter


def input_at(tape, delay):
    return tape[:, 25-delay:75-delay, 1]


def delay_profile(tape, frequency, groups):
    weight = np.empty(len(tape))
    for _, ix in groups:
        weight[ix] = np.sqrt(len(tape) / (len(groups) * len(ix)))
    target = frequency[:, 26:]
    origin = frequency[:, 25:26]
    horizon = np.arange(1, target.shape[1] + 1)
    rows = []
    for delay in range(26):
        thrust = input_at(tape, delay)

        def fit(p):
            # Profile the two linear coefficients after rolling out f0 and filtering T.
            free = p ** horizon
            intercept = np.broadcast_to(1 - free, target.shape) * weight[:, None]
            input_column = lfilter([1-p], [1, -p], thrust, axis=1) * weight[:, None]
            response = (target - origin * free) * weight[:, None]
            energy = np.sum(intercept ** 2)
            cross = np.sum(input_column * intercept) / energy
            orthogonal = input_column - cross * intercept
            gain = max(0., np.sum(orthogonal * response) / np.sum(orthogonal ** 2))
            bias = np.sum(intercept * response) / energy - cross * gain
            mse = np.mean((response - intercept * bias - input_column * gain) ** 2)
            return dict(delay=delay, p=float(p), bias=bias, gain=gain, train_mse=mse)

        optimum = minimize_scalar(lambda p: fit(p)['train_mse'], bounds=(0, .999),
                                  method='bounded', options={'xatol': 1e-7})
        assert optimum.success
        rows.append(min([fit(0), fit(optimum.x), fit(.999)], key=lambda r: r['train_mse']))
    chosen = min(rows, key=lambda r: r['train_mse'])
    assert chosen['gain'] > 0
    return chosen, rows


def predict_delay(model, tape, origin):
    p = model['p']
    steady = model['bias'] + model['gain'] * input_at(tape, model['delay'])
    return origin[:, None] * p ** np.arange(1, 51) + lfilter([1-p], [1, -p], steady, axis=1)


def step_curves(models, dt):
    rows = []
    for name, p, gain, delays, predictor in models:
        for amplitude in (.0234, .0436):
            k = np.arange(51)
            curve = amplitude * sum(g * (1-p**np.maximum(k-d, 0)) for g, d in zip(gain, delays))
            tape = np.full((1, 76, 2), .68)
            base = predictor(tape)
            tape[:, 25:, 1] += amplitude
            np.testing.assert_allclose(curve[1:], (predictor(tape)-base)[0], atol=1e-12)
            for step, value in enumerate(curve):
                rows.append(dict(model=name, amplitude=amplitude, t_s=step*dt,
                                 delta_hz=value, steady_hz=sum(gain)*amplitude))
    return rows
