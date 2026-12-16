"""Policy interfaces receive no evaluator identity, unused observations or outcome."""
import numpy as np
from e31_eval import kernel
from e33_plan import plan, best
from e36_data import archive, banks, lock, GOALS, E33, MODES, same

TASKS = ("A", "R")


def preselect(n, ref, goals, bank, task):
    end = n.copy()
    if task == "R":
        end[:, 0] -= ref[(np.arange(27) >= 18).astype(int), 0]
    error = np.column_stack([bank[task], bank["roll"]])
    return plan(end, (bank["p"], error), goals)[0][0]


def feedback(end, expected, goals, bank, task, observed, prior=False):
    # Nine leaves in the committed prefix. One released yaw/roll pair.
    p = bank["p"] if prior else kernel(bank, observed - expected)
    yaw = end[:, 0, None] - expected[0] + bank["R"]
    if task == "A":
        yaw = observed[0] + yaw
    roll = abs(end[:, 1, None] + bank["roll"]) / 10

    def cost(target):
        return np.maximum(abs(yaw - target[:, None, None]) / 2, roll)

    lo, hi = np.sort(goals, axis=1).T
    z = np.maximum(cost(lo)[:, :, None], cost(hi)[:, None]).reshape(len(lo), 81, -1)
    win = best((z <= 1) @ p, z @ p)
    pair = np.column_stack((win // 9, win % 9))
    return np.where((goals[:, 0] > goals[:, 1])[:, None], pair[:, ::-1], pair)


def choose(n, ref, day, models, goals):
    return {
        task: np.stack(
            [
                preselect(end, r, goals, models[d], task)
                for end, r, d in zip(n, ref, day)
            ]
        )
        for task in TASKS
    }


def release(n, ref, day, models, initial, obs, goals, check_prior=False):
    # Group centers by committed action before indexing observations.
    result = {}
    for task in TASKS:
        pairs = initial[task]
        out = np.empty((len(n), 3, len(goals), 2), int)
        for i, d in enumerate(day):
            prefix = pairs[i, :, 0] // 9
            same(prefix, pairs[i, :, 1] // 9)
            for a in np.unique(prefix):
                mask = prefix == a
                g = int(a == 2)
                args = (
                    n[i, 9 * a : 9 * a + 9].copy(),
                    ref[i, g].copy(),
                    goals[mask],
                    models[d],
                    task,
                )
                if check_prior and task == "R":
                    same(9 * a + feedback(*args, None, prior=True), pairs[i, mask])
                for s in range(3):
                    observed = obs[i, s, g].copy()
                    out[i, s, mask] = 9 * a + feedback(*args, observed)
        same(out // 9, np.broadcast_to(pairs[:, None] // 9, out.shape))
        result[task] = out
    return result


def main():
    data = archive("forecast")
    day = data["day"]
    models = banks()
    initial = choose(data["n"], data["ref"], day, models, GOALS)
    with np.load(E33 / "plans.npz") as old:
        same(initial["A"], old["pairs"][:, 0])
    lock("initial", origin=data["origin"], **initial)
    visible = archive("visible")
    results = {}
    for mode in MODES:
        choices = release(
            data["n"], data["ref"], day, models, initial, visible[mode], GOALS, True
        )
        for task in TASKS:
            results[mode + task] = choices[task]
    lock("feedback", origin=data["origin"], **results)
    print("Frozen selections", initial["A"].shape, results["offsetR"].shape)


if __name__ == "__main__":
    main()
