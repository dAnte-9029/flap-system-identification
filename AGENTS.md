# Flapping-wing system identification

We model bird-scale flapping flight from logged data for control-relevant prediction. Match the strength of each claim to the evidence.

## Scope and decisions

- Work in the requested branch or worktree. Check the active experiment contract and relevant changes before editing. Preserve uncommitted user work, raw logs, frozen baselines, checkpoints and previous results.
- Follow the requested stage, budget and stopping point. A review, plan or readiness check does not authorize training. Carry an approved experiment through the requested evaluation against the relevant baseline. For a launch-only task, check for an optimizer update and give the run location and status.
- For a fixed design, preserve the requested method, splits, baselines, seeds, budget, metrics and selection rules. Make the coordinated changes to state, model, targets, training and evaluation the approved design needs. If a check fails, diagnose the cause and try another implementation within scope. Never substitute a different experiment or drop a missing member silently. Complete independent work and identify any remaining blocker.

For autonomous hypothesis-driven research, state the competing explanations, their different observable predictions, and the comparison that would distinguish them before choosing the edit scope. Choose the model, state, loss, training, and evaluation changes needed for that comparison. Rank candidate designs by how clearly their outcomes distinguish the explanations. Use a matched small change when it isolates the proposed mechanism. Pursue distinct testable hypotheses and use each round's evidence to design the next, recording a scientific reason when a line ends.

When continuing a Research Autopilot cycle, start with `research-autopilot cycle context`. Resume an existing study or literature snapshot by its ID. At the transition from experiments to literature, record the supported findings, contradicted predictions, open questions and evidence references in the project. Use that handoff to choose the next search and cite it when planning the next experiment.

## Working context

- For affected paths, apply the instructions from the worktree root down to the relevant directory. In each directory, prefer a nonempty `AGENTS.override.md` over `AGENTS.md`. Read only relevant configs, contracts and prior results. Historical plans do not impose new approval steps.
- Use `/home/zn/anaconda3/envs/flap-train-gpu/bin/python` for project Python, tests and training. Report an unavailable environment. Do not silently change interpreters or dependencies.

## Data and physics

- Resolve the requested dataset family and version using the experiment contract. Under `configs/data/`, use `canonical_dataset_registry.yaml` for canonical samples, `velocity_rate_dataset_registry.yaml` for native velocity/rate and `trajectory_dataset_registry.yaml` for trajectory datasets. Some branches contain only part of this tree. Use the declared inputs for self-contained reproductions. Report a missing required registry or artifact. Never silently switch families, versions or partitions.
- Follow the selected manifest's timestamps, sampling, phase and frequency. For canonical ratio-8 data use the registered `mechanical_phase_rad` and `flap_frequency_hz`. For DeLaurier studies resolve the prior via `configs/physics/delaurier_prior_registry.yaml` and the experiment contract. Never silently fall back to an older or superseded prior.
- Preserve whole-flight split assignments, sample identity, timestamp order, segment and gap boundaries. Fit parameters and statistics on train only. Use validation for development and selection. Never open or hash sealed test or reserved data without explicit authorization under the applicable evaluation protocol.
- Respect causal availability at each prediction step. Never inject future measured states or labels into autonomous rollouts. Label such diagnostics as oracle or teacher-forced. State relevant frames, units, signs, moment references and mass/geometry sources. Distinguish whole-aircraft effective wrench from isolated wing loads.

## Evidence and completion

- Run focused executable checks for the changed behavior. For changes to data, physics, training or evaluation, check the affected numerical or timing contract across its consumers. Reuse existing verification. Preserve required integrity checks. Avoid extra ablations, seeds, sweeps, audits, documentation, manifests and repeated hashes unless requested or essential to the claim or artifact identity.
- Compare on matched flights, windows, horizons and input availability unless the design varies them. Disclose missing coverage. Separate predictive fit, physical interpretation, causal control response and closed-loop performance. Improvement on a supervised target alone cannot establish a mechanism.
- Keep the run config, split identity, code revision, relevant seeds, artifact references and metrics needed to reproduce the result. Report what changed, what ran, key measurements and limitations. Stop at the requested deliverable.
