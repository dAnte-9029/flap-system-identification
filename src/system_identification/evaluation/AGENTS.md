# Evaluation

Evaluate an identified checkpoint on an explicit split. Keep sealed data out of tuning, normalization, example selection and reporting decisions.

Specify how states and controls enter the rollout. A model can propagate its own state under recorded controls. Call it closed-loop only when a controller recomputes commands from feedback. Identify teacher forcing, oracle inputs and changed-control probes separately.

Preserve per-flight and aggregate metrics, sample identity and metric definitions. For paired comparisons, align flight, segment and origin time and report coverage differences. Trajectory error alone cannot establish control-response accuracy. A simulated intervention describes the model's response. Claims about the aircraft require independent evidence.

Keep diagnostics focused on the requested question. Change the evaluation design when requested and make any break in comparability explicit.
