# Training

Fit learned parameters, normalization and train-derived statistics on the authorized training split. Validation may guide selection. Keep sealed data out of both. Preserve log, segment, time-gap and sample boundaries in training windows.

Implement the requested targets, losses, horizons and architecture. Identify each use of measured state after initialization. Keep teacher-forced and free-running metrics separate.

Use the agreed budget and seeds. For a training launch, look for a completed optimizer step and a finite loss. Report a queued or initializing job as such. Claim parameter changes only when verified. On resume, check that the checkpoint and step match the intended run and account for the budget already spent.

Keep the config, split and checkpoint references needed to reproduce the run. Use focused checks and avoid unrequested sweeps or repeated runs.
