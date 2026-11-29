"""Finish the width sensitivity and join identical-schema result tables."""
from shutil import copyfile

import pandas as pd
import torch

from diagnostics import main as diagnostics
from evaluate import evaluate
from experiment import OUT
from figures import main as figures

if __name__=='__main__':
    torch.set_num_threads(1)
    primary=OUT/'primary'
    if not (primary/'summary.csv').exists():
        evaluate([16],primary)
    sensitivity=OUT/'sensitivity'
    evaluate([8,32],sensitivity)
    for name in ['per_flight.csv','summary.csv','steps.csv','training.csv']:
        pd.concat([pd.read_csv(path/name) for path in [primary,sensitivity]]).to_csv(OUT/name,index=False)
    for name in ['matched_curves.csv.gz','pairs.csv','position_consistency.csv','time_resolved_primary.csv']:
        copyfile(primary/name,OUT/name)
    diagnostics()
    figures()
