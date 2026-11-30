from archives import HERE
import pandas as pd

for pop in ("development","historical_holdout"):
    condition=pd.read_csv(HERE/"conditional.csv").query("population==@pop and axis=='q' and model=='transformer-tcn' and stat in ['within_flight_spearman','high-low']")
    condition[["feature","stat","flights","estimate","lower","upper"]].to_latex(HERE/(pop+"_conditions.tex"),index=False,escape=True,float_format="%.4f")
    d=pd.read_csv(HERE/"state_effects.csv").query("population==@pop and axis=='q' and model in ['tcn','transformer'] and arm=='C1'")
    d[["model","contrast","estimate","lower","upper"]].to_latex(HERE/(pop+"_recurrence.tex"),index=False,escape=True,float_format="%.4f")
