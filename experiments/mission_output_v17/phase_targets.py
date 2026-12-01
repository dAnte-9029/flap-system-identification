"""Align the issue-time candidate tracks to every V17 promotion metric."""
from phase_task import ROOT
import pandas as pd


def main():
    df=pd.read_csv(ROOT/"results/h1s_dates.csv.gz").query("name=='dev'")
    keys=["seed","date","variant"]
    values=[]
    for horizon,col,metric in [
        ("wave","v_vec","wave_v_vec"),("wave","w_vec","wave_w_vec"),("wave","p","wave_p"),
        ("wave","q","wave_q"),("220–500","p","mid_p"),("520–1000","p","late_p"),
        ("20–100","w_vec","near_w_vec"),("1000","w_vec","endpoint_w_vec")]:
        values.append(df[df.horizon==horizon].set_index(keys)[col].rename(metric))
    d=pd.read_csv(ROOT/"results/h1_integrals.csv.gz").query("name in ['C0','S1','S2'] and horizon=='wave'").copy()
    d["variant"]=d.name.replace({"C0":"S0"})
    values.append(d.groupby(keys).position.mean().rename("wave_position"))
    table=pd.concat(values,axis=1)
    table.to_csv(ROOT/"results/h1s_targets_dates_seeds.csv",float_format="%.9g")
    print(table.groupby("variant").mean().round(6).to_string())
    baseline=table.xs("S0",level="variant")
    delta=table.xs("S2",level="variant")-baseline
    print("negative seed-date deltas",delta.lt(0).sum().to_dict())


if __name__=="__main__": main()
