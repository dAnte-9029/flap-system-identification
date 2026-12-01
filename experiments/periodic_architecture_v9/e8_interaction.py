"""Direct architecture-by-supervision interactions on the same flights and seeds."""
from e8_stats import OUT,POPS,bootstrap
import pandas as pd

for pop in POPS:
    data=pd.read_parquet(OUT/f"{pop}_flight_seed_axis.parquet")
    own=data.query("end==train_steps and measure in ['native_autonomous','native_local','native_auto_minus_local','moving_autonomous','moving_local','common_avg_autonomous','common_avg_local']").groupby(["model","arm","measure","axis","train_steps"]).value.mean()
    own.to_csv(OUT/f"{pop}_own_horizon.csv")
    frame=data.query("end==100 and arm in ['C1','C2','C3'] and measure in ['native_local','native_auto_minus_local','history_direct_mass','history_full_mass','history_full_suffix95','kick_0','kick_25']")
    keys=["seed","flight","arm","axis","end","measure","train_steps"]
    wide=frame.pivot(index=keys,columns="model",values="value")
    assert wide.notna().all().all()
    diff=(wide.tcn-wide.gru).rename("value").reset_index().assign(model="TCN minus GRU")
    result=bootstrap(diff)
    result.to_csv(OUT/f"{pop}_architecture_interaction.csv",index=False)
    print(pop,len(result),"paired TCN-minus-GRU interaction rows")
