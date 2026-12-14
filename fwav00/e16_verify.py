"""Independent replay of exported E16 evidence, including native input mutation."""
import json
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from pyulog import ULog

import records
from e16_records import CORE, RATE, SERVO, OUT, frame_and_check, samples


def read(name):
    return pd.read_csv(OUT/(name+".csv"),float_precision="round_trip")


def parquet(name):
    return pd.read_parquet(OUT/(name+".parquet"))


def close(actual, expected):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-9,equal_nan=False)


def check_members(g,links):
    # Streaming queues: admit measured responses only after their endpoint.
    n = 0
    for _,block in g.groupby(["flight","block","sub","mode"]):
        pending,finished = deque(),deque()
        for row in block.itertuples():
            t = row.t
            while pending and pending[0].post<t:
                finished.append(pending.popleft())
            while finished and finished[0].t<t-3400000:
                finished.popleft()
            if links.common.iat[row.row]:
                for h,age in (("N",400000),("O",2400000)):
                    chosen = [j for j in finished if t-age-1000000<=j.t<t-age]
                    assert t-age-1000000>=row.sub and len(chosen)>=5
                    assert max(j.post for j in chosen)<row.earliest_pub
                    assert [j.row for j in chosen]==list(range(links["lo_"+h].iat[row.row],
                                                               links["hi_"+h].iat[row.row]))
                    n+=1
            pending.append(row)
    assert n==2*links.common.sum()


def past(g,first,links,h):
    lo = links["lo_"+h].to_numpy()
    hi = links["hi_"+h].to_numpy()
    v = g.U.to_numpy()-first.qU.to_numpy()
    w = g.Y.to_numpy()-first.mY.to_numpy()
    # Direct per-window moments, no shared prefix sums or future observations.
    data = []
    for start,stop in zip(lo,hi):
        x = v[start:stop]
        y = w[start:stop]
        dx = x-x.mean()
        dy = y-y.mean()
        data.append([x.mean(),y.mean(),np.sqrt(dx@dx/len(x)),np.sqrt(dy@dy/len(x)),
                     (dx@dy)/(dx@dx+len(x)*.0001)])
    return pd.DataFrame(data,columns=[name+"_"+h for name in ("mv","mw","sdv","sdw","G")],index=links.index)


def replay(data,coef):
    intercept = np.where(data["mode"].to_numpy()==3,coef["mode3"],coef["mode15"])
    base = data.mY.to_numpy()+intercept
    slope = np.zeros(len(data))
    for key,val in coef.items():
        if key in ("mode3","mode15"):
            continue
        if key=="v":
            slope += val
        elif key=="v:mode15":
            slope += val*(data["mode"].to_numpy()==15)
        elif key.startswith("v:"):
            slope += val*data[key[2:]].to_numpy(float)
        else:
            base += val*data[key].to_numpy(float)
    return base+slope*data.v.to_numpy(),slope


def neighbors(train,test,fields,scale_table):
    weights = np.zeros(len(train))
    for day in train.day.unique():
        dates = train.day.to_numpy()==day
        ids = train.flight.to_numpy()
        flights = set(ids[dates])
        for f in flights:
            mask = ids==f
            weights[mask] = 1/(mask.sum()*len(flights)*7)
    features = train[fields].to_numpy(float)
    sd = np.sqrt(np.average((features-np.average(features,weights=weights,axis=0))**2,weights=weights,axis=0))
    close(sd,scale_table.set_index("term").loc[fields,"sd"].to_numpy())
    assert not set(train.flight)&set(test.flight)
    # Fixed positions across the fold, plus examples in each available support class.
    positions = set(np.linspace(0,len(test)-1,11,dtype=int))
    for mask in (test.S,~test.S,test.near==0,test.feasible==0,test.low_flights<2,test.high_flights<2):
        if mask.any():
            positions.add(np.flatnonzero(mask)[0])
    for i in sorted(positions):
        row = test.iloc[i]
        delta = abs(features-row[fields].to_numpy(float))/sd
        dist = np.sqrt(np.mean(delta**2,axis=1))
        ids = np.flatnonzero(train["mode"].to_numpy()==row["mode"])
        ordered = np.lexsort((train.t.to_numpy()[ids],train.flight.to_numpy()[ids],dist[ids]))
        pick = ids[ordered[:50]]
        good = pick[(dist[pick]<=.75)&(delta[pick].max(axis=1)<=2)]
        low = train.iloc[good].loc[lambda x:x.U<=row.qU-.01,"flight"].nunique()
        high = train.iloc[good].loc[lambda x:x.U>=row.qU+.01,"flight"].nunique()
        possible = all(abs(row.C_now+sgn*(row.D+row.qU+step))<=1 for sgn in (-1,1) for step in (-.01,.01))
        assert (len(good),low,high,possible)==(row.near,row.low_flights,row.high_flights,row.feasible)
        assert bool(row.S)==(low>=2 and high>=2 and possible)
    return len(positions)


def mutate_native(g,test,day,features,models,manifest,meta):
    # One origin per outer date, using only the original training whitelist.
    target = test.iloc[len(test)//2]
    flight = int(target.flight)
    name = meta.loc[flight,"log_id"]
    assert name in manifest["split_contract"]["assignments"]["train"] and day!=19
    path = next(records.Path(root)/name for root in manifest["source"]["roots"] if (records.Path(root)/name).is_file())
    records.verify(path,manifest["source"]["ulog_sha256"][name])
    log = ULog(str(path),message_name_filter_list=CORE)
    top = {d.name:d.data for d in log.data_list if d.multi_id==0}
    entry = yaml.safe_load((records.ROOT/"configs/data/trajectory_dataset_registry.yaml").read_text())
    file = (records.DATA/entry["datasets"][records.ID]["manifest_path"]).parent/"samples_train.parquet"
    f = pd.read_parquet(file,filters=[("log_id","=",name)])
    assert set(f.split)=={"train"}
    frame = frame_and_check(f,top)
    # Freeze all indices/eligibility. Change endpoint and later angular rates and commands.
    for field,offset in (("xyz[0]",4.),("xyz[1]",-2.),("xyz[2]",1.)):
        top[RATE][field][top[RATE]["timestamp"]>=target.t] += offset
    for j in range(3):
        top[SERVO][f"control[{j}]"][top[SERVO]["timestamp"]>target.t] = .75
    altered = samples(frame,top,{},defaultdict(list)).set_index("t")
    before = g[g.flight==flight]
    np.testing.assert_array_equal(before.t.to_numpy(),altered.index.to_numpy())
    alt = altered.loc[target.t]
    assert abs(alt.Y-target.Y)>3.99
    close(alt[features+["U"]].to_numpy(float),target[features+["U"]].to_numpy(float))
    check_history = before[(before.t>=target.t-3400000)&(before.t<target.t-400000)]
    close(altered.loc[check_history.t,["Y","U"]].to_numpy(),check_history[["Y","U"]].to_numpy())
    # Re-evaluate all learned rules using the altered input record and the locked prefix.
    trial = test.iloc[[len(test)//2]].copy()
    for col in features+["Y","U","D_mean_change"]:
        trial[col] = alt[col]
    trial["v"] = trial.U-trial.qU
    trial["w"] = trial.Y-trial.mY
    for name,coef in models.items():
        close(replay(trial,coef)[0][0],target[name])
    return int(target.row)


def verify():
    config = json.loads((OUT/"config.json").read_text())
    registry = yaml.safe_load((records.ROOT/"configs/data/trajectory_dataset_registry.yaml").read_text())
    mp = records.DATA/registry["datasets"][records.ID]["manifest_path"]
    manifest = json.loads(mp.read_text())
    meta = read("flights").set_index("flight")
    g = parquet("origins")
    links = parquet("members")
    oof = parquet("oof").set_index("row",drop=False)
    full = parquet("first")
    days = set(config["days"])
    assert set(oof.day)==days and np.array_equal(oof.index,links.index[links.common])
    assert np.all((g.pre<g.t)&(g.post>g.t)&(g.post<=g.t+100000)&(g.post_sample>g.t))
    assert (g.phase_t<g.t).all() and (g.t-g.phase_t<=30000).all()
    close(g.Y,g.p_end-g.p)
    close(g.U,g.D_now-g.D)
    check_members(g,links)
    links = links[links.common]
    coefficients = read("coefficients")
    daily = read("daily")
    scale = read("neighbor_scale")
    folds = read("folds")
    ridge = read("ridge")
    back = parquet("reverse").set_index("row",drop=False) if "reverse" in set(daily.kind) else None
    if back is not None:
        assert back.index.equals(oof.index)
        close(back.v,oof.v)
        close(back.Y,g.loc[oof.index,"Yrev"])
    result = []
    for day in sorted(days):
        first = full[full.outer==day].set_index("row").sort_index()
        assert first.index.equals(g.index)
        info = folds[folds.outer==day]
        for d in info.itertuples():
            assert set(map(int,d.training_days.split(",")))==days-{day,d.held}
            if d.targets!="U+Y":
                continue
            pars = ridge[(ridge.train==d.training_days)&(ridge.target_set=="U+Y")].set_index("term")
            subset = g[g.day==d.held]
            fields = config["Z"]+["mode3","mode15"]
            design = np.column_stack([subset[config["Z"]],subset["mode"]==3,subset["mode"]==15])
            close(design@pars.loc[fields,["U","Y"]].to_numpy(),first.loc[subset.index,["qU","mY"]].to_numpy())
        close(first.v,g.U-first.qU)
        close(first.w,g.Y-first.mY)
        common = g.loc[links.index].join(first).join(past(g,first,links,"N")).join(past(g,first,links,"O"))
        test = common[common.day==day]
        train = common[common.day!=day]
        locked = oof.loc[test.index]
        close(test[["G_N","G_O","v","w"]],locked[["G_N","G_O","v","w"]])
        close(test.Y,locked.Y)
        test = test.join(locked[locked.columns.difference(test.columns)])
        fitted = coefficients[(coefficients.day==day)&(coefficients.kind=="forward")]
        models = {name:group.set_index("term").raw.to_dict() for name,group in fitted.groupby("model")}
        for name,coef in models.items():
            yhat,slope = replay(test,coef)
            close(yhat,test[name])
            close(slope,test["slope_"+name])
        close(test.M3+(test.slope_N-test.slope_M3)*test.v,test.mix)
        ns = neighbors(train,test,config["query"],scale[scale.day==day])
        changed = mutate_native(g,test,day,config["Z"],models,manifest,meta)
        row = dict(day=day,common=len(test),supported=test.S.sum(),neighbor_checks=ns,mutation_row=changed)
        for d in daily[daily.day==day].itertuples():
            data = {"support":test[test.S],"forward":test,"reverse":back}[d.kind]
            sub = data[data.day==day]
            def mse(name):
                values = (sub.Y-sub[name])**2
                return values.groupby(sub.flight).mean().mean()
            delta = mse(d.base)-mse(d.model)
            close(delta,d.delta)
            if d.kind=="forward" and d.base=="M3" and d.model=="N":
                row.update(recomputed=delta,abs_error=abs(delta-d.delta))
        result.append(row)
        print("verified",row,flush=True)
    pd.DataFrame(result).to_csv(OUT/"verified.csv",index=False)


def plot():
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    daily = read("daily")
    cover = read("coverage").query("group=='day'")
    days = cover.value.astype(int).to_numpy()
    fig = Figure(figsize=(15,5.4),layout="constrained")
    a,b,c = fig.subplots(1,3)
    x = np.arange(len(days))
    blue,teal,orange = "#265d8d","#008474","#bd5825"
    pct = 100*cover.S/cover.common
    bars = a.bar(x,pct,color=blue,width=.65)
    a.bar_label(bars,fmt="%.1f",fontsize=9,padding=2)
    a.set_ylim(0,103)
    a.set_ylabel("满足双侧支持的共同起点 (%)",fontproperties=font)
    for ax,name in ((b,"N"),(c,"O")):
        arr = daily[(daily.kind=="forward")&(daily.base=="M3")&(daily.model==name)]
        vals = arr.set_index("day").loc[days,"delta"].to_numpy()*1000
        ax.bar(x,vals,color=np.where(vals>0,teal,orange),width=.68)
        ax.axhline(0,color="#272d33",lw=1)
        ax.axhline(vals.mean(),color=blue,ls="--",lw=1.2,label=f"八日均值 {vals.mean():+.3f}")
        ax.set_ylabel("M3 减候选的 MSE   [0.001 (rad/s)²]",fontproperties=font)
        ax.legend(prop=font,frameon=False,loc="lower left")
        ax.margins(y=.16)
    for ax,title in zip((a,b,c),("双侧指令覆盖","近期关联 N 与 M3","更早关联 O 与 M3")):
        ax.set_title(title,loc="left",fontproperties=font,fontsize=14,pad=10)
        ax.set_xticks(x,days)
        ax.set_xlabel("9 月留出日期",fontproperties=font)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"effectiveness.png",dpi=150)


if __name__=="__main__":
    verify()
    plot()
