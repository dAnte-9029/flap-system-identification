"""Render principal matched contrasts and budget details from the frozen flight estimates."""
from pathlib import Path
import json
import pandas as pd
from study import OUT, HERE, MODELS


def number(value):
    return f"{value:+.4f}"


def interval(row):
    return f"{number(row.value)} [{number(row.lo)}, {number(row.hi)}]"


def table(columns, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [columns, ["---"]*len(columns), *rows])


def item(frame, **selectors):
    for key, val in selectors.items():
        frame = frame[frame[key] == val]
    if len(frame) != 1:
        raise ValueError((selectors, len(frame)))
    return frame.iloc[0]


def main():
    final={s:json.loads((OUT/f"{s}_done.json").read_text())["epoch"] for s in ("C","D")}
    tables={s:pd.read_parquet(OUT/f"{s}_{end}/statistics.parquet") for s,end in final.items()}
    c,d=tables["C"],tables["D"]
    parts=["# Phase III 配对结果表",
           "正值表示所列比较组降低误差。数值为三个种子的均值，方括号是固定这些种子时的 95% 整架次配对区间。速度单位为 m/s，角速度单位为 rad/s，综合分为无量纲。"]
    primary=dict(metric="vD",variant="moving",scope="full",horizon=2)
    rows=[]
    for stage,end in final.items():
        for ep in sorted({144,end}):
            data=pd.read_csv(OUT/f"{stage}_{ep}/primary_vD.csv")
            for row in data.query("kind=='paired_gain'").itertuples():
                rows.append([stage,ep,row.model.upper(),row.train_steps*.02,row.name,interval(row),number(row.seed_17),number(row.seed_29),number(row.seed_43)])
    parts.extend(["## 2 s 全窗慢 vD，各固定种子与共同预算",
                  table(["实验","预算轮数","架构","训练时域（s）","收益","均值 [区间]","17","29","43"],rows)])
    rows=[]
    for gap in ["C2_over_C3","C1_over_C3","C1_over_C2"]:
        for (small,large) in [(25,50),(50,100),(25,100)]:
            row=[gap,f"{small*.02:g} 至 {large*.02:g}"]
            for m in [*MODELS,"TCN_minus_GRU"]:
                kind="three_way_interaction" if m=="TCN_minus_GRU" else "horizon_interaction"
                row.append(interval(item(c,**primary,train_steps=large,reference_steps=small,kind=kind,model=m,name=gap)))
            rows.append(row)
    parts.extend(["## 2 s 全窗慢 vD，训练时域改变时的收益差分",
                  table(["收益","训练时域变化（s）","GRU","TCN","TCN 差分减 GRU 差分"],rows)])
    for frame, name, title in [(c,"C2_over_C3","C2 相对 C3"),(d,"D2_over_D1","D2 相对 D1")]:
        rows=[]
        for model in MODELS:
            for n in ([25,50,100] if name=="C2_over_C3" else [25]):
                for metric in ["vD","p","q","r","velocity","rate","relative_score"]:
                    row=[model.upper(),n*.02,metric]
                    for h in [.2,.5,1.,2.]:
                        row.append(interval(item(frame,kind="paired_gain",name=name,train_steps=n,variant="moving",
                                                 scope="interval",horizon=h,model=model,metric=metric)))
                    rows.append(row)
        parts.extend([f"## {title}，按互斥预测区间",table(["架构","训练时域（s）","指标","0–0.2 s","0.2–0.5 s","0.5–1 s","1–2 s"],rows)])
    rows=[]
    for gap in ["C1_over_C3","C1_over_C2"]:
        for model in MODELS:
            for n in [25,50,100]:
                row=[gap,model.upper(),n*.02]
                for var in ["moving","post_only","known_period","known_readout"]:
                    row.append(interval(item(c,train_steps=n,kind="paired_gain",name=gap,variant=var,model=model,
                                         scope="full",horizon=2,metric="vD")))
                rows.append(row)
    parts.extend(["## C1 与两条直接 AVG 路径的 2 s 慢 vD 读出敏感性",
                  table(["收益","架构","训练时域（s）","变拍长","去真实前缀","固定拍长及目标","仅固定读出"],rows)])
    rows=[]
    for model in MODELS:
        for n in [25,50,100]:
            row=[model.upper(),n*.02]
            for h in [.6,.8]:
                row.append(interval(item(c,train_steps=n,kind="paired_gain",name="C2_over_C3",variant="moving",model=model,
                                         scope="cache_boundary",horizon=h,metric="vD")))
            rows.append(row)
    parts.extend(["## C2 相对 C3，TCN 直接历史退出前后的慢 vD",
                  table(["架构","训练时域（s）","0.4–0.6 s","0.6–0.8 s"],rows)])
    rows=[]
    runs=pd.read_csv(OUT/"runs.csv")
    for stage,end in final.items():
        q=runs[(runs.stage==stage)&(runs.budget_epoch==end)]
        for (model,duration),g in q.groupby(["model","train_s"]):
            secs=g.fit_validation_seconds
            rows.append([stage,model.upper(),duration,len(g),end,int(g.updates.iat[0]),
                         f"{secs.median():.1f} [{secs.min():.1f}, {secs.max():.1f}]"])
    parts.extend(["## 平台训练预算与实际用时",
                  table(["实验","架构","训练时域（s）","成员数","轮数","每成员更新","每成员秒数中位 [范围]"],rows)])
    (HERE/"tables_zh.md").write_text("\n\n".join(parts)+"\n")


if __name__=="__main__":
    main()
