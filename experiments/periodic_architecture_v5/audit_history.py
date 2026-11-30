"""Identity-only joins against existing manifests and research records, using recorded hashes."""
import gzip
from io import BytesIO
import re
import subprocess
import pandas as pd
from frozen import *

PAPER="docs/analysis/results/paper_independent_test_v1"
M9="14f0f5a"; M10="df5c14e"; A2="ee1faa2"; W1="d8181c2"

def git(*args,input=None):
    return subprocess.check_output(["git","-c","core.quotePath=false",*args],cwd=ROOT,input=input)


def table(sha1,path,fields):
    data=git("show",sha1+":"+path)
    if path.endswith(".gz"):data=gzip.decompress(data)
    return pd.read_csv(BytesIO(data),usecols=lambda k:k in fields,low_memory=False)


def scan_docs(test):
    refs_path=OUT/"audit_refs.csv"
    if refs_path.exists():
        refs=pd.read_csv(refs_path)
    else:
        pairs=[s.split() for s in git("for-each-ref","--format=%(refname) %(objectname)","refs/heads","refs/remotes").decode().splitlines()]
        refs=pd.DataFrame(pairs,columns=["ref","commit"])
        refs=refs[~refs.ref.str.endswith("periodic-dynamics-architecture-comparison-v5")]
        refs.to_csv(refs_path,index=False)
    tips=("\n".join(sorted(set(refs.commit)))+"\n").encode()
    objects=git("rev-list","--objects","--stdin",input=tips).decode().splitlines()
    selected={}
    for line in objects:
        obj,_,name=line.partition(" ")
        p=Path(name)
        if p.suffix in (".md",".yaml",".yml") or (p.suffix==".json" and p.stem.lower() in
                 {"split","splits","split_manifest","protocol","config","completion","registration_lock","evaluation_contract","preflight"}):
            selected[obj]=name
    keys=set(test.log_path.str.split("/").str[-1])|set(test.sha256)
    pattern=re.compile("|".join(re.escape(x) for x in sorted(keys))+r"|2026[-./]0?9[-./](?:0?8|19)(?!\d)|2026[-./]10[-./]13(?!\d)|10\.13数据|Oct[-_ ]?13|10\s*月\s*13\s*日|Sep[-_ ]?(?:0?8|19)(?!\d)",re.I)
    proc=subprocess.Popen(["git","cat-file","--batch"],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    hits=[]
    for obj,path in selected.items():
        proc.stdin.write((obj+"\n").encode());proc.stdin.flush()
        _,kind,size=proc.stdout.readline().split()
        data=proc.stdout.read(int(size));proc.stdout.read(1)
        if kind!=b"blob":continue
        found={}
        for line_no,line in enumerate(data.decode(errors="replace").splitlines(),1):
            for match in pattern.finditer(line):
                found.setdefault(match.group().lower(),line_no)
        hits.extend(dict(path=path,blob=obj,token=k,first_line=v) for k,v in found.items())
    proc.stdin.close();assert proc.wait()==0
    pd.DataFrame(hits).to_csv(OUT/"document_identity_hits.csv",index=False)
    return dict(refs=len(refs),distinct_ref_commits=refs.commit.nunique(),screened_document_blobs=len(selected),matching_blobs=len({h["blob"] for h in hits}))


def main():
    _,d=registry("velocity_rate")
    catalog=pd.DataFrame(json.loads((d/"flight_provenance.json").read_text()))
    test=catalog.query("split=='test'")[["flight_id","sha256","flight_date","log_path","flight_index","sampling_group"]].copy()
    assert len(test)==test.sha256.nunique()==33
    dev=catalog.query("split!='test'")
    assert set(test.sha256).isdisjoint(dev.sha256) and set(test.flight_date).isdisjoint(dev.flight_date)
    covered=table(BASE,PAPER+"/test_flight_coverage.csv",["date","flight_id","status","final_origins","sha256"]).rename(columns={"flight_id":"historical_log"})
    perf=table(BASE,PAPER+"/per_flight.csv",["flight_id","model","seed","condition"]).drop_duplicates()
    test=test.merge(covered[["sha256","status","final_origins","historical_log"]],on="sha256",how="left",validate="one_to_one")
    test["historic_performance"]=test.status.eq("admitted")&test.log_path.eq(test.historical_log)&test.historical_log.isin(perf.flight_id)
    test["historic_model_roles"]=[",".join(sorted(perf[perf.flight_id==log].model.unique())) for log in test.log_path]
    m9=table(M9,"experiments/mission_cross_date/results/identity.csv",["log","identity","protected","status"])
    test["mission9_protected"]=test.sha256.isin(m9.loc[m9.protected & m9.status.eq("protected"),"identity"])
    def compare(frame):
        hit=set()
        for key in ("sha256","identity","flight","flight_id","log"):
            if key not in frame:continue
            values=frame[key].dropna().astype(str)
            for t in test.itertuples():
                if values.isin([t.sha256,t.flight_id,t.log_path]).any():hit.add(t.flight_id)
        dates=set(frame.date.dropna().astype(str)) if "date" in frame else set()
        return hit,sorted(dates&set(test.flight_date))
    rows=[]
    sources=[
      (M9,"experiments/mission_cross_date/results/windows.csv.gz"),
      (M9,"experiments/mission_cross_date/results/metrics_flight.csv.gz"),
      (M10,"experiments/mission_expanded/results/window_contract.csv.gz"),
      (A2,"experiments/phase_anchored_coupled_latent_v1/control_effectiveness_a2_v2/identity.csv"),
      (A2,"experiments/phase_anchored_coupled_latent_v1/control_effectiveness_a2_v2/validation_date_scores.csv"),
      (W1,"experiments/control_conditioned_training_pilot_v1/results/trajectory_per_flight.csv"),
      ("acc876a","experiments/mission_koopman/results/per_flight.csv"),
      ("acc876a","experiments/mission_koopman_round2/results/supplement_per_flight.csv"),
      ("acc876a","experiments/mission_phase_augmented/results/per_flight.csv"),
      ("acc876a","experiments/mission_phase_optimization/results/per_flight.csv"),
      ("acc876a","experiments/mission_objective/results/per_flight.csv.gz")]
    for ref,path in sources:
        fields=["flight","flight_id","log","sha256","identity","date","split"]
        frame=table(ref,path,fields)
        if not set(fields[:-1]).intersection(frame.columns):raise ValueError(path)
        found,dates=compare(frame)
        rows.append(dict(commit=git("rev-parse",ref).decode().strip(),file=path,identity_columns=",".join(frame.columns),
                         rows=len(frame),overlap_flights=len(found),overlap_dates=",".join(dates)))
        if found:raise ValueError((path,found))
    for name in ("train","validation"):
        archive=pd.read_parquet(V1/f"results/{name}_windows.parquet",columns=["flight"])
        assert not compare(archive)[0]
        rows.append(dict(commit=BASE,file=f"experiments/periodic_architecture_v1/results/{name}_windows.parquet",
            identity_columns="flight",rows=len(archive),overlap_flights=0,overlap_dates=""))
    pd.DataFrame(rows).to_csv(OUT/"role_evidence.csv",index=False)
    test["six_axis_candidate"]=test.sampling_group.eq("main_50hz")
    test["exposure"]=np_where(test.historic_performance,"documented historical frozen scoring and paper interpretation","structural QA; other use not established")
    test.to_csv(OUT/"audit_flights.csv",index=False)
    screen=scan_docs(test)
    dump(OUT/"audit_status.json",dict(clearance="not_passed",criterion="project-level previously unused primary six-axis flights",
         registered=len(test),main_candidates=int(test.six_axis_candidate.sum()),prior_performance=int(test.historic_performance.sum()),
         unexposed_main=int((test.six_axis_candidate&~test.historic_performance).sum()),test_windows="unknown",**screen))

def np_where(mask,yes,no):
    return [yes if value else no for value in mask]

if __name__=="__main__":main()
