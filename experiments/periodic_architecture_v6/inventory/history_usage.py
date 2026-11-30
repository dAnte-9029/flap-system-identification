"""Role evidence from pre-existing identity/role tables. Never open telemetry or evaluate models."""
import gzip
import hashlib
import json
import re
import subprocess
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = Path("/home/zn/flap-system-identification")
QGC = Path("/home/zn/QgcLogs")
V5 = "61a906970272d280892dd28a3b7ebe1887c29788"
M9 = "14f0f5a53668e615d83b27e4a256f19ca3e828dd"
M10 = "df5c14e79485888a71fe848794d52b48112343d8"
M8 = "acc876a57ea78548faf77ad7a74b1389412ea609"
PAPER = "6acb785"
ID_COLS = ["sha256", "identity", "log_path", "log_id", "log", "flight_id", "flight", "ulog", "reference_log"]
HELD = {"protected", "registered_or_qa", "documented_only", "uncertain_use"}
HEX = re.compile(r"[0-9a-f]{64}")
FILENAME = re.compile(r"log_\d+_20\d\d[-.]\d{1,2}[-.]\d{1,2}[-_]\d{1,2}[-_]\d{1,2}[-_]\d{1,2}[\w-]*|20\d\d-\d\d-\d\d_\d{6}_log\d+", re.I)


def git(*args, root=ROOT, data=None):
    return subprocess.check_output(["git", "-c", "core.quotePath=false", *args], cwd=root, input=data)


def obj(ref, name):
    return git("show", f"{ref}:{name}")


def csv(buf, name, columns=None):
    stream = gzip.decompress(buf) if name.endswith(".gz") else buf
    return pd.read_csv(BytesIO(stream), usecols=None if columns is None else lambda c: c in columns,
                       keep_default_na=False, low_memory=False)


class Ledger:
    def __init__(self):
        self.by_path = {}
        self.by_stem = defaultdict(set)
        self.by_sha = defaultdict(set)
        self.by_fid = {}
        self.rows = set()
        self.sources = {}
        self.unmatched = set()

    def identity(self, path, digest="", day="", fid=""):
        if not path or Path(path).name.startswith("._"):
            return
        old = self.by_path.get(path, ("", ""))
        assert not (digest and old[0] and digest != old[0]), path
        digest = digest or old[0]
        self.by_path[path] = (digest, day or old[1])
        self.by_stem[Path(path).stem].add(path)
        if digest:
            self.by_sha[digest].add(path)
        if fid:
            self.by_fid[fid] = path

    def resolve(self, token):
        token = str(token).removeprefix(str(QGC)+"/")
        if token in self.by_fid:
            return self.by_fid[token], token, "registered_flight_id"
        if token in self.by_path:
            return token, "", "exact_log_path"
        digest = token.split(":")[0]
        if HEX.fullmatch(digest) and digest in self.by_sha:
            return sorted(self.by_sha[digest])[0], token if ":" in token else "", "sha256"
        paths = sorted(self.by_stem.get(Path(token).stem, ()))
        if len(paths) == 1:
            return paths[0], "", "unique_archive_stem"
        if paths:
            hashes = {self.by_path[p][0] for p in paths}
            if len(hashes) == 1 and "" not in hashes:
                return paths[0], "", "same_hash_alias_stem"
        return "", "", ""

    def record(self, token, study, role, klass, source, revision):
        path, fid, method = self.resolve(token)
        if not path:
            self.unmatched.add((str(token), study, source, revision))
            return
        digest, day = self.by_path[path]
        self.rows.add((digest, path, fid, day, study, role, klass, klass not in HELD, source, revision, method))

    def use(self, tokens, study, role, klass, source, rev):
        tokens = sorted(set(map(str, tokens)) - {"", "ALL"})
        for token in tokens:
            self.record(token, study, role, klass, source, rev)
        self.sources[(source, rev, role)] = (study, klass, len(tokens),
            sum(bool(self.resolve(t)[0]) for t in tokens))


def snap(repo, ls_args, filename):
    dest = HERE/filename
    if dest.exists():
        return pd.read_csv(dest, keep_default_na=False)
    items = [line.split() for line in git(*ls_args, root=repo).decode().splitlines()]
    rows = [(name, commit) for name, commit in items if not name.endswith("architecture-comparison-v6")]
    table = pd.DataFrame(rows, columns=["ref", "commit"])
    table.to_csv(dest, index=False)
    return table


def anchor(ledger):
    provenance = json.loads(obj(V5, "dataset/velocity_rate_multistep_v1/flight_provenance.json"))
    mapping = csv(obj(M9, "experiments/mission_cross_date/results/identity.csv"), "identity.csv")
    # The inventory already resolved raw paths and protected identities using metadata.
    paths = pd.read_csv(HERE/"log_paths.csv", keep_default_na=False)
    for row in paths.itertuples():
        if row.qgc_relative and HEX.fullmatch(str(row.sha256)):
            ledger.identity(row.qgc_relative, row.sha256)
    for r in mapping.itertuples():
        ledger.identity(r.log, r.identity, r.date)
    for flight in provenance:
        ledger.identity(flight["log_path"], flight["sha256"], flight["flight_date"], flight["flight_id"])
    for part in ("train", "validation", "test"):
        ledger.use([r["flight_id"] for r in provenance if r["split"] == part], "native dataset",
                   f"{part} registered and structural QA", "registered_or_qa", "dataset/velocity_rate_multistep_v1/flight_provenance.json", V5)
    return mapping


def freeze_explicit(ledger, mapping):
    def get(ref, p, fields):
        return csv(obj(ref, p), p, fields)

    m9_path = "experiments/mission_cross_date/results/identity.csv"
    ledger.use(mapping.loc[mapping.protected, "log"], "Mission v9", "protected before telemetry", "protected", m9_path, M9)
    # The historical tag records an exact join to the GRU run windows (see M9 catalog.py).
    for part, role in (("train","training"), ("validation","model_selection")):
        ids = mapping.loc[mapping.historical.str.contains("native_GRU_windows_"+part), "log"]
        ledger.use(ids, "native GRU64 round1", "actual "+part+" run windows", role, m9_path, M9)
        name = f"experiments/periodic_architecture_v1/results/{part}_windows.parquet"
        windows = pd.read_parquet(BytesIO(obj(V5, name)), columns=["flight"])
        ledger.use(windows.flight, "periodic architecture I–IV / 105 models", part+" common support",
                   role, name, V5)
    identities = "docs/analysis/results/reference_dynamics_data_v1/training_contract/train_mode3.csv"
    ledger.use(get(M8, identities, ["log_id"]).log_id, "Mission early series", "fitted network on historical Mission training contract",
               "training", identities, M8)
    for path, study in [("experiments/mission_koopman/results/per_flight.csv","Mission v1"),
             ("experiments/mission_koopman_round2/results/supplement_per_flight.csv","Mission v2"),
             ("experiments/mission_phase_diagnostic/results/q_metrics.csv","Mission v3"),
             ("experiments/mission_frequency/results/q_metrics.csv","Mission v4"),
             ("experiments/mission_frequency_timing/results/q_metrics.csv","Mission v5"),
             ("experiments/mission_phase_augmented/results/per_flight.csv","Mission v6"),
             ("experiments/mission_phase_optimization/results/per_flight.csv","Mission v7"),
             ("experiments/mission_objective/results/per_flight.csv.gz","Mission v8")]:
        ledger.use(get(M8, path, ["flight"]).flight, study, "archived per-flight scores", "performance", path, M8)
    for ref, study, dirname in [(M9, "Mission v9", "mission_cross_date"), (M10, "Mission v10", "mission_expanded")]:
        name = f"experiments/{dirname}/results/metrics_flight.csv.gz"
        flights = get(ref,name,["flight"]).flight
        ledger.use(flights, study, "archived per-flight scores", "performance", name, ref)
        if ref == M10:
            ledger.use(flights, study, "model comparison informed recommendation in report_zh.md", "research_decision", name, ref)
    # The training sampler logs count draws per physical flight. No inference from split label alone.
    for path in ("experiments/mission_expanded/logs/D1_M5_S2_17_sampling.csv.gz",
                 "experiments/mission_expanded/logs/D2_GRU_S0_17_sampling.csv.gz"):
        draws = get(M10, path, ["flight","count","sum"])
        ledger.use(draws.loc[draws["sum"] > 0, "flight"], "Mission v10", "nonzero training draws",
                   "training", path, M10)
    name = "experiments/periodic_architecture_v5/results/audit_flights.csv"
    paper = get(V5,name,["historic_performance","flight_id"])
    ids = paper.loc[paper.historic_performance, "flight_id"]
    ledger.use(ids, "Paper Step 7", "score rows matched by SHA and admission", "performance", name, V5)
    ledger.use(ids, "Paper Step 7", "aggregate outcomes narrowed history-length conclusion",
               "research_decision", "docs/analysis/results/paper_independent_test_v1/review_report.md", PAPER)
    cpath = "dataset/canonical_v0.4_training_ready_split_measured_massprops_ratio8_phasefix_v3/all_logs.csv"
    for partition, group in get(V5,cpath,["log_id","split"]).groupby("split"):
        ledger.use(group.log_id, "canonical ratio-8 phasefix v3", "registered "+partition, "registered_or_qa", cpath, V5)
    artifact = "artifacts/20260721_delaurier_attitude_aware_3b5d4ec_ratio8_phasefix_trainval_v4/manifest.json"
    de = json.loads(obj(V5, artifact))
    for part, ids in de["log_ids"].items():
        ledger.use(ids, "DeLaurier canonical prior", "prior evaluated on "+part+" partition", "performance", artifact, V5)
    for part in ("train", "validation"):
        study = "trajectory_v1_august_f5_c4"
        source = MAIN/"dataset"/study/"manifest.json"
        manifest = json.loads(source.read_text())
        archive = "docs/analysis/results/trajectory_baselines_v1/summary.json"
        summary = json.loads(obj(V5, archive))
        assert summary["dataset"]["root"] == str(source.parent)
        assert set(summary["dataset"]["partitions_read"]) == {"train","validation"}
        window_file = source.parent / f"windows_{part}.parquet"
        windows = pd.read_parquet(window_file, columns=["log_id"])
        assert set(windows.log_id) == set(manifest["split_contract"]["assignments"][part])
        ledger.use(windows.log_id, "August trajectory baselines", "fitted train transitions" if part=="train" else "per-log validation",
                   "training" if part=="train" else "performance", archive, V5)
    ledger.use(manifest["split_contract"]["assignments"]["sealed_test"], "August trajectory baselines", "sealed August trajectory identity",
               "protected", str(source), hashlib.sha256(source.read_bytes()).hexdigest())
    # The uncommitted Mission v11 run is separately identified by its output hash.
    local = MAIN/".worktrees/mission-phase-tcn-v11/experiments/mission_phase_tcn/results/P0_17_3200_metrics.csv.gz"
    if local.exists():
        data = local.read_bytes()
        ledger.use(csv(data,str(local),["flight"]).flight, "Mission v11 working tree", "P0 seed17 per-flight scores",
                   "performance", str(local), hashlib.sha256(data).hexdigest())


def sweep(ledger):
    refs = snap(ROOT, ["for-each-ref","--format=%(refname) %(objectname)","refs/heads","refs/remotes"], "usage_refs.csv")
    tips = ("\n".join(sorted(set(refs.commit)))+"\n").encode()
    objects = git("rev-list","--objects","--stdin",data=tips).decode().splitlines()
    aggregate = re.compile(r"per_(flight|log)|metrics_(flight|log)|flight_(scores|metrics|mse|rmse)|log_metrics")
    tokens = re.compile(r"[0-9a-f]{64}:\d+")
    hits = []
    for record in objects:
        blob, _, name = record.partition(" ")
        path = Path(name)
        if not name or not aggregate.search(path.name) or not name.startswith(("docs/analysis/","experiments/","research/")):
            continue
        if not name.endswith((".csv",".csv.gz","flight_mse.json")):
            continue
        raw = git("cat-file","blob",blob)
        if raw.startswith(b"version https://git-lfs"):
            continue
        study = name.split("/results/")[-1].split("/")[0] if name.startswith("docs/analysis/") else "/".join(path.parts[:2])
        if name.endswith(".json"):
            ledger.use(tokens.findall(raw.decode()),study,"archived per-flight MSE","performance",name,blob)
            continue
        payload = gzip.decompress(raw) if name.endswith(".gz") else raw
        if not payload.strip():
            continue
        columns = pd.read_csv(BytesIO(payload), nrows=0).columns.to_list()
        id_cols = [c for c in ID_COLS if c in columns]
        model = any(c.lower() in ("model","model_name","predictor","candidate","method","arm","checkpoint") for c in columns)
        error = any(re.search(r"(rmse|(^|_)mse($|_)|path_rms|_mae|error|^position_m$)", c.lower()) for c in columns)
        if not id_cols:
            ledger.sources[(name,blob,"unresolved schema")] = (study, "no_identity_column", 0, 0)
            continue
        # QC alignment errors can be measurements, whereas model IDs + errors provide evidence.
        scored = (model and error) or ("validation_flight_scores" in name and error) or (
            model and any(c in columns for c in ("vD","roll","position_vec","rate_radps")))
        frame = pd.read_csv(BytesIO(payload), usecols=id_cols, keep_default_na=False)
        distinct = set()
        for row in frame.drop_duplicates().itertuples(index=False, name=None):
            options = [str(x) for x in row if x != ""]
            found = next((t for t in options if ledger.resolve(t)[0]), None)
            if found:
                distinct.add(found)
            elif options:
                distinct.add(options[0])
        ledger.use(distinct, study, "archived model scores" if scored else "aggregate flight record; role unproven",
                   "performance" if scored else "documented_only", name, blob)
    # Screen written protocols/reports and experiment configurations for identities beyond numerical tables.
    # Only first matching location is retained; a mention establishes neither evaluation nor training.
    for record in objects:
        blob, _, name = record.partition(" ")
        path = Path(name)
        if path.suffix not in (".md",".yaml",".yml") or not name.startswith(("docs/","experiments/","configs/","research/")):
            continue
        if name.startswith("experiments/periodic_architecture_v5/"):
            continue
        seen = set()
        for lineno, line in enumerate(git("cat-file","blob",blob).decode(errors="replace").splitlines(), 1):
            for match in FILENAME.findall(line) + tokens.findall(line):
                log, _, basis = ledger.resolve(match)
                if log and log not in seen:
                    hits.append((log, ledger.by_path[log][0],name,blob,lineno,basis))
                    seen.add(log)
    pd.DataFrame(hits,columns=["log_path","sha256","source","git_blob","line","match_basis"]).to_csv(HERE/"usage_document_hits.csv",index=False)


def qgc_review(ledger):
    qrev = "54e6ff8550e30aa1a10e6ac10d1aa12fceb15b9a"
    names = git("ls-tree","-r","--name-only",qrev,"analysis_out",root=QGC).decode().splitlines()
    for p in names:
        if not p.endswith("/report.md"):
            continue
        lines = git("show",qrev+":"+p,root=QGC).decode().splitlines()
        for line in lines:
            if "--logdir" not in line:
                continue
            found = [token.removesuffix("_v2") for token in FILENAME.findall(line)]
            if found:
                ledger.use(found,"QgcLogs historical instrumentation","flight/control-link analysis; subsequent model use unresolved",
                           "uncertain_use","QgcLogs/"+p,qrev)
            break
    for p in ["analysis_out/2026.3.3_review/real_flights_metrics.csv","analysis_out/2026.3.8_rtk_review/rtk_metrics.csv"]:
        frame = csv(git("show",qrev+":"+p,root=QGC),p,["log"])
        ledger.use(frame.log,"QgcLogs instrument comparison","sensor/control diagnostics; subsequent model use unresolved",
                   "uncertain_use","QgcLogs/"+p,qrev)




def additional_records(ledger):
    p = "docs/results/2026-05-26-deployable-wrench-correction-v2.md"
    scored = re.findall(r"^\|\s*(log_\S+)\s*\|\s*\d+\s*\|\s*[\d.]+\s*\|",obj(V5,p).decode(),re.M)
    assert len(set(scored)) == 4
    ledger.use(scored,"canonical corrected-wrench models","per-log held-out wrench RMSE table","performance",p,V5)
    p = "docs/results/2026-05-08-phase-conditioned-film-no-suspect.md"
    ledger.use(re.findall(r"removed log: (\S+)",obj(V5,p).decode()),"canonical FiLM screening",
               "suspect flight excluded following earlier diagnostics","research_decision",p,V5)
    for repo in ["IsaacLab","flap-trajectory-reconstrction"]:
        root = MAIN.parent/repo
        if repo == "IsaacLab":
            rev = "69d316e4434672344e8f04d54f0d4859d05edecf"
            path = "docs/audits/2026-10-29-realflight-aero-evidence/results/response_per_flight.csv"
            resp = csv(git("show",rev+":"+path,root=root),path,["flight_id"])
            ledger.use(resp.flight_id, "IsaacLab aero architecture",
                       "observed motion/response support used in aerodynamic architecture recommendation",
                       "research_decision",repo+"/"+path,rev)
            path = "docs/analysis/flapping_px4/px4_real_reference_20260411/px4_real_flight_reference.md"
            report = git("show",rev+":"+path,root=root).decode()
            tokens = []
            for day,prefix,time in re.findall(r"\| \x60(2026\.4\.(?:9|10))/(log_\d+)_([\d-]+)\.ulg\x60",report):
                tokens.append(f"{day}/{prefix}_{day.replace('.', '-')}-{time}.ulg")
            assert len(tokens)==5
            ledger.use(tokens, "IsaacLab simulation controller reference", "reported real PX4 regimes informed reset and controller recommendations",
                       "research_decision",repo+"/"+path,rev)
            path = "source/flapping_bot/flapping_bot/config/real_flight_domain_profile_v1.json"
            data = json.loads(git("show",rev+":"+path,root=root))
            dataset = data["provenance"]["dataset_id"]
            meta = f"dataset/{dataset}/all_logs.csv"
            split = csv(obj(V5,meta),meta,["log_id","split"])
            for part,grp in split[split.split.isin(["train","validation"])].groupby("split"):
                assert len(grp) == data["provenance"]["canonical_log_counts"][part]
                ledger.use(grp.log_id, "IsaacLab domain profile", "train distributions set simulator ranges" if part=="train" else
                           "validation distributions documented", "research_decision" if part=="train" else "documented_only",
                           repo+"/"+path,rev)
        else:
            rev = "ac82ec3849ba2d772919039c359fb52225e5432a"
            path = "docs/reports/02_trajectory_reconstruction.md"
            report = git("show",rev+":"+path,root=root).decode()
            segments = re.findall(r"^\| [ABC] \| \x60([^\x60]+\.ulg)\x60 \| \x60[0-9a-f]{64}\x60",report,re.M)
            assert len(segments)==3
            ledger.use(segments,"trajectory reconstruction GPTR",
                       "fixed segment reconstruction and held-sensor scoring informed feasibility decisions","performance",repo+"/"+path,rev)
            path = root/"runs/stage00_20261017/audit_final/per_log.csv"
            raw = path.read_bytes()
            qa = csv(raw,str(path),["sha256"])
            assert qa.sha256.nunique() == 91
            ledger.use(qa.sha256,"trajectory reconstruction stage 00","observability and source QA",
                       "registered_or_qa",str(path),hashlib.sha256(raw).hexdigest())





def adjacent_search():
    """Freeze the neighboring research refs and search their reports/configurations for named August ULogs."""
    roots = {"IsaacLab":MAIN.parent/"IsaacLab","flap-trajectory-reconstrction":MAIN.parent/"flap-trajectory-reconstrction"}
    snapshot = HERE/"usage_adjacent_refs.csv"
    if snapshot.exists():
        refs = pd.read_csv(snapshot)
    else:
        records = []
        for repo, root in roots.items():
            rows = git("for-each-ref","--format=%(refname) %(objectname)","refs/remotes","refs/heads",root=root).decode().splitlines()
            records.extend((repo,*line.split()) for line in rows)
        refs = pd.DataFrame(records,columns=["repository","ref","commit"])
        refs.to_csv(snapshot,index=False)
    coverage = []
    for repo,root in roots.items():
        tips = sorted(set(refs[refs.repository.eq(repo)].commit))
        objects = git("rev-list","--objects","--stdin",root=root,data=("\n".join(tips)+"\n").encode()).decode().splitlines()
        selected = {}
        for record in objects:
            key,_,name = record.partition(" ")
            if Path(name).suffix not in (".md",".json",".yaml",".yml",".tex",".py"):
                continue
            if repo == "IsaacLab" and (not name.startswith(("docs/","source/flapping_bot/","scripts/","tools/")) or name.startswith(("docs/source/","docs/licenses"))):
                continue
            selected[key] = name
        hits = []
        mentions = 0
        proc = subprocess.Popen(["git","cat-file","--batch"],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        for key,path in selected.items():
            proc.stdin.write((key+"\n").encode())
            proc.stdin.flush()
            _,kind,size = proc.stdout.readline().split()
            buf = proc.stdout.read(int(size))
            proc.stdout.read(1)
            if kind != b"blob":
                continue
            if re.search(rb"\.ulg\b|QgcLogs|velocity_rate_multistep_v1",buf,re.I):
                mentions += 1
            if re.search(rb"log_\d+_2026[-.]0?8[-.]\d|2026-08-26_0[56]\d{4}_log|2026\.8\.10-8\.20",buf,re.I):
                hits.append(path)
        proc.stdin.close()
        assert proc.wait()==0
        coverage.append((repo,len(tips),len(selected),mentions,len(hits),"|".join(sorted(set(hits)))))
    pd.DataFrame(coverage,columns=["repository","distinct_tips","screened_blobs","ulog_context_blobs",
                                  "august_ulog_identity_matches","august_hit_paths"]).to_csv(HERE/"usage_adjacent_search.csv",index=False)



def main():
    ledger = Ledger()
    mapping = anchor(ledger)
    freeze_explicit(ledger,mapping)
    additional_records(ledger)
    sweep(ledger)
    qgc_review(ledger)
    adjacent_search()
    headers = ["sha256","log_path","flight_id","date","study","role","role_class","exposure","source","revision","match_basis"]
    frame = pd.DataFrame(sorted(ledger.rows),columns=headers)
    frame.to_csv(HERE/"usage_by_log.csv",index=False)
    sources = [(*key, *val) for key,val in sorted(ledger.sources.items())]
    pd.DataFrame(sources,columns=["source","revision","role","study","role_class","distinct_tokens","matched_tokens"]).to_csv(HERE/"usage_sources.csv",index=False)
    pd.DataFrame(sorted(ledger.unmatched),columns=["token","study","source","revision"]).to_csv(HERE/"usage_unresolved.csv",index=False)
    print(frame.groupby("role_class").log_path.nunique().to_dict())
    print("source/role records",len(sources),"use records",len(frame),"unresolved",len(ledger.unmatched))


if __name__ == "__main__":
    main()
