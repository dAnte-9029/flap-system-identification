"""Verify the precise Phase III development inputs, member identities and shared interface."""
import json
import subprocess
import numpy as np
import pandas as pd
import torch
from phase4 import *
from build_data import sha
from model_data import inputs, stats


def main():
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip()==BASE
    OUT.mkdir(exist_ok=True)
    rows=[]
    def verify(path, expected, role):
        assert sha(path)==expected, path
        rows.append(dict(role=role,path=str(path),sha256=expected,bytes=path.stat().st_size))
    for item in pd.read_csv(V3/"results/input_hashes.csv").itertuples():
        path = SOURCE / item.path
        verify(path,item.sha256,item.role)
    timing=json.loads((V3/"results/release_checks.json").read_text())
    verify(ROOT/timing["validation_timing_table"],timing["validation_timing_sha256"],"fixed-period timing")
    old_weights=pd.read_csv(V3/"results/weights_sha256.csv").set_index("path")
    for job in designs("C",(25,50,100))+designs("E",(25,)):
        for selection in ("best","last144"):
            path=weight(job,selection,144)
            verify(path,old_weights.loc[str(path.relative_to(ROOT)),"sha256"],"archived "+selection)
    stats_mean,stats_scale=stats("D2")
    devices={}
    for m,a,s,n in designs("E",(25,)):
        folder=prior_dir(m,a,s,n)
        cfg=json.loads((folder/"config.json").read_text())
        g=physical_gpu(m,s)
        uid=str(torch.cuda.get_device_properties(g).uuid)
        assert cfg["uuid"]==uid and cfg["gpu"]==g and cfg["updates_per_epoch"]==41
        devices[str(g)]=uid
        ck=torch.load(folder/"epoch_144.pt",map_location="cpu",weights_only=True)
        assert ck["epoch"]==144
        np.testing.assert_array_equal(ck["state"]["mean"].numpy(),stats_mean)
        np.testing.assert_array_equal(ck["state"]["scale"].numpy(),stats_scale)
    for split,size in (("train",10383),("validation",2851)):
        one=inputs(split,"D1",100)
        two=inputs(split,"D2",100)
        assert len(one[0])==size and not one[0][:,:,16:].any()
        np.testing.assert_array_equal(one[0][:,:,:16],two[0][:,:,:16])
        for x,y in zip(one[1:],two[1:]):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(one[1],one[0][:,-1,:6])
    pd.DataFrame(rows).to_csv(OUT/"inputs_sha256.csv",index=False)
    dump(OUT/"data_ready.json",dict(base=BASE,sha_records=len(rows),windows=[10383,2851],devices=devices))
    dump(OUT/"interface_check.json",dict(phase3_normalization_exact=True,matched_2s_targets=True,matched_avg_initial=True))
if __name__=="__main__": main()
