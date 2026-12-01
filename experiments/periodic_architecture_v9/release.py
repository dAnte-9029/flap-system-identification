"""Compile every paper table, inspect every plot and record readable result identities."""
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pypdf import PdfReader
from shared import ROOT

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()

def compile_tables():
    log=ROOT/"logs"/"latex.log"
    with tempfile.TemporaryDirectory() as directory, log.open("w") as stream:
        temp=Path(directory)
        for table in sorted(ROOT.rglob("*.tex")):
            source="\n".join([r"\documentclass{article}",r"\usepackage[a3paper,margin=10mm]{geometry}",r"\usepackage{booktabs,multirow,graphicx,amsmath,longtable}",r"\begin{document}",r"\small",r"\input{"+str(table)+"}",r"\end{document}"])
            (temp/"paper.tex").write_text(source)
            result=subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","paper.tex"],cwd=temp,capture_output=True,text=True)
            print(table.relative_to(ROOT),result.stdout.rstrip(),file=stream,flush=True)
            if result.returncode:raise RuntimeError(f"Table failed: {table}, see {log}")
            print("PASS",table.relative_to(ROOT),flush=True)

def inventory():
    records=[]
    for p in sorted(ROOT.rglob("*")):
        if p.name=="results_inventory.csv" or p.suffix not in (".parquet",".csv",".tex",".pdf"):continue
        assert p.stat().st_size>0
        count=0
        if p.suffix==".parquet":
            table=pq.read_table(p);table.validate(full=True)
            count=table.num_rows
            assert count>0
        elif p.suffix==".csv":
            data=pd.read_csv(p)
            assert len(data)>0 and not np.isinf(data.select_dtypes("number").to_numpy()).any()
            count=len(data)
        elif p.suffix==".pdf":
            count=len(PdfReader(p).pages)
            assert count>0
            images=subprocess.check_output(["pdfimages","-list",str(p)],text=True).splitlines()[2:]
            assert not images, f"Embedded raster in {p}"
            print("PASS vector PDF",p.relative_to(ROOT),count,"page(s)")
        records.append((p.relative_to(ROOT).as_posix(),p.stat().st_size,count,digest(p)))
    result=pd.DataFrame(records,columns=["file","bytes","rows_or_pages","sha256"])
    result.to_csv(ROOT/"results_inventory.csv",index=False)
    print("Audited",len(result),"result files",result.bytes.sum(),"bytes")
if __name__=="__main__":
    compile_tables()
    inventory()
