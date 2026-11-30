"""Filename-only census of additional telemetry and archive formats in project data roots."""
from pathlib import Path
import subprocess
import zipfile
import pandas as pd

HERE=Path(__file__).resolve().parent
HOME=Path('/home/zn')
ROOTS=[HOME/n for n in ['QgcLogs','数据','flap-trajectory-reconstrction','flapping_wing_robot','flap_sensing','flap-system-identification','temp']]
ROOTS.append(Path('/data/zn'))
EXTENSIONS=['.ulog','.px4log','.bin','.bag','.db3','.7z','.tgz','.tar','.rar','.tlog','.ulg.gz','.ulg.xz','.ulg.zst','.ubx','.mcap','.zip']


def main():
    rows=[]
    for root in ROOTS:
        proc=subprocess.run(['rg','--files','--hidden','--no-ignore','-0','-g','!**/.git/**',str(root)],capture_output=True)
        if proc.returncode not in (0,1):
            raise RuntimeError(proc.stderr.decode())
        names=[Path(p.decode()) for p in proc.stdout.split(b'\0') if p]
        for ext in EXTENSIONS:
            selected=[p for p in names if p.name.lower().endswith(ext)]
            for p in selected:
                if p.name.startswith('._'): category='filesystem metadata'
                elif p.parent.is_relative_to(HOME/'QgcLogs') or p.parent.is_relative_to(HOME/'数据'):
                    category='archive central directory listed in zip_inventory' if ext=='.zip' else 'requires metadata review'
                elif 'CMake' in str(p) or 'ompver_' in p.name: category='CMake build product'
                elif p.name=='stage02_verify.bin': category='reconstruction numerical verification product'
                elif 'nv_shadercache' in p.parts: category='simulation shader cache'
                elif p.name=='Data.zip' and 'structured_NODEs' in p.parts:
                    members=zipfile.ZipFile(p).namelist()
                    if any(k.lower().endswith(('.ulg','.ulog','.px4log','.tlog','.bin')) for k in members):
                        raise ValueError('unreviewed paper archive member')
                    category='external reproduction archive; no native log member'
                else: category='other project artifact; see path'
                rows.append(dict(root=str(root),extension=ext,path=str(p),category=category))
            if not selected:
                rows.append(dict(root=str(root),extension=ext,path='',category='none found'))
    pd.DataFrame(rows).to_csv(HERE/'alternate_formats.csv',index=False)


if __name__=='__main__':
    main()
