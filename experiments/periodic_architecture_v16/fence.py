import os
import sys
from pathlib import Path

d = Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'periodic_architecture_v11'))
from scoped_replay import restrict

restrict()
os.environ['V12_SCOPED']='yes'
os.execv(sys.executable,[sys.executable,'-Bu',str(d/'native.py'),'historical_holdout'])
