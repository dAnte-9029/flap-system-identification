"""Inherit the XI read whitelist unchanged. The V12 tree is already in its scope."""
from pathlib import Path
import os
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'periodic_architecture_v11'))
from scoped_replay import restrict

if __name__=='__main__':
    assert sys.argv[1:] in [['native'],['supplement'],['check']]
    restrict()
    os.environ.update(MPLCONFIGDIR=str(here/'cache/mpl'), V12_SCOPED='yes')
    os.execv(sys.executable,[sys.executable,'-Bu',str(here/'run.py'),sys.argv[1],'historical_holdout'])
