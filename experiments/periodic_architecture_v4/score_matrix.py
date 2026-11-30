"""Freeze the common budget and any separately selected plateau budget."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from phase4 import HERE,OUT


def main():
    while not (OUT/"training_done.json").is_file():
        time.sleep(8)
    final=json.loads((OUT/"training_done.json").read_text())["plateau_epoch"]
    for mode,budget in [("best",144),("last144",144)]+([("best",final)] if final!=144 else []):
        subprocess.run([sys.executable,"-u",str(HERE/"evaluate_frozen.py"),"E",mode,str(budget)],check=True)
if __name__=="__main__":main()
