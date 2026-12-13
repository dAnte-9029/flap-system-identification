import argparse
import time
from core import *


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['archive','smoke','full','report'],required=True)
    parser.add_argument('--population',choices=POPS)
    args=parser.parse_args()
    start=time.monotonic()
    assert __debug__ and not CFG['training'] and not CFG['sealed_access']
    if args.stage=='archive':
        from archive import e9
        for pop in POPS:
            e9(pop)
    elif args.stage=='report':
        from report import publish
        publish()
    else:
        from execute import run
        if args.stage=='full' and not args.population:
            parser.error('full requires population')
        run(args.population or 'development',args.stage=='smoke')
    print('elapsed_seconds',round(time.monotonic()-start,3),flush=True)


if __name__=='__main__':
    main()
