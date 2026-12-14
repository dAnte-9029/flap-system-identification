import sys
from setup12 import *

if __name__=='__main__':
    stage=sys.argv[1]
    pop=sys.argv[2] if len(sys.argv)>2 else DEV
    assert pop in POPS and __debug__
    if stage=='check':
        print(len(archive.roster(pop)[0]),'whitelisted')
    elif stage=='native':
        from projection import native_check
        native_check(pop)
    elif stage=="e12":
        from e12 import both
        both()
    elif stage=="audit":
        from preflight import audit
        audit()
    elif stage=="train":
        from training import launch
        launch()
    elif stage=="inventory":
        from evaluate12 import inventory
        inventory()
    elif stage in ("predict","supplement"):
        assert (stage=="supplement")== (pop==HIST)
        from evaluate12 import predict
        predict(pop)
    elif stage=="matrix":
        from e14 import summarize_matrix
        summarize_matrix(pop)
    elif stage=="freeze":
        from evaluate12 import freeze
        freeze()
    else: raise ValueError(stage)
