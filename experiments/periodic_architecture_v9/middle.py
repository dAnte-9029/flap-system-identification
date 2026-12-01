"""Run the exact V8 diagnostic bodies with only registry selection and output redirected."""
import inspect
import sys
from shared import ROOT
import diagnostics
import native_run
import full_history
from archives import members

MIDDLE = members().query("model in ['gru','tcn'] and train_steps==50 and arm in ['C1','C2','C3']")
assert len(MIDDLE)==18

def middle_runner(original, selector):
    # V8 binds the population inside each function. Replace only that loop header,
    # checking that the pinned source still has exactly the expected contract.
    source = inspect.getsource(original)
    header = f'for row in members().query("{selector}").itertuples():'
    assert source.count(header)==1
    adapted = source.replace(header,"for row in middle_members.itertuples():")
    namespace = dict(original.__globals__, HERE=ROOT/"e8", middle_members=MIDDLE)
    exec(compile(adapted,inspect.getsourcefile(original),"exec"),namespace)
    return namespace[original.__name__]

if __name__=="__main__":
    pop,device=sys.argv[1:3]
    for fn,selector in (
        (diagnostics.run,"arm in ['C1','C2','C3'] and train_steps in [25,100]"),
        (native_run.native_run,"arm in ['C1','C2','C3'] and train_steps in [25,100]"),
        (full_history.full_history,"train_steps in [25,100]"),
    ):
        print(pop,device,fn.__name__,"18 additional members",flush=True)
        middle_runner(fn,selector)(pop,device)
        print("PASS",pop,fn.__name__,flush=True)
