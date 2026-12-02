from fit_final import OUT,run,v16
if __name__=='__main__':
    v16.fit.gpu()
    for seed in (17,23,42):
        for arm in ('wide','GRU','LSTM','MLP','M5'):
            run(arm,seed,None)
        for fold in range(3):
            arms=("P2","wide") if seed==17 else ("Full","P0","P2","V2","wide")
            for arm in arms:
                run(arm,seed,fold)
