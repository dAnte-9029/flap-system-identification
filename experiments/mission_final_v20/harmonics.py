from evaluation import *
def main():
    torch.set_num_threads(1)
    r=v16.roster('dev').query("scope=='new_mission'")
    phase=v16.grid_phase(r)[:,26:,0].astype(float)
    trend=np.broadcast_to(np.linspace(-1,1,50),phase.shape)
    design=np.stack([np.ones_like(phase),trend,np.cos(phase),np.sin(phase),np.cos(2*phase),np.sin(2*phase)],-1)
    inv=np.linalg.pinv(design)
    y=v16.array('dev_y')[r.index,26:,4:7]
    obs=inv@y
    rows=[]
    for s in SEEDS:
        for arm in ('AB','Full','Base','C'):
            p=predictions('dev',arm,s,None,r)
            delta=inv@p[:,:,4:7]-obs
            for k,sl in [(1,slice(2,4)),(2,slice(4,6))]:
                signal=(design[:,:,sl]@obs[:,sl])**2
                err=(design[:,:,sl]@delta[:,sl])**2
                for (date,flight),ii in r.groupby(['date','flight']).indices.items():
                    e=err[ii].mean((0,1))
                    v=signal[ii].mean((0,1))
                    for i,axis in enumerate(['vD','p','q']):
                        rows.append((s,arm,k,date,flight,axis,v[i],e[i],1-e[i]/v[i]))
    pd.DataFrame(rows,columns='seed arm harmonic date flight axis target_energy error_energy recovered'.split()).to_csv(OUT/'harmonics.csv',index=False)
if __name__=='__main__':main()
