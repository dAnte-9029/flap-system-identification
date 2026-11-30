"""Mission inputs at issue time and separate, future-only scoring labels."""
import numpy as np
import pandas as pd
from scipy.fft import dct
from catalog import CACHE, RESULT

AXES=['roll','pitch','v_frame_x','v_frame_y','vD','p','q','r']
HORIZONS={'wave':slice(None),'200ms':slice(9,10),'500ms':slice(24,25),'1s':slice(49,50)}
BANDS={'lt2':(0,2),'2to6':(2,6),'6to11':(6,11),'ge11':(11,26)}
FEATURES=['speed','frequency','abs_roll','abs_pitch','roll_ref_range','pitch_ref_range','thrust_range','gyro_age_ms','spike_rate','p_high_energy']
ID=['domain','date','flight','task']


def roster():
    df=pd.read_csv(RESULT/'windows.csv.gz')
    df['domain']=df.cohort
    g=df.cohort=='G3'
    df.loc[g,'domain']='G3_'+df.loc[g,'date'].str[:7]
    return df


def rotate(v,angle):
    x,y,z=np.moveaxis(v,-1,0)
    c,s=np.cos(angle),np.sin(angle)
    return np.stack([c*x+s*y,-s*x+c*y,z],axis=-1)


def angles(q):
    a=q.astype(np.float64)
    a/=np.linalg.norm(a,axis=-1,keepdims=True)
    w,x,y,z=np.moveaxis(a,-1,0)
    return (np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-z*x),-1,1)),
            np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))


def physical(c,i,psi):
    roll,pitch,yaw=angles(c['q'][i])
    y=np.concatenate([roll[...,None],pitch[...,None],rotate(c['vel'][i],psi),c['rates'][i]],axis=-1)
    return y.astype('float32'),yaw


def inputs(c,orig,stats):
    idx=orig[:,None]+np.arange(-25,1)
    future=orig[:,None]+np.arange(50)
    psi=angles(c['q'][orig])[2][:,None]
    y,yaw=physical(c,idx,psi)
    ym,ys,um,us=stats
    h=np.concatenate([(y-ym)/ys,np.stack([np.sin(yaw-psi),np.cos(yaw-psi)],-1).astype('f4'),(c['ref'][idx-1]-um)/us],axis=-1)
    return h,(c['ref'][future]-um)/us,c['phase'][orig],psi.astype('f4'),y[:,-1]


def labels(c,orig,psi):
    idx=orig[:,None]+np.arange(1,51)
    y,_=physical(c,idx,psi.astype('f8'))
    pos=c['pos'][idx]-c['pos'][orig,None,:]
    return y,pos,c['phase'][idx]


def distribution(c,orig,y,origin):
    future=orig[:,None]+np.arange(50)
    rr=np.ptp(c['ref'][future],axis=1)
    delta=np.diff(np.concatenate([origin[:,None,5],y[:,:,5]],1),axis=1)
    hi=dct(y[:,:,5],axis=1,norm='ortho')[:,22:]
    vals=[np.linalg.norm(origin[:,2:5],axis=1),c['phase'][orig,1],abs(origin[:,0]),abs(origin[:,1]),
          *rr.T,1000*c['age'][orig],(np.abs(delta)>=1.444145).mean(1),np.square(hi).sum(1)/50]
    return dict(zip(FEATURES,vals))


def score(pred,y,pos,psi,fixed_position=False):
    err=pred-y
    ned=rotate(pred[:,:,2:5],-psi)
    actual=rotate(y[:,:,2:5],-psi)
    offset=np.zeros_like(ned) if fixed_position else (.02*ned).cumsum(axis=1)
    err_ned=ned-actual
    rows=[]
    for horizon,sl in HORIZONS.items():
        rm=lambda a: np.sqrt(np.mean(np.square(a),axis=(0,1),dtype=np.float64))
        ax=rm(err[:,sl])
        vn,ve,vd=rm(err_ned[:,sl])
        pe=rm((offset-pos)[:,sl])
        pv=rm((offset-(.02*actual).cumsum(axis=1))[:,sl])
        rows.append(dict(horizon=horizon,**dict(zip(AXES,ax)),vN=vn,vE=ve,
                    v_horizontal=np.hypot(vn,ve),v_vec=np.linalg.norm([vn,ve,vd]),w_vec=np.linalg.norm(ax[5:]),
                    position_vec=np.linalg.norm(pe),position_vs_integrated_velocity=np.linalg.norm(pv)))
    coeff=dct(err[:,:,[4,5,6]],norm='ortho',axis=1)
    energy=(coeff**2).mean(0,dtype=np.float64)/50
    assert np.allclose(energy.sum(0),np.square(err[:,:,[4,5,6]]).mean((0,1),dtype=np.float64),rtol=5e-6,atol=1e-9)
    bands=[dict(band=name,**dict(zip(['vD','p','q'],energy[(np.arange(50)*.5>=lo)&(np.arange(50)*.5<hi)].sum(0)))) for name,(lo,hi) in BANDS.items()]
    return rows,bands
