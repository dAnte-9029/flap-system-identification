"""Summarize excitation and association diagnostics in physical units."""
import numpy as np
import pandas as pd
import torch

from evaluate import INPUTS, event_features
from experiment import OUT,load_data


def main():
    torch.set_num_threads(1)
    (tr, va),_=load_data('ned','cpu')
    data=[]
    for bundle in [tr,va]:
        _,changes=event_features(bundle)
        for flight,rows in bundle['rows'].groupby('log_id'):
            observed=changes[rows.index]
            corr=np.corrcoef(observed.T)
            data.append(dict(partition=rows.partition.iloc[0],flight=flight,n=len(rows),
                pitch_vs_thrust=corr[1,2],roll_vs_pitch=corr[0,1],roll_vs_thrust=corr[0,2]))
    pd.DataFrame(data).to_csv(OUT/'command_change_correlations.csv',index=False)
    steps=pd.read_csv(OUT/'steps.csv').query('amplitude>0')
    curves=[]
    for (frame,h,name),group in steps.groupby(['frame','h','input']):
        for axis in ['roll','pitch','vx','vy','vD','p','q','r']:
            y=group[axis].to_numpy()
            peak=np.max(np.abs(y))
            cross=np.flatnonzero(np.abs(y)>=.1*peak)[0]
            curves.append(dict(frame=frame,h=h,input=name,axis=axis,amp=group.amplitude.iloc[0],t10=group.time.iloc[cross],
                peak_abs=peak,peak_time=group.time.iloc[np.argmax(abs(y))],
                response_200ms=y[9],response_500ms=y[24],response_1s=y[49]))
    pd.DataFrame(curves).to_csv(OUT/'step_characteristics.csv',index=False)


if __name__=='__main__':
    main()
