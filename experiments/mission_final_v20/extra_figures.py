from paper import *
from matplotlib.patches import FancyBboxPatch
def architecture():
    fig,ax=plt.subplots(figsize=(10,4))
    ax.axis('off')
    ax.set(xlim=(0,10),ylim=(0,4))
    def box(x,y,w,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.6,boxstyle="round,pad=.06",fc=color,ec='#3b5565',lw=.8))
        ax.text(x+w/2,y+.3,text,ha='center',va='center',fontsize=9)
    def link(a,b):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#496070',lw=1))
    box(.15,2.8,2,'26 history samples\nmotion, heading, reference','#e5f0f5')
    box(.15,.7,2,'Origin phase and\nplanned control prefix','#e5f0f5')
    box(2.7,3,2,'A · Four history taps\nvelocity skip','#deece3')
    box(2.7,1.8,2,'History GRU + TCN\nfive dilated blocks','#edf1f3')
    box(2.7,.4,2,'C · Frequency clock\nsingle harmonic','#deece3')
    box(5.3,2.9,2,'Base forecast\n50 leads × 8 axes','#edf1f3')
    box(5.3,1.15,2,'B′ · Direct GRU features\n10 eight-axis readouts','#deece3')
    box(7.95,1.15,1.8,'Terminal taper\nzero at 300 ms','#f6ebdf')
    box(7.95,2.9,1.8,'Sum in output space\n50 leads × 8 axes','#e5f0f5')
    for a,b in [((2.15,3.15),(2.7,3.3)),((2.15,2.95),(2.7,2.25)),((2.15,.95),(2.7,.75)),
        ((3.7,1),(3.7,1.8)),((4.7,3.3),(5.3,3.2)),((4.7,2.15),(5.3,3)),
        ((6.3,2.9),(6.3,1.75)),((4.7,2.05),(5.3,1.55)),((4.7,.65),(5.3,1.25)),
        ((7.2,1.75),(8.0,2.92)),((7.3,1.45),(7.95,1.45)),((8.85,1.75),(8.85,2.9)),((7.3,3.2),(7.95,3.2))]:link(a,b)
    ax.text(5,.03,'B′ also reads the observed history and reference prefix. The taper extends only the final correction.',ha='center',fontsize=9)
    save(fig,'architecture')
def curves():
    d=pd.read_csv(OUT/'training_curves.csv')
    v=pd.read_parquet(OUT/'checkpoint_development.parquet')
    v=pd.concat([v,pd.read_parquet(OUT/'replayed_development.parquet'),pd.read_parquet(OUT/'continued_development.parquet')])
    fig,pan=plt.subplots(1,3,figsize=(10,3))
    for arm in ('Base','C','Full','wide','GRUcontext','TransformerD2','V2'):
        d[d.arm==arm].groupby('step').weighted_l2.mean().plot(ax=pan[0],label=arm)
        if arm in v.arm.unique():
            for ax,key in zip(pan[1:],['speed','rate']):
                v[v.arm==arm].groupby(['step','date'])[key].mean().groupby('step').mean().plot(ax=ax,label=arm,marker='.')
    for ax,y in zip(pan,['Training weighted L2','Development velocity (m/s)','Development rates (rad/s)']):
        ax.set(xlabel='Training steps',ylabel=y)
    pan[0].legend(fontsize=6)
    save(fig,'training_curves')
if __name__=='__main__':architecture();curves()
