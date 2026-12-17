"""Regenerate comparison panels and test-set scatter plots."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproduce import ROOT,OUT,load,check,evaluate,models
from matplotlib.patches import Patch
check()
evaluate()
models()
counts=load(OUT/'counts.csv')
groups=[a+b for a in 'DGQ' for b in '123']
fig,axs=plt.subplots(2,1,figsize=(11,7.6),layout='constrained')
for ax,(panel,title,colors) in zip(axs,[
 ('a','Response quality',['#77C4DD','#EFB530','#BF3432','#E0E4EF']),
 ('b','Evidence support',['#22684A','#B3CC58','#F39A33','#72849A','#E0E4EF'])]):
    sub=[a for a in counts if a['panel']==panel]
    labels=list(dict.fromkeys(a['category'] for a in sub))
    pos=[0,1,2,3.6,4.6,5.6,7.2,8.2,9.2]
    for x,g in zip(pos,groups):
        h=0
        for cat,c in reversed(list(zip(labels,colors))):
            v=next(float(a['percentage']) for a in sub if a['category']==cat and a['group']==g)
            ax.bar(x,v,width=.73,bottom=h,color=c)
            if v>=7:
                ax.text(x,h+v/2,f'{v:.1f}%',ha='center',va='center',fontsize=8,
                        color='white' if c in ['#22684A','#BF3432','#72849A'] else '#10263F')
            h+=v
    ax.set_xticks(pos,['Agent+RAG','RAG','Web']*3,fontsize=8)
    for i,model in enumerate(['DeepSeek Flash','GPT-6 Sol','Qwen3.5-35B-A3B']):
        ax.text(pos[1+3*i],-0.16,model,transform=ax.get_xaxis_transform(),ha='center',fontsize=9,weight='bold')
    ax.set(ylim=(0,100),ylabel='Responses (%)')
    ax.set_title(f'({panel})  {title}',loc='left',weight='bold')
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],loc='upper left',
              bbox_to_anchor=(1.01,1),frameon=False,fontsize=9)
fig.savefig(OUT/'qa_comparison.pdf')
fig.savefig(OUT/'qa_comparison.png',dpi=250)
fig,axes=plt.subplots(1,2,figsize=(8,4),layout='constrained')
for ax,n,label in zip(axes,['ys','pv'],['Yield stress (Pa)','Plastic viscosity (Pa·s)']):
    rows=[r for r in load(ROOT/'data/ml'/f'{n}.csv') if r['split']=='test']
    x=[float(r['measured']) for r in rows]
    y=[float(r['archived_prediction']) for r in rows]
    ax.scatter(x,y,s=20,color='#167875')
    a,b=min(x+y),max(x+y)
    ax.plot([a,b],[a,b],lw=.9,color='#45607A',ls='--')
    ax.set(xlabel='Measured',ylabel='Predicted',title=label,aspect='equal')
fig.savefig(OUT/'test_predictions.pdf')
