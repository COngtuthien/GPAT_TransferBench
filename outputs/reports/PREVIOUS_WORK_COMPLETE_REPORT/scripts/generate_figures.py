"""Draw saved evidence and report-level descriptive summaries."""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from collect_verified_results import OUT, NAMES, SEEDS, readcsv, A

D=json.loads((OUT/'data/report_data.json').read_text())
T=json.loads((OUT/'tables/table_manifest.json').read_text())
M={}
COLORS=['#245b82','#b65820','#258475','#80488a','#597030','#735447','#00718b','#8b5d11']
plt.rcParams.update({'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,
                     'font.size':10,'axes.titleweight':'bold','axes.labelcolor':'#263e50','svg.fonttype':'none'})
COMMON=list(NAMES)[:-1]

def local(key):
    import csv
    from collect_verified_results import scalar
    with (OUT/T[key]['path']).open() as f:
        return [{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(f)]

def save(i, title, caption, sources, fig):
    key=f'F{i:02}'
    fig.suptitle(title, fontsize=15, fontweight='bold',color='#17364a')
    fig.tight_layout(rect=(0,0,1,.96))
    paths={ext:f'figures/{ext}/{key}.{ext}' for ext in ('png','svg')}
    for path in paths.values():
        fig.savefig(OUT/path,dpi=300,bbox_inches='tight',pad_inches=.15)
    M[key]={'title':title,'caption':caption,'tables':sources,'files':paths,
            'source_paths':sorted({p for s in sources for p in T[s]['source_paths']})}
    plt.close(fig)

def split_plot(rows, labels, getter, title, cap, i, sources, percent=False, std=None, native=True, ylabel=None):
    parts=[COMMON]+([['E06b']] if native else [])
    fig,axs=plt.subplots(1,len(parts),figsize=(9,3.8),squeeze=False,sharey=True,
                         gridspec_kw={'width_ratios':[7,1]} if native else None)
    for ax,part in zip(axs[0],parts):
        g=[r for m in part for r in rows if r['method']==m]
        pos=np.arange(len(g))
        width=.76/len(labels)
        for j,label in enumerate(labels):
            ax.bar(pos+(j-(len(labels)-1)/2)*width,[getter(r,label) for r in g],width,label=label,color=COLORS[j],
                   yerr=[std(r,label) for r in g] if std else None,capsize=2)
        ax.set_xticks(pos,[r.get('display',r['method'].replace('E04','E04*')) for r in g],rotation=30 if len(g)>8 else 0)
        ax.set_title('Track B' if part==['E06b'] else 'Track A and E00 reference')
        ax.grid(axis='y',alpha=.18)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[0,0].set_ylabel(ylabel or ('Rate' if percent else 'Count'))
    if len(labels)>1:
        axs[0,0].legend(loc='best',fontsize=8)
    save(i,title,cap,sources,fig)

def heat(i,title,rows,col,key,source,caption):
    labels=list(dict.fromkeys(r[col] for r in rows))
    fig,axs=plt.subplots(2,1,figsize=(max(8,len(labels)*.71),5.7),gridspec_kw={'height_ratios':[7,1]},sharex=True)
    vals={(r['method'],r[col]):r[key] for r in rows}
    vmin,vmax=min(vals.values()),max(vals.values())
    for ax,part in zip(axs,[COMMON,['E06b']]):
        data=np.array([[vals.get((m,c),np.nan) for c in labels] for m in part])
        ax.imshow(data,aspect='auto',vmin=vmin,vmax=vmax,cmap='Blues')
        ax.set_yticks(range(len(part)),[m.replace('E04','E04*') for m in part])
        for y,row in enumerate(data):
            for x,value in enumerate(row):
                if np.isfinite(value):
                    ax.text(x,y,f'{100*value:.2f}',ha='center',va='center',fontsize=8,
                            color='white' if value>vmin+.55*(vmax-vmin) else '#132e42')
    axs[1].set_xticks(range(len(labels)),[str(s).replace('Partial_','Partial ').replace('Mask_','Mask ').replace('Makeup_','Makeup ') for s in labels],
                      rotation=33 if len(labels)>3 else 0,ha='right' if len(labels)>3 else 'center')
    save(i,title,caption+' Cells are percentages. The lower strip is the secondary track.',[source],fig)

def diagram(i,title,blocks,caption,sources):
    fig,ax=plt.subplots(figsize=(8.7,.58*len(blocks)+1.1))
    ax.set_axis_off()
    for j,(label,value) in enumerate(blocks):
        y=1-(j+.52)/len(blocks)
        ax.text(.03,y,label,transform=ax.transAxes,ha='left',va='center',weight='bold',color='#15344b')
        ax.text(.36,y,value,transform=ax.transAxes,ha='left',va='center',fontsize=9)
        if j<len(blocks)-1:
            ax.axhline(y-.5/len(blocks),alpha=.2,color='#4e748a')
    save(i,title,caption,sources,fig)

def main():
    diagram(1,'Frozen previous-work experimental pipeline',[
        ('1 · Population','CASIA-FASD, MSU-MFSD and SiW-Mv2 → cached face samples'),
        ('2 · Partition','TRAIN / VAL / TEST → subject or content-group separation'),
        ('3 · Generator branch','TRAIN → deterministic recipe or learned terminal checkpoint'),
        ('4 · Synthetic banks','One bank per augmented method and seed → RAW-MATCHED'),
        ('5 · Detector','Real TRAIN plus same-seed bank, or real-only E00 → 40 epochs'),
        ('6 · VAL selection','Video ACER / AUC → checkpoint file and exact threshold hex'),
        ('7 · Frozen TEST pass','Frame probabilities → canonical video means → saved metrics'),
        ('8 · Audit and report','Independent audits → backup → M12 analysis → compendium'),
    ],'The selected checkpoint and threshold share a detector run identity. TEST evidence is downstream of both freezes.',['T01','T06','T09','T10','T13','T22'])
    fig,ax=plt.subplots(figsize=(8,3.8))
    data=D['dataset']; ds=list(dict.fromkeys(x['dataset'] for x in data)); pos=np.arange(len(ds))
    for j,s in enumerate(('TRAIN','VAL','TEST')):
        r=[x for x in data if x['split']==s]
        ax.bar(pos+(j-1)*.23,[x['usable_samples'] for x in r],width=.23,label=s,color=COLORS[j])
    ax.set_xticks(pos,ds); ax.set_ylabel('Usable frames'); ax.legend()
    save(2,'Dataset split composition','SiW-Mv2 contributes the most usable frames in every split.',['T01'],fig)
    diagram(3,'Previous-work method taxonomy',[(x['method']+' · '+x['name'].split(' · ')[0], x['role']) for x in D['methods']],
            'E00 is the reference. E04 is a CONTROLLED_ADAPTATION. E06b is the secondary native track.',['T02','T03'])
    def seeded(rows,key):
        return [dict(method=m, **{str(s):next(r[key] for r in rows if r['method']==m and r['seed']==s) for s in SEEDS})
                for m in NAMES if any(r['method']==m for r in rows)]
    ss=list(map(str,SEEDS))
    split_plot(seeded(D['banks'],'images'),ss,lambda r,k:r[k],'Synthetic bank size','Each completed bank contains 8,838 outputs. E00 has no synthetic bank.',4,['T06'])
    gen=local('T26')
    fig,axs=plt.subplots(2,3,figsize=(11,6.1))
    panels=[('E03','epoch','train_g_loss','E03 · generator'),
            ('E04','bin_end_iteration','loss_means.step1/loss_G_step1','E04* · generator step 1'),
            ('E05','bin_end_iteration','train_L_G_total','E05 · generator'),
            ('E06c','epoch','train_total_loss','E06c · total'),
            ('E04','bin_end_iteration','loss_means.step3/loss_G_step3','E04* · generator step 3'),
            ('E06b','epoch','train_total_loss','E06b · secondary')]
    for ax,(m,xkey,ykey,title) in zip(axs.flat,panels):
        for j,s in enumerate(SEEDS):
            rr=[r for r in gen if r['method']==m and r['seed']==s]
            ax.plot([r[xkey] for r in rr],[r[ykey] for r in rr],label=s,color=COLORS[j])
            if m=='E03':
                vv=[r for r in rr if isinstance(r.get('val_g_loss'),(int,float))]
                ax.plot([r[xkey] for r in vv],[r['val_g_loss'] for r in vv],ls=':',color=COLORS[j],alpha=.65)
        ax.set_title(title); ax.set_xlabel(xkey.replace('_',' ')); ax.set_ylabel('Recorded objective')
    axs[0,0].legend(fontsize=8)
    save(5,'Recorded learned-generator curves','Curves show saved aggregates at their original epoch or iteration-bin resolution. Dotted STDN traces are VAL. E04 uses committed means for blocks of 1,500 iterations. Objective scales differ by method.',['T26','T30'],fig)
    q=[r for r in D['quality'] if isinstance(r['median_pixel_SD'],(int,float))]
    split_plot(seeded(q,'median_pixel_SD'),ss,lambda r,k:r[k],'Synthetic-bank pixel dispersion','PCGAN has the lowest recorded median per-image pixel dispersion, especially at seed 1337.',6,['T07'],ylabel='Median per-image pixel SD')
    hist=local('T25')
    for i,k,title in [(7,'train_loss_mean','Detector training loss by epoch'),(8,'val_acer_float','VAL video ACER by epoch')]:
        fig,axs=plt.subplots(2,4,figsize=(10,5.3),sharex=True)
        for ax,m in zip(axs.flat,NAMES):
            for j,s in enumerate(SEEDS):
                g=[x for x in hist if x['method']==m and x['seed']==s]
                ax.plot([x['epoch'] for x in g],[x[k] for x in g],label=s,color=COLORS[j],lw=1)
            ax.set_title(m.replace('E04','E04*')+(' · B' if m=='E06b' else '')); ax.set_xlabel('Epoch index')
            if i==8: ax.yaxis.set_major_formatter(PercentFormatter(1))
        axs[0,0].legend(fontsize=7)
        save(i,title,'All 40 recorded epoch aggregates are shown for each of the 24 detectors. Lines connect consecutive observations.',['T25'],fig)
    for i,k,title,caption in [(9,'epoch','Selected detector checkpoint epochs','The retained checkpoint varies with method and seed.'),
                             (10,'threshold','Frozen VAL operating thresholds','Each threshold belongs to its selected checkpoint and is carried unchanged to TEST.')]:
        split_plot(seeded(D['selection'],k),ss,lambda r,j:r[j],title,caption,i,['T10'],ylabel='Epoch index' if i==9 else 'Spoof probability')
    for i,keys,title,caption,t in [
        (11,['ACER'],'Pooled TEST video ACER','E06c has the lowest track-A mean. Error bars are sample SD across three seeds.','T12'),
        (12,['APCER','BPCER'],'Attack and bona fide error rates','The two class-conditional errors characterize each frozen operating point. Error bars are sample SD.','T12'),
        (13,['AUC'],'Pooled TEST video ROC-AUC','E01 has the highest track-A mean AUC. Error bars are sample SD.','T12'),
        (14,['EER'],'Pooled TEST video equal error rate','E02 has the lowest track-A mean EER. Error bars are sample SD.','T12'),
        (15,['accuracy','balanced_accuracy','F1_spoof'],'Additional TEST video classification metrics','Accuracy, balanced accuracy and spoof F1 use the VAL-frozen operating point. Error bars are sample SD.','T14'),
        (16,['TPR@FPR=1%','TPR@FPR=5%'],'TEST TPR under FPR constraints','Saved candidates determine these rates without interpolation. Error bars are sample SD.','T14')]:
        split_plot(D['summary'],keys,lambda r,k:r[k+'_mean'],title,caption,i,[t],percent=True,std=lambda r,k:r[k+'_sd'],native=i!=11)
    split_plot([dict(x,improvement=-x['delta_ACER_pp']) for x in D['delta']],['improvement'],lambda r,k:r[k],
               'Mean video ACER reduction relative to E00','Positive values indicate numerically lower ACER. The controlled E04 adaptation is above the reference.',
               17,['T20'],native=False,ylabel='ACER reduction (percentage points)')
    for args in [(18,'Video ACER by detector seed',D['video'],'seed','ACER','T13','E06c and E02 occupy the lowest two common-track positions at each seed.'),
                 (19,'Video ROC-AUC by detector seed',D['video'],'seed','AUC','T13','E01 has the highest common-track AUC at each seed.'),
                 (20,'Dataset-wise mean video ACER',D['datasets'],'dataset','ACER_mean','T16','The pooled result conceals dataset-specific trade-offs.'),
                 (21,'Dataset-wise mean video ROC-AUC',D['datasets'],'dataset','AUC_mean','T16','CASIA-FASD has complete observed separation for all runs.'),
                 (22,'Attack-macro mean APCER',D['attack'],'attack_macro','APCER_mean','T17','Makeup has the largest spread among common-track macro means.'),
                 (23,'SiW-Mv2 raw-type mean APCER',D['raw'],'attack_raw','APCER_mean','T18','Small attack denominators make individual errors influential.')]:
        heat(*args)
    for i,k in [(24,'ACER'),(25,'AUC')]:
        fig,ax=plt.subplots(figsize=(8,7))
        rr=sorted((r for r in D['ci'] if r['metric']==k), key=lambda r:(list(NAMES).index(r['method_id']),r['seed']))
        for j,r in enumerate(rr):
            a,b,c=(r[z] for z in ('ci95_lower','point_estimate','ci95_upper'))
            ax.hlines(j,a,c,color=COLORS[j//3])
            ax.plot(b,j,'o',color=COLORS[j//3],ms=3)
        ax.axhline(20.5,ls=':',color='#666666')
        ax.set_yticks(range(len(rr)),[f"{r['method_id']} · {r['seed']}" for r in rr],fontsize=8)
        ax.invert_yaxis(); ax.xaxis.set_major_formatter(PercentFormatter(1))
        save(i,'Per-detector 95% bootstrap intervals for '+k,'Intervals are dataset-stratified and per seed. The lower block is Track B. Interval overlap is descriptive.',['T15'],fig)
    curves=local('T32')
    for i,x,y in [(26,'FPR','TPR'),(27,'BPCER','APCER')]:
        fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
        for ax,ms in zip(axs,[COMMON,['E06b']]):
            for m in ms:
                for j,s in enumerate(SEEDS):
                    rr=[r for r in curves if r['method_id']==m and r['seed']==s]
                    ax.plot([r[x] for r in rr],[r[y] for r in rr],color=COLORS[list(NAMES).index(m)],label=m if j==0 else None,
                            ls=['-','--',':'][j],lw=1)
            ax.legend(fontsize=7); ax.set_xlabel(x); ax.set_title('Track B' if ms==['E06b'] else 'Track A and reference')
            ax.set_xlim(0,.10); ax.set_ylim((.87,1.003) if i==26 else (0,.13))
        axs[0].set_ylabel(y)
        save(i,'Saved '+('ROC' if i==26 else 'DET')+' operating points','Zoomed to the low false-positive region. Solid, dashed and dotted lines identify seeds 42, 1337 and 2026 respectively. Full points are in T32.',['T32'],fig)
    both=[dict(r,frame_ACER=next(z['ACER_mean'] for z in D['frame_summary'] if z['method']==r['method'])) for r in D['summary']]
    split_plot(both,['ACER_mean','frame_ACER'],lambda r,k:r[k],'Frame and video diagnostic ACER','Frame results use the same threshold. Frames remain correlated within videos.',28,['T12','T19'],percent=True)
    fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    for ax,k in zip(axs,('ACER','AUC')):
        cross=[r for r in D['cross'] if r['metric']==k]
        for col,m in [('E06b_value','E06b · B'),('E06c_value','E06c · A')]:
            ax.plot([str(r['seed']) for r in cross if isinstance(r['seed'],int)],[r[col] for r in cross if isinstance(r['seed'],int)],marker='o',label=m)
        ax.set_title(k); ax.legend(fontsize=8); ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(29,'Descriptive DSDG cross-track comparison','Pairing, population and supervision differ jointly. This appendix contrast does not isolate an individual factor.',['T21'],fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,part in zip(axs,[COMMON,['E06b']]):
        for j,m in enumerate(part):
            rr=[r for r in D['detector'] if r['method']==m]
            ax.scatter([r['seconds']/60 for r in rr],[next(z['accuracy'] for z in D['video'] if z['method']==m and z['seed']==r['seed']) for r in rr],
                       label=m.replace('E04','E04*'),color=COLORS[j])
        ax.legend(fontsize=7); ax.set_xlabel('Recorded detector wall time (min)'); ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title('Track B' if part==['E06b'] else 'Track A and reference')
    axs[0].set_ylabel('TEST video accuracy')
    save(30,'Detector training time and TEST accuracy','Each point is a measured detector run. The runtime axis covers detector training only.',['T09','T13'],fig)
    diagram(31,'Confusion matrix with spoof as positive',[
       ('Actual spoof','Predicted spoof → TP             Predicted bona fide → FN'),
       ('Actual bona fide','Predicted spoof → FP             Predicted bona fide → TN')],
       'False negatives are attacks accepted as bona fide. False positives are bona fide videos rejected as attacks.',['T13'])
    for f in M.values():
        f['caption'] += ' E04* denotes CONTROLLED_ADAPTATION wherever abbreviated.' if 'E04*' in f['caption'] or f['title'] not in ('Confusion matrix with spoof as positive','Dataset split composition') else ''
    from generate_complexity_figures import complexity_figures
    complexity_figures(M)
    (OUT/'figures/figure_manifest.json').write_text(json.dumps(M,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    main()
