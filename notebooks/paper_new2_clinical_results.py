# %% [markdown]
# Paired comparisons, simulated recommendations and exploratory coverage.
# Keep the primary limits fixed throughout. Restrict diagnosis denominators
# to PI-RADS 3 with available PSA and a recorded outcome.
# %%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

start = Path(globals().get('__file__',Path.cwd())).resolve()
root = next(p for p in (start,*start.parents) if (p/'paper_new2.md').exists())
out = root/'results/paper_new2'
cases = pd.read_csv(out/'case_audit.csv',float_precision='round_trip')
public = pd.read_csv(out/'public_case_audit.csv')
manual = pd.read_csv(out/'whole_gland_per_case.csv')
cases = cases.merge(manual.drop(columns='group'),on='ID',how='left',validate='1:1')
cases = cases.merge(public[['ID','bosma_S','bosma_I','bosma_contact']],on='ID',how='left',validate='1:1')
cases['group'] = cases.cohort.map(dict(prostatex='ProstateX',toronto_manual='JDMI',picai_RUMC='PI-CAI',
    picai_ZGT='PI-CAI',toronto_surrogate='JDMI Extended',picai_PCNN='PCNN'))
cases['contact'] = (cases.gt_S.eq(True)|cases.gt_I.eq(True)).where(cases.gt_volume_ml.notna(),cases.bosma_contact)
cases['positive'] = cases.outcome.eq('Y')|pd.to_numeric(cases.outcome,errors='coerce').ge(2)
assert cases.outcome_known.equals(cases.outcome.notna())
cuts = [.10,.15,.20]
assert np.array_equal(np.digitize(cuts,cuts),[1,2,3])
for key,method in [('e','clinical'),('a','nnunet274'),('r','gt')]:
    v = cases[method+'_psad']
    cases[key] = pd.Series(np.digitize(v,cuts)).where(v.notna())
    cases[key+'_error'] = cases[method+'_volume_ml']-cases.gt_volume_ml
cases['selective'] = cases.a.where(cases.flag_relative,cases.e)
cases.to_csv(out/'coverage_cases.csv',index=False)
main = cases[cases.group!='PCNN']
ref = main[main.gt_volume_ml.notna()]
print(pd.crosstab(ref[ref.group=='ProstateX'].contact,ref.bosma_contact))

# %% [markdown]
# Compare signed category shifts and paired absolute errors within each stratum.
# %%
groups = ['ProstateX','JDMI','PI-CAI','JDMI Extended','PCNN']
pools = [(g,cases[cases.group==g]) for g in groups]+[('Main',main),('Manual',ref)]
pools += [(g,cases[cases.cohort=='picai_'+g]) for g in ['RUMC','ZGT']]
summary, agreement, recommendations = [],[],[]
for group,pool in pools:
    for edge in ['any',True,False]:
        if edge!='any' and pool.contact.isna().any():
            continue
        subset = pool if edge=='any' else pool[pool.contact.eq(edge)]
        for status in ['all','flagged','unflagged']:
            d = subset if status=='all' else subset[subset.flag_relative.eq(status=='flagged')]
            if d.empty:
                continue
            q = d[d.psad_evaluable]
            delta = d.disagreement_ml
            row = dict(group=group,contact=edge,status=status,n=len(d),
                flags=d.flag_relative.sum(),larger=(delta<0).sum(),
                q1=delta.abs().quantile(.25),median=delta.abs().median(),q3=delta.abs().quantile(.75),
                psa=len(q),lower=(q.a<q.e).sum(),same=(q.a==q.e).sum(),higher=(q.a>q.e).sum())
            for k,cut in enumerate(cuts,1):
                row[f'up{cut}'] = ((q.e<k)&(q.a>=k)).sum()
                row[f'down{cut}'] = ((q.e>=k)&(q.a<k)).sum()
            if d.gt_volume_ml.notna().all():
                x,y = d.e_error.abs(),d.a_error.abs()
                better,worse = (y<x).sum(),(y>x).sum()
                ec,ac = q.e==q.r,q.a==q.r
                gain,loss = (~ec&ac).sum(),(ec&~ac).sum()
                row.update(better=better,worse=worse,ties=(x==y).sum(),e_mae=x.mean(),a_mae=y.mean(),
                    e_rmse=np.sqrt((x*x).mean()),a_rmse=np.sqrt((y*y).mean()),ell=ec.sum(),auto=ac.sum(),
                    gain=gain,loss=loss,closer=((q.a-q.r).abs()<(q.e-q.r).abs()).sum(),
                    further=((q.a-q.r).abs()>(q.e-q.r).abs()).sum(),
                    mcnemar=binomtest(gain,gain+loss).pvalue if gain+loss else 1)
                for label,num,den in [('volume',better,better+worse),('psad',ac.sum(),len(q))]:
                    if den:
                        test = binomtest(num,den)
                        row[label+'_lo'],row[label+'_hi'] = test.proportion_ci()
                        row[label+'_p'] = test.pvalue
                if edge=='any' and status=='all' and group in groups:
                    for method,v in [('Ellipsoid',q.e),('Automated',q.a)]:
                        agreement.append(dict(group=group,method=method,lower=(v<q.r).sum(),exact=(v==q.r).sum(),
                            higher=(v>q.r).sum(),gain=gain,loss=loss,p=row['mcnemar']))
            summary.append(row)
            if edge!='any':
                continue
            b = q[q.pirads_3]
            pos,neg = b.positive,b.outcome_known&~b.positive
            for key in ['e','selective','a','r']:
                if key=='r' and not d.gt_volume_ml.notna().all():
                    continue
                rec,base = b[key]>=2,b.e>=2
                add,remove = rec&~base,base&~rec
                assert rec.sum()==base.sum()+add.sum()-remove.sum()
                tp,tn = (rec&pos).sum(),(~rec&neg).sum()
                recommendations.append(dict(group=group,status=status,method=key,pi3=d.pirads_3.sum(),
                    n=len(b),recommended=rec.sum(),added=add.sum(),removed=remove.sum(),
                    changed_known=((add|remove)&b.outcome_known).sum(),known=b.outcome_known.sum(),
                    tp=tp,pos=pos.sum(),tn=tn,neg=neg.sum(),
                    sensitivity=tp/pos.sum() if pos.any() else np.nan,specificity=tn/neg.sum() if neg.any() else np.nan))
stats = pd.DataFrame(summary)
stats.to_csv(out/'coverage_summary.csv',index=False)
primary = stats[stats.contact.eq('any')]
primary.query("status=='flagged' and group in ['JDMI','ProstateX','Manual']").to_csv(out/'table_3.csv',index=False)
primary[primary.status.eq("flagged")&primary.group.isin(groups[:4])].to_csv(out/'table_4.csv',index=False)
pd.DataFrame(agreement).to_csv(out/'table_A1.csv',index=False)
rates = pd.DataFrame(recommendations)
rates.to_csv(out/'recommendations.csv',index=False)
full = rates[rates.group.isin(groups[:4])&rates.status.eq('all')]
full.iloc[:,:8].to_csv(out/'table_A2.csv',index=False)
full.to_csv(out/'table_A3.csv',index=False)
primary.query("group=='PCNN'").to_csv(out/'table_B1.csv',index=False)
rates.query("group=='PCNN'").to_csv(out/'table_B2.csv',index=False)
print(primary.query("group in ['Main','PCNN','Manual']").iloc[:,:16].to_string(index=False))
print(rates.query("group in ['Main','PCNN'] and status!='unflagged'").to_string(index=False))

# %% [markdown]
# Review the largest absolute discrepancy with contact per site, including
# adjacent slices. Green shows the independent mask and orange the model.
# These local review panels contain no identifiers.
# %%
import matplotlib.pyplot as plt
import nibabel as nib
toronto = pd.read_csv(out/'toronto_volumes.csv').set_index('ID')
indexed = public.set_index('ID')
review = cases[cases.contact.eq(True)].copy()
review = review.loc[review.disagreement_ml.abs().groupby(review.cohort).idxmax()]
review.to_csv(out/'edge_review.csv',index=False)
fig,axes = plt.subplots(len(review),4,figsize=(10,12))
for row,panels in zip(review.itertuples(),axes):
    if row.group=='JDMI':
        path = Path(toronto.at[row.ID,'image_path'])
        reference = path.parent/'wp_axt2_manual.nii.gz'
        prediction = root/'data_internal/hlab20260928/seg_out_Dataset274_raw_3d_fullres_5fold'/f'{row.ID}.nii.gz'
    else:
        data = indexed.loc[row.ID]
        path = root/'data/raw'/data.image
        reference = root/'data/raw'/(data.manual if row.group=='ProstateX' else data.bosma)
        prediction = root/data.prediction
    scan,mask,auto = [np.asarray(nib.as_closest_canonical(nib.load(f)).dataobj) for f in (path,reference,prediction)]
    assert scan.shape==mask.shape==auto.shape
    direction = 1 if mask[:,:,0].any() else -1
    z = 0 if direction==1 else mask.shape[-1]-1
    for ax,i in zip(panels,[z,z+direction,z+2*direction,mask.sum((0,1)).argmax()]):
        ax.imshow(scan[:,:,i].T,cmap='gray',origin='lower',vmin=0,vmax=np.percentile(scan,99.9))
        for m,color in [(mask,'lime'),(auto,'orange')]:
            ax.contour(m[:,:,i].T,levels=[.5],colors=color,linewidths=.8)
        ax.set_title(f'{row.cohort}  z={i}  {row.disagreement_ml:+.1f} mL',fontsize=8)
        ax.axis('off')
fig.tight_layout()
fig.savefig(out/'edge_review.png',dpi=130)
