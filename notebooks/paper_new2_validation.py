# %% [markdown]
# Regression checks use the pre-revision snapshot only for comparison.
# Verify the historical screen from the raw volumes, then check shared
# measurements, source membership and revised recommendations.
# %%
from pathlib import Path
import json
import pandas as pd
import numpy as np

start = Path(globals().get('__file__',Path.cwd())).resolve()
root = next(p for p in (start,*start.parents) if (p/'paper_new2.md').exists())
out = root/'results/paper_new2'
prior = root/'results/paper_new2_baseline/paper_new2'
old = pd.read_csv(prior/'case_audit.csv').set_index('ID')
new = pd.read_csv(out/'case_audit.csv').set_index('ID')
assert old.index.is_unique and new.index.is_unique
for data,limits in [(old,dict(ml=[-14.28,25.74],percent=[-22.70,39.60])),(new,json.loads((out/'screening_limits.json').read_text()))]:
    e,a = data.clinical_volume_ml,data.nnunet274_volume_ml
    diff = e-a
    pct = 100*diff/((e+a)/2)
    flags = ~pct.between(*limits['percent'])
    calibration = data.cohort.isin(['prostatex','toronto_manual'])
    if data is old:
        flags &= ~diff.between(*limits['ml'])
        calibration = data.cohort.eq('prostatex')
        assert flags.equals(data.flag_both)
    else:
        assert set(limits)=={'percent'} and flags.equals(data.flag_relative)
    for col in limits:
        x = (diff if col=='ml' else pct)[calibration]
        assert [round(x.mean()+k*x.std(),2) for k in [-1.96,1.96]]==limits[col]
        assert pd.Series(limits[col]).between(*limits[col]).all()
    main = data[data.cohort!='picai_PCNN']
    b = main[main.pirads_3&main.psa_ng_ml.notna()]
    rec = b.psa_ng_ml/b.clinical_volume_ml>=.15
    auto = b.psa_ng_ml/b.nnunet274_volume_ml>=.15
    selective = rec.where(~flags.loc[b.index],auto)
    counts = [len(main),flags.loc[main.index].sum(),flags[main.index[main.cohort.isin(['prostatex','toronto_manual'])]].sum(),
              len(b),b.outcome_known.sum(),(rec!=selective).sum()]
    print(counts)
    if data is old:
        assert counts==[4711,173,12,852,261,9]
        assert old.cohort.value_counts().to_dict()==dict(prostatex=157,toronto_manual=383,toronto_surrogate=3728,picai_PCNN=315,picai_RUMC=275,picai_ZGT=168)
    else:
        rates = pd.read_csv(out/'recommendations.csv').query("group=='Main' and status=='all'").set_index('method')
        positive = b.outcome.eq('Y')|pd.to_numeric(b.outcome,errors='coerce').ge(2)
        for key,v in [('e',rec),('a',auto),('selective',selective)]:
            c = pd.crosstab(positive[b.outcome_known],v[b.outcome_known])
            assert [c.loc[True,True],c.loc[False,False],v.sum()]==rates.loc[key,['tp','tn','recommended']].tolist()
        assert len(pd.read_csv(out/'table_5.csv'))==counts[-1]
        assert pd.read_csv(out/'figure_3_counts.csv').Total.iloc[:2].tolist()==counts[:2]

shared = old.index.intersection(new.index)
for key in ['clinical_volume_ml','nnunet274_volume_ml','psa_ng_ml','clinical_psad','nnunet274_psad']:
    np.testing.assert_allclose(old.loc[shared,key],new.loc[shared,key],atol=1e-10,rtol=1e-10)
for key in ['pirads_3','outcome_known','outcome']:
    assert old.loc[shared,key].equals(new.loc[shared,key]),key
for name,key in [('whole_gland_per_case','nnunet274_dsc'),('case_audit','gt_volume_ml')]:
    x,y = [pd.read_csv(path/(name+'.csv')).set_index('ID')[key] for path in [prior,out]]
    np.testing.assert_allclose(x.loc[y.dropna().index.intersection(x.index)],y.dropna().loc[y.dropna().index.intersection(x.index)])
for name in ['table_2','table_2_comparisons']:
    x,y = [pd.read_csv(path/(name+'.csv')).query("Cohort=='JDMI'") for path in [prior,out]]
    pd.testing.assert_frame_equal(x,y)
print('shared, added, removed',len(shared),len(new)-len(shared),len(old)-len(shared))
# %% [markdown]
# Independently check the complete-visit ordering, public linkage, archive
# coverage and held-out internal test metrics.
# %%
s = pd.read_csv(out/'public_selection_audit.csv')
p = s[s.cohort!='prostatex']
x = s[(s.cohort=='prostatex')&s.reason.eq('include')]
first = p[p.complete_study_information].sort_values(['patient_id','mri_date','marksheet_row']).groupby('patient_id').head(1)
assert set(first[~first.patient_id.isin(x.patient_id)].name)==set(p[p.reason.eq('include')].name)
assert s[s.reason.eq('include')].patient_id.is_unique
inventory = pd.read_csv(out/'public_case_audit.csv')
assert set(inventory.ID)==set(new[~new.cohort.str.startswith('toronto')].index)
assert inventory.prediction.is_unique and not inventory['empty'].any()
assert set(inventory[inventory.new_run].ID)=={r['id'] for r in json.loads((root/'configs/paper_new2_missing_folds.json').read_text())['testing']}
archive = root/'results/20261105_tile0.8_nomirroring'
log = (archive/'Dataset274_raw_3d_fullres_5fold/prostatex_original_train_mapped/inference.log').read_text()
assert all('done with '+key in log for key in x.ID)
entries = json.loads((root/'configs/picai_test_clinical_folds.json').read_text())
assert {r['id'] for k,v in entries.items() if k.startswith('testing') or 'poor_bosma' in k for r in v}=={f.name[:-7] for f in (archive/'Dataset274_raw_3d_fullres_5fold/picai_test_clinical').glob('*.nii.gz')}
test = pd.read_csv(archive/'tables/per_case_metrics.csv',low_memory=False)
test = test[test.model.str.startswith('Dataset274')&test.cohort.isin(['pooled2_test','pooled2_endorectal_coil'])]
assert len(test)==35 and test.case_id.is_unique
print(test.dsc.mean(),np.sqrt(test.squared_volume_error_ml2.mean()),test.absolute_volume_error_ml.mean())
test.to_csv(out/'internal_test.csv',index=False)

# %% [markdown]
# Compare manuscript rows with exported data and verify the clinical
# denominators and category boundaries independently of the plotting code.
# %%
import csv
import re

paper = (root/'paper_new2.md').read_text()
tables = []
for block in paper.split('\n\n'):
    if block.startswith(('|','+-')):
        rows = [[v.strip() for v in line.strip('|').split('|')] for line in block.splitlines()
                if line.startswith('|') and not re.match(r'^\|\s*[-+:]',line)]
        tables.append(rows[2:] if block.startswith('+-') else rows[1:])
assert len(tables)==10
for index,key in [(0,'1'),(1,'2'),(4,'5')]:
    with (out/f'table_{key}.csv').open() as stream:
        expected = list(csv.reader(stream))[1:]
    assert tables[index]==[[v.replace('²','^2^').replace('-','−') if v.startswith('-') else v.replace('²','^2^')
                            for v in row] for row in expected]
groups = ['ProstateX','JDMI','PI-CAI','JDMI Extended']
stats = pd.read_csv(out/'coverage_summary.csv')
flags = stats.query("contact=='any' and status=='flagged'").set_index('group')
all_rows = stats.query("contact=='any' and status=='all'").set_index('group')
for i,g in enumerate(groups):
    f = flags.loc[g]
    n = all_rows.at[g,'n']
    assert tables[3][i]==[g,f'{f.n}/{n:,} ({100*f.n/n:.1f})',*map(str,[f.psa,f.lower,f.same,f.higher,f['down0.15'],f['up0.15']])]
    if i<2:
        assert tables[2][i]==[g,f'{f.n}/{n}',f'{f.better:.0f}/{f.n}',f'{f.e_mae:.2f} → {f.a_mae:.2f}',
            f'{f.e_rmse:.2f} → {f.a_rmse:.2f}',f'{f.ell:.0f}/{f.psa}',f'{f.auto:.0f}/{f.psa}']
for row,t in zip(pd.read_csv(out/'table_A1.csv').itertuples(),tables[5],strict=True):
    n = row.lower+row.exact+row.higher
    assert t==[row.group,row.method,str(row.lower),f'{row.exact}/{n} ({100*row.exact/n:.1f})',str(row.higher),
               *([str(row.gain),str(row.loss)] if row.method=='Automated' else ['—','—'])]
rates = pd.read_csv(out/'recommendations.csv').set_index(['group','status','method']).sort_index()
for i,g in enumerate(groups):
    a = rates.loc[g,'all','a']
    assert tables[6][i]==[g,str(int(a.n)),*[str(int(rates.at[(g,'all',m),'recommended'])) if (g,'all',m) in rates.index else '—'
        for m in ['r','e','a']],str(int(a.added)),str(int(a.removed))]
    assert tables[7][i]==[g,*[f"{rates.at[(g,'all',m),k]:.0f}/{rates.at[(g,'all',m),den]:.0f}" if (g,'all',m) in rates.index else '—'
        for k,den in [('tp','pos'),('tn','neg')] for m in ['r','e','a']]]
for i,(label,status) in enumerate([('Flagged','flagged'),('Entire cohort','all')]):
    f = (flags if i==0 else all_rows).loc['PCNN']
    assert tables[8][i]==[label,str(f.n),str(f.lower),str(f.same),str(f.higher),
        *[f"{f['up'+k]} / {f['down'+k]}" for k in ['0.1','0.15','0.2']]]
    for j,(key,name) in enumerate([('e','Ellipsoid'),('a','Automated')]):
        b = rates.loc['PCNN',status,key]
        assert tables[9][2*i+j]==[label,name,str(int(b.n)),str(int(b.recommended)),f'{b.tp:.0f}/{b.pos:.0f}' if b.pos else '—',f'{b.tn:.0f}/{b.neg:.0f}']
assert np.array_equal(np.searchsorted([.10,.15,.20],[.10,.15,.20],side='right'),[1,2,3])
assert not new.loc[new.psa_ng_ml.isna(),'psad_evaluable'].any()
points = pd.read_csv(out/'figure_1_2_points.csv')
assert len(points)==len(main) and points.highlight.sum()==main.flag_relative.sum()
assert len(pd.read_csv(out/'figure_4_cases.csv'))==points.dropna(subset=['gt_volume_ml']).highlight.sum()
print('All ten manuscript tables and figure denominators verified.')

# %% [markdown]
# Quantify changes in allocation and contact without using either for selection.
# %%
restored = x[x.assignment.eq('excluded_due_to_boundary_contact')]
removed = old.index.difference(new.index)
assert set(removed)==set('picai_'+restored.key[('picai_'+restored.key).isin(old.index)])
assert set(x.ID)==set(inventory.loc[inventory.cohort.eq('prostatex'),'ID'])
linkage = pd.read_csv(root/'results/paper_new_results/prostatex_linkage_audit.csv')
assert set(linkage[linkage.selected].ID)==set(old[old.cohort.eq('prostatex')].index)
pairs = inventory[inventory.cohort.eq('prostatex')]
assert set(pairs[pairs.gt_contact.eq(True)].ID)==set(restored.ID)
cross = pd.crosstab(pairs.gt_contact,pairs.bosma_contact)
cross.to_csv(out/'prostatex_contact_comparison.csv')
scores = pd.read_csv(out/'whole_gland_per_case.csv').set_index('ID')
contact = scores.gt_S|scores.gt_I
print('Previously flagged JDMI with contact',contact.loc[old[old.cohort.eq('toronto_manual')&old.flag_both].index].sum())
print('Restored ProstateX, complete, formerly in PI-CAI',len(restored),restored.complete_study_information.sum(),len(removed))
print('Added PI-CAI including PCNN by historical assignment')
print(inventory[inventory.ID.str.startswith('picai_')&~inventory.ID.isin(old.index)].assignment.value_counts())
assert not inventory.patient_id.duplicated().any()
assert not new.nnunet274_volume_ml.le(0).any()
toronto = pd.read_csv(out/'toronto_volumes.csv')
assert toronto.amrn.is_unique and toronto.aano.is_unique
years = toronto.ID.str.split('_').str[2].str[:4].astype(int)
print('Toronto date range',years.min(),years.max())
print('Toronto PSA suppressed',toronto.ignore_psa.sum())
