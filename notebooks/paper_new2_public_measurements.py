# %% [markdown]
# Measure whole glands on native grids. Auxiliary Bosma contact on mapped
# PI-CAI scans is compared at examination level only, never voxel by voxel.
# %%
from pathlib import Path
from itertools import product
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import nibabel as nib
import numpy as np
import pandas as pd

start = Path(globals().get('__file__', Path.cwd())).resolve()
root = next(p for p in (start,*start.parents) if (p/'paper_new2.md').exists())
out = root/'results/paper_new2'
raw = root/'data/raw'
d = pd.read_csv(out/'public_prediction_inventory.csv',float_precision='round_trip')
missing = d.loc[~d.prediction.map(lambda f:(root/f).is_file()),'name']
assert missing.empty, missing
runs = {}
for directory in {Path(f).parent for f in d.prediction}:
    meta = json.loads((root/directory/'inference_config.json').read_text())
    args = meta['arguments']
    assert meta['folds']==list(range(5)) and args['tile_step_size']==.8
    assert args['use_gaussian'] and not args['use_mirroring'] and args['checkpoint_name']=='checkpoint_final.pt'
    assert json.loads((root/directory/'dataset.json').read_text())['labels']=={'background':0,'class1':1}
    runs[str(directory)] = meta
runs['Toronto'] = 'Historical masks lack inference_config.json. Runtime options cannot be independently verified.'
runs['PI-CAI'] = 'Archive contains exactly the 874 original testing cases and six later Bosma exclusions, including 10096_1000096 and 11050_1001070. See validation notebook.'
runs['limitations'] = ('Archived settings are directory-level evidence. ProstateX metadata names external_testing. '
    'Current historical split files cannot certify individual archived run membership or checkpoint hashes.')
(out/'public_prediction_provenance.json').write_text(json.dumps(runs,indent=2))

# %% [markdown]
# Validate geometry and report edge contact independently on each grid.
# %%
def measure(r):
    source = nib.load(raw/r.image)
    assert source.header.get_xyzt_units()[0]=='mm'
    corners = np.array(list(product(*[(0,n-1) for n in source.shape])))
    result = {}
    masks = {}
    files = {'nnunet274':root/r.prediction,'bosma':raw/r.bosma}
    if r.cohort=='prostatex':
        files['gt'] = raw/r.manual
    for key,path in files.items():
        if key=='bosma' and not path.exists():
            continue
        img = nib.load(path)
        assert img.header.get_xyzt_units()[0]=='mm' and len(img.shape)==3
        axes = nib.aff2axcodes(img.affine)
        spacing = nib.affines.voxel_sizes(img.affine)
        np.testing.assert_allclose(spacing,img.header.get_zooms(),rtol=1e-4)
        if key!='bosma' or r.cohort!='prostatex':
            assert img.shape==source.shape and axes==nib.aff2axcodes(source.affine)
            error = np.linalg.norm(nib.affines.apply_affine(img.affine-source.affine,corners),axis=1).max()
            assert error<=.5, (r.name,key,error)
            result[key+'_corner_mm'] = error
        mask = np.asarray(img.dataobj)
        assert np.array_equal(mask,mask==1), (r.name,key)
        masks[key] = mask==1
        axis = next(i for i,v in enumerate(axes) if v in ('S','I'))
        for face in ['S','I']:
            result[key+'_'+face] = mask.take(-1 if axes[axis]==face else 0,axis).any()
        result[key+'_contact'] = result[key+'_S'] or result[key+'_I']
        result[key+'_volume_ml'] = np.count_nonzero(mask)*abs(np.linalg.det(img.affine[:3,:3]))/1000
        result[key+'_sha256'] = hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
    if 'gt' in masks:
        a,b = masks['gt'],masks['nnunet274']
        assert a.any()
        result['nnunet274_dsc'] = 2*(a&b).sum()/(a.sum()+b.sum())
    return result

with ThreadPoolExecutor(6) as pool:
    measurements = pd.DataFrame(pool.map(measure,d.itertuples(index=False)))
d = pd.concat([d,measurements],axis=1)
d['ID'] = d.name
d['empty'] = d.nnunet274_volume_ml.eq(0)
d.to_csv(out/'public_measurements.csv',index=False)
print(d[['empty','gt_contact','bosma_contact','nnunet274_contact']].eq(True).groupby(d.cohort).sum())
assert not d['empty'].any()
d[d.cohort.eq('prostatex')].to_csv(out/'public_manual_metrics.csv',index=False)

# %% [markdown]
# Calibration follows Toronto linkage in the overlap notebook.
# %%
e,a = d.clinical_volume_ml,d.nnunet274_volume_ml
d['disagreement_ml'] = e-a
d['disagreement_percent'] = 200*(e-a)/(e+a)
d['psa_ng_ml'] = d.psa.where(d.has_valid_psa)
for method in ['gt','clinical','nnunet274']:
    d[method+'_psad'] = d.psa_ng_ml/d[method+'_volume_ml']
d['psad_evaluable'] = d.psa_ng_ml.notna()
scores = d.lesion_PIRADS.str.split(',').explode()
d['maximum_pirads'] = pd.to_numeric(scores,errors='coerce').groupby(level=0).max()
d['pirads_3'] = d.maximum_pirads.eq(3)
d['outcome'] = d.case_ISUP.where(d.has_case_isup)
d['outcome_known'] = d.outcome.notna()
d['outcome_definition'] = 'ISUP grade group (csPCa ≥2)'
d['reference'] = np.where(d.gt_volume_ml.notna(),'Manual whole-gland segmentation','Unavailable')
d.to_csv(out/'public_case_audit.csv',index=False)
