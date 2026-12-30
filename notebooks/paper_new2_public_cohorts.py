# %% [markdown]
# Reconstruct clinical eligibility before consulting historical assignments or masks.
# %%
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

start = Path(globals().get('__file__', Path.cwd())).resolve()
REPO_ROOT = next(p for p in (start,*start.parents) if (p/'configs/pooled2_folds.json').exists())
out = REPO_ROOT/'results/paper_new2'
out.mkdir(exist_ok=True)
cfg = REPO_ROOT/'configs'
DATA_ROOT = (REPO_ROOT / 'data/raw').resolve()
PICAI_ROOT = DATA_ROOT / 'zenodo/picai'
MARKSHEET_PATH = PICAI_ROOT / 'picai_labels/clinical_information/marksheet.csv'
IMAGE_INDEX_PATH = PICAI_ROOT / 'record-6624726/images_nii.csv'
BOSMA_ROOT = PICAI_ROOT / 'picai_labels/anatomical_delineations/whole_gland/AI/Bosma22b'
marksheet = pd.read_csv(MARKSHEET_PATH)
images = pd.read_csv(IMAGE_INDEX_PATH)
assert not marksheet.empty, 'Empty marksheet'
assert not marksheet[['patient_id', 'study_id', 'center']].isna().any().any()
assert not marksheet.duplicated(['patient_id', 'study_id']).any(), 'Duplicate marksheet keys'
assert images['ID'].notna().all() and images['ID'].is_unique, 'Invalid image-index IDs'
audit = marksheet.copy()
audit['marksheet_row'] = np.arange(len(audit))
audit['ID'] = audit['patient_id'].astype(str) + '_' + audit['study_id'].astype(str)
audit['visit_date'] = pd.to_datetime(audit['mri_date'], errors='raise')
assert audit['visit_date'].notna().all(), 'Missing MRI date'

# %% [markdown]
# ## Assess clinical completeness independently on each visit

# %%
for column, flag, allowed in [
    ('lesion_PIRADS', 'has_numeric_pirads', range(1, 6)),
    ('lesion_ISUP', 'has_lesion_isup', range(6)),
]:
    flags = []
    for value in audit[column]:
        tokens = [] if pd.isna(value) else [
            token.strip() for token in str(value).split(',')
            if token.strip().upper() not in {'', 'N/A', 'NA', 'NAN'}
        ]
        scores = pd.to_numeric(pd.Series(tokens, dtype='string'), errors='coerce')
        flags.append(bool(tokens) and bool(scores.notna().all() and scores.isin(allowed).all()))
    audit[flag] = flags

gleason_flags = []
for value in audit['lesion_GS']:
    tokens = [] if pd.isna(value) else [
        token.strip() for token in str(value).split(',')
        if token.strip().upper() not in {'', 'N/A', 'NA', 'NAN'}
    ]
    valid = bool(tokens)
    for token in tokens:
        parts = token.split('+')
        try:
            valid = valid and len(parts) == 2 and all(int(part) in range(6) for part in parts)
        except ValueError:
            valid = False
    gleason_flags.append(valid)
audit['has_lesion_gleason'] = gleason_flags
audit['has_biopsy_type'] = audit['histopath_type'].fillna('').str.contains('Bx', regex=False)
audit['has_case_isup'] = pd.to_numeric(audit['case_ISUP'], errors='coerce').isin(range(6))
audit['has_biopsy_results'] = (
    audit['has_biopsy_type'] & audit['has_case_isup']
    & (audit['has_lesion_isup'] | audit['has_lesion_gleason'])
)
audit['clinical_volume_ml'] = pd.to_numeric(audit['prostate_volume'], errors='coerce')
audit_psa = pd.to_numeric(audit['psa'], errors='coerce')
audit['has_valid_clinical_volume'] = (
    np.isfinite(audit['clinical_volume_ml']) & audit['clinical_volume_ml'].gt(0)
)
audit['has_valid_psa'] = np.isfinite(audit_psa) & audit_psa.gt(0)
audit['complete_study_information'] = (
    audit['has_valid_clinical_volume'] & audit['has_valid_psa']
    & audit['has_numeric_pirads'] & audit['has_biopsy_results']
)

# %% [markdown]
# Link original ProstateX scans only through unique study mappings.
# %%
px = DATA_ROOT/'github/prostatex_masks/index.csv'
mapping = PICAI_ROOT/'picai_labels/additional_resources/ProstateX-mapping.json'
links = pd.DataFrame([(k.split('_')[0],v) for k,v in json.loads(mapping.read_text()).items()], columns=['ID','key'])
x = pd.read_csv(px)
x['links'] = x.ID.map(links.ID.value_counts()).fillna(0)
x = x.merge(links.drop_duplicates('ID',keep=False),how='left').merge(
    audit.rename(columns={'ID':'key'}),on='key',how='left',validate='many_to_one')
x['reason'] = np.select([x.links.eq(0),x.links.gt(1),x.patient_id.isna(),~x.has_valid_clinical_volume.eq(True)],
    ['unmapped','ambiguous','missing visit','invalid volume'],'include')
x['image'] = 'github/prostatex_masks/'+x.t2
x['manual'] = 'github/prostatex_masks/'+x.label_wg
x['cohort'] = 'prostatex'
x['name'] = x.ID
eligible = x.loc[x.reason.eq('include')]
oldx = cfg/'rumcnotprostatexnoclinical_folds.json'
legacy = json.loads(oldx.read_text())
x['assignment'] = x.ID.map({r['id']:s for s in ['testing','excluded_due_to_boundary_contact'] for r in legacy[s]})
assert set(eligible.ID)==set(x.dropna(subset=['assignment']).ID)

# %% [markdown]
# Choose the first complete visit, then remove mapped ProstateX patients.
# %%
p = audit.merge(images[['ID','t2']],on='ID',how='left',validate='one_to_one')
p['key'] = p.ID
p['image'] = 'zenodo/picai/record-6624726/'+p.t2
p['name'] = 'picai_'+p.ID
p['cohort'] = 'picai_'+p.center
p['overlap'] = p.patient_id.isin(eligible.patient_id)
first = p[p.complete_study_information].sort_values(['visit_date','marksheet_row']).drop_duplicates('patient_id')
p['first_complete'] = p.ID.isin(first.ID)
p['reason'] = np.select([~p.complete_study_information,~p.first_complete,p.overlap],['incomplete','later visit','ProstateX'],'include')
history = REPO_ROOT/'results/picai_test_clinical/selection_audit.csv'
past = pd.read_csv(history).set_index('ID')
assert p.ID.map(past.complete_study_information).equals(p.complete_study_information)
p['assignment'] = p.ID.map(past.assignment)
all_rows = pd.concat([x,p],ignore_index=True)
all_rows['bosma'] = str(BOSMA_ROOT.relative_to(DATA_ROOT))+'/'+all_rows.key+'.nii.gz'
all_rows.to_csv(out/'public_selection_audit.csv',index=False)
flow = all_rows.groupby(['cohort','reason']).size()
print(flow)
flow.to_csv(out/'public_cohort_flow.csv',header=['n'])
selected = all_rows[all_rows.reason.eq('include')].copy()
assert selected.patient_id.is_unique and selected.name.is_unique

# %% [markdown]
# Inventory archived predictions and isolate the set requiring new inference.
# %%
model = 'Dataset274_raw_3d_fullres_5fold'
archive = REPO_ROOT/'results/20261105_tile0.8_nomirroring'/model
bundle = REPO_ROOT/'bundles'/model
training = cfg/'pooled2_folds.json'
train = json.loads(training.read_text())['training']
assert len(train)==json.loads((bundle/'models/dataset.json').read_text())['numTraining']
assert not set(r['image'] for r in train)&set(selected.image)
assert not any('picai' in r['image'].lower() or 'prostatex' in r['image'].lower() for r in train)
inputs = [training,history,oldx,px,mapping,MARKSHEET_PATH,IMAGE_INDEX_PATH,bundle/'scripts/infer.py',*bundle.glob('models/*.json'),*bundle.glob('models/fold_*/checkpoint_final.pt'),bundle/'models/postprocessing.pkl']
inputs.extend([bundle/'metadata.json',cfg/'picai_test_clinical_folds.json',archive/'prostatex_original_train_mapped/inference.log'])
model_info = json.loads((bundle/'metadata.json').read_text())
assert model_info['folds']==list(range(5)) and model_info['inference_checkpoint']=='checkpoint_final.pt'
for folder in ['prostatex_original_train_mapped','picai_test_clinical']:
    config = archive/folder/'inference_config.json'
    meta = json.loads(config.read_text())
    assert meta['folds']==list(range(5))
    inputs.append(archive/folder/'infer.py')
    if folder=='picai_test_clinical': assert (archive/folder/'infer.py').read_bytes()==(bundle/'scripts/infer.py').read_bytes()
    inputs.extend([config,archive/folder/'inference_command.txt'])
manifest, missing, paths = [],[],[]
for r in selected.itertuples():
    assert (DATA_ROOT/r.image).is_file()
    entry = dict(id=r.name,image=r.image)
    manifest.append(entry)
    path = archive/('prostatex_original_train_mapped' if r.cohort=='prostatex' else 'picai_test_clinical')/(r.name+'.nii.gz')
    if not path.exists():
        missing.append(entry)
        path = out/'inference'/model/path.name
    paths.append(str(path.relative_to(REPO_ROOT)))
selected['prediction'] = paths
selected['new_run'] = selected.name.isin([r['id'] for r in missing])
selected.to_csv(out/'public_prediction_inventory.csv',index=False)
print(len(missing),selected.groupby(['assignment','new_run']).size())
for name, rows in [('public',manifest),('missing',missing)]:
    file = cfg/f'paper_new2_{name}_folds.json'
    file.write_text(json.dumps(dict(testing=rows),indent=2)+'\n')
    inputs.append(file)
(out/'public_inputs.json').write_text(json.dumps({str(f.relative_to(REPO_ROOT)):hashlib.file_digest(f.open('rb'),'sha256').hexdigest() for f in inputs},indent=2))
