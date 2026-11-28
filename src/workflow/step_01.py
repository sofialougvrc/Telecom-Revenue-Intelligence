from pathlib import Path
import os,sys,tempfile,hashlib,json,platform,importlib.metadata as metadata
from IPython.display import display,HTML,Markdown,Image
DATASET_PATH = None  # Optional: original course ZIP path; no author-specific path is required.
ROOT=Path.cwd().resolve()
configured=DATASET_PATH or os.environ.get('COMPANY_A_DATASET')
if configured:
    DATASET_FILE=Path(configured).expanduser().resolve()
else:
    candidates=[p for p in list((ROOT/'data').glob('*.zip'))+list(ROOT.glob('*.zip')) if hashlib.sha256(p.read_bytes()).hexdigest()=='88d34730eca68789734477a5adc05067d41435b414fbaca53cf5c9e5ed7181c7']
    if len(candidates)!=1:raise FileNotFoundError('Place the original course ZIP beside this notebook, or set DATASET_PATH / COMPANY_A_DATASET. No prior analytical artifacts are needed.')
    DATASET_FILE=candidates[0]
assert DATASET_FILE.is_file()
ORIGINAL_ARCHIVE_HASH=hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest()
assert ORIGINAL_ARCHIVE_HASH=='88d34730eca68789734477a5adc05067d41435b414fbaca53cf5c9e5ed7181c7'
RUN_BASE=ROOT/'local_runs'
RUN_BASE.mkdir(exist_ok=True)
scratch=tempfile.TemporaryDirectory(prefix='companyA_reproduced_',dir=RUN_BASE)
WORK=Path(scratch.name)
AUDIT=WORK/'audit';EDA=WORK/'eda';MODEL=WORK/'model';COMMERCIAL=WORK/'concession';DIAGNOSTIC=WORK/'diagnostic'
for p in [AUDIT,EDA,MODEL,COMMERCIAL,DIAGNOSTIC]:p.mkdir()
os.environ['RELAY_ARCHIVE']=str(DATASET_FILE)
os.environ['RELAY_OUTPUT']=str(AUDIT);os.environ['RELAY_PHASE_OUTPUT']=str(EDA)
os.environ['RELAY_MODEL_OUTPUT']=str(MODEL);os.environ['RELAY_COMMERCIAL_OUTPUT']=str(COMMERCIAL)
os.environ['RELAY_DIAGNOSTIC_OUTPUT']=str(DIAGNOSTIC);os.environ['RELAY_DIAGNOSTIC_ASSETS']=str(DIAGNOSTIC)
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('LOKY_MAX_CPU_COUNT','2')
packages=['numpy','pandas','scipy','scikit-learn','lightgbm','xgboost','matplotlib','python-docx','threadpoolctl']
ENVIRONMENT={'python':sys.version,'platform':platform.platform(),'packages':{p:metadata.version(p) for p in packages}}
display(ENVIRONMENT)
print('Only external analytical input: the original course ZIP. All other inputs are generated in this run.')

