"""Audit the exact portfolio allowlist; never reads the external course dataset."""
from pathlib import Path
import base64,csv,hashlib,io,json,re,subprocess
import nbformat
from PIL import Image
R=Path(__file__).resolve().parents[1]
def main():
 files=(R/'release_allowlist.txt').read_text().splitlines()
 assert len(files)==len(set(files))
 secrets=[r'gh[pousr]_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{30,}',r'AKIA[A-Z0-9]{16}',r'-----BEGIN '+r'(?:RSA |EC |OPENSSH )?PRIVATE KEY-----']
 for name in files:
  p=R/name;assert p.is_file(),name
  assert not p.is_symlink(),name
  assert p.suffix.lower() not in {'.zip','.gz','.pkl','.pickle','.joblib','.parquet','.npy','.npz','.pptx','.docx'},name
  assert p.name.lower() not in {'client.csv','record.csv'},name
  if p.suffix in {'.py','.md','.txt','.csv','.json','.svg','.ipynb'}:
   s=p.read_text()
   if p.suffix=='.ipynb':
    scan=json.loads(s)
    for cell in scan['cells']:
     for output in cell.get('outputs',[]):
      for key in list(output.get('data',{})):
       if key.startswith('image/'):output['data'].pop(key)
    s=json.dumps(scan)
   for pattern in secrets:assert not re.search(pattern,s),(name,'secret pattern')
   assert ('/'+'Users'+'/') not in s,(name,'private absolute path')
  if p.suffix=='.csv':
   cols=next(csv.reader(p.open()),[])
   assert not any(c.lower() in {'customer_id','customerid'} for c in cols),name
  if p.suffix=='.ipynb':
   n=nbformat.read(p,as_version=4);nbformat.validate(n)
   for c in n.cells:
    assert not c.get('attachments'),name
    for o in c.get('outputs',[]):
     assert o.output_type!='error',name
     if 'image/png' in o.get('data',{}):
      im=Image.open(io.BytesIO(base64.b64decode(o.data['image/png'])));im.verify()
  if p.suffix=='.png':
   with Image.open(p) as im:im.verify()
  if p.suffix=='.pdf':
   from pypdf import PdfReader
   d=PdfReader(p);assert len(d.pages)==15
   assert not d.attachments
   for page in d.pages:
    assert not page.get('/Annots')
    xs=page['/Resources']['/XObject'];assert len(xs)==1
    assert all(v.get_object()['/Subtype']=='/Image' for v in xs.values())
 manifest=list(csv.DictReader((R/'publication_manifest.csv').open()))
 for row in manifest:
  if row['sha256']:assert hashlib.sha256((R/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
 if '--staged' in __import__('sys').argv:
  staged=subprocess.check_output(['git','diff','--cached','--name-only','--diff-filter=ACMR'],cwd=R,text=True).splitlines()
  assert set(staged)==set(files)-{'LICENSE'},'Staged files differ from allowlist'
  for name in staged:
   blob=subprocess.check_output(['git','show',':'+name],cwd=R)
   assert hashlib.sha256(blob).digest()==hashlib.sha256((R/name).read_bytes()).digest(),(name,'staged content differs')
  assert not subprocess.check_output(['git','diff','--cached','--name-only','--diff-filter=D'],cwd=R,text=True).strip()
 print(f'PASS: {len(files)} explicitly allowlisted files; notebook/image integrity, restricted file, path and secret-pattern checks passed.')
if __name__=='__main__':main()
