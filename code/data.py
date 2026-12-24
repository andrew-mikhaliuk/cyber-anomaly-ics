import sys,urllib.request,hashlib,zipfile,csv,zlib
from pathlib import Path
root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
rows=[]
with zipfile.ZipFile(root/'hai.zip','w',compression=zipfile.ZIP_STORED) as z:
 for r in csv.DictReader(open('archive/source_file_checksums.csv')):
  name=r['name']
  if not name.startswith('hai-23.05/'):continue
  f=root/name;f.parent.mkdir(exist_ok=True)
  if not f.exists():
   host='media.githubusercontent.com/media'
   url='https://'+host+'/icsdataset/hai/master/'+name
   print(url,flush=True)
   tmp=f.with_suffix('.part');urllib.request.urlretrieve(url,tmp)
   if hashlib.sha256(tmp.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(name)
   tmp.rename(f)
  data=f.read_bytes()
  got=[name,str(len(data)),format(zlib.crc32(data),'08x'),hashlib.sha256(data).hexdigest()]
  assert got==list(r.values()),name
  rows.append(got);print('PASS',*got);z.write(f,name)
assert len(rows)==10
