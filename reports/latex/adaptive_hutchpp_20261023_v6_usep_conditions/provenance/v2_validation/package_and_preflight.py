"""Package/rebuild the notation edition without altering historical evidence."""
from pathlib import Path
import hashlib,json,os,subprocess,tempfile,zipfile,shutil
import pypdfium2 as pdfium
S=Path(__file__).resolve().parents[1];W=S.parents[4]
D=W/'deliverables/UROP_Final_Deliverables_20261022_Negative_U_Integrated_v2_Notation';D.mkdir(exist_ok=True)
Z=D/'Adaptive_Hutchpp_20261022_v2_Notation_Editable_Source.zip'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def files():
 out=[]
 for p in sorted(S.rglob('*')):
  if not p.is_file():continue
  r=p.relative_to(S)
  if 'rendered_pages' in r.parts or '__pycache__' in r.parts or '.DS_Store' in r.parts:continue
  if p.parent==S and p.suffix in {'.aux','.log','.out','.toc','.fls','.fdb_latexmk','.blg','.synctex.gz'}:continue
  out.append(p)
 return out
# The manifest excludes only itself; final delivery checksums are external.
manifest={str(p.relative_to(S)):sha(p) for p in files() if p.name!='PORTABLE_MANIFEST.json'}
(S/'PORTABLE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(Z,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files():z.write(p,str(p.relative_to(S.parent)))
with zipfile.ZipFile(Z) as z:
 assert z.testzip() is None
 tmp=Path(tempfile.mkdtemp(prefix='urop_v2_portable_',dir='/private/tmp'));z.extractall(tmp)
T=tmp/S.name
for ext in ['pdf','aux','bbl','blg','log','out','toc','fls','fdb_latexmk']:(T/('main.'+ext)).unlink(missing_ok=True)
env=os.environ.copy();env.update({'LANG':'C','LC_ALL':'C','VARTEXFONTS':'/private/tmp/urop-legend-texfonts','TEXMFVAR':'/private/tmp/urop-legend-texmf-var'})
with (D/'PORTABLE_BUILD.log').open('w') as f:
 subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=T,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
orig=pdfium.PdfDocument(str(S/'main.pdf'));rebuilt=pdfium.PdfDocument(str(T/'main.pdf'));assert len(orig)==len(rebuilt)==74
pages=[]
for i in range(len(orig)):
 a,b=orig[i],rebuilt[i];ta=a.get_textpage().get_text_range();tb=b.get_textpage().get_text_range();assert ta==tb,('text',i+1)
 pa,pb=a.render(scale=96/72).to_pil(),b.render(scale=96/72).to_pil();ha=hashlib.sha256(pa.tobytes()).hexdigest();hb=hashlib.sha256(pb.tobytes()).hexdigest();assert ha==hb,('pixels',i+1)
 pages.append({'page':i+1,'text_equal':True,'pixels_96dpi_equal':True,'pixel_sha256':ha})
log=(T/'main.log').read_text();assert not any(x in log for x in ['Overfull','undefined','multiply defined'])
read=json.loads((T/'PORTABLE_MANIFEST.json').read_text());manifest_matches=all(sha(T/p)==h for p,h in read.items() if p!='main.pdf')
assert manifest_matches
r={'date':'2026-10-22','status':'PASS','pdf_sha256':sha(S/'main.pdf'),'archive_sha256_at_this_preflight':sha(Z),'archive_entries':len(files()),'all_manifest_files_match_before_rebuild':True,'extracted_directory':str(T),'fresh_latexmk_build':True,'no_network_or_figure_regeneration':True,'page_count':74,'page_text_and_pixel_matches':pages,'zero_overfull_or_unresolved':True,'included_BibTeX_and_assets':True,'archive_integrity':True,'no_new_Lean_build_or_experiments':True}
(S/'validation/PORTABLE_PREFLIGHT.json').write_text(json.dumps(r,indent=2)+'\n')
print('PASS fresh extracted build:',len(pages),'pages text/pixel-identical;',len(files()),'files;',T)
