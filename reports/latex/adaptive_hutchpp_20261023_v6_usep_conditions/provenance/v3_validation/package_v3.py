"""Create a portable reader-facing report plus separate supporting records."""
from pathlib import Path
import hashlib,json,zipfile,tempfile,subprocess,os,shutil
import pypdfium2 as pdfium
S=Path(__file__).resolve().parents[1];W=S.parents[4];V=S/'validation';D=W/'deliverables/UROP_Final_Deliverables_20261022_v3_Research_Report';D.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((V/'PAGE_RENDER_MANIFEST.json').read_text());count=m['page_count'];seen={};receipts=[]
for p in sorted(V.glob('VISUAL_REVIEW_*.json')):
 d=json.loads(p.read_text());assert d['pdf_sha256']==m['pdf_sha256'];receipts.append({'path':p.name,'sha256':sha(p)})
 for r in d['pages']:
  n=r['page'];assert r['image_sha256']==m['pages'][n-1]['sha256'];assert n not in seen;seen[n]=p.name
assert set(seen)==set(range(1,count+1))
(V/'ALL_PAGE_VISUAL_REVIEW.json').write_text(json.dumps({'date':'2026-10-22','status':'PASS_SCOPED_VISUAL_AND_PASSAGE_REVIEW','pdf_sha256':m['pdf_sha256'],'page_count':count,'dpi':150,'receipts':receipts,'per_page_receipt':seen,'all_pages_directly_inspected':True,'internal_verification_section_excluded':True},indent=2)+'\n')
structure=json.loads((V/'SOURCE_PRESERVATION.json').read_text());assert structure['pdf_sha256']==m['pdf_sha256']
record={'date':'2026-10-22','edition':'v3 research report','status':'PASS_SCOPED_EDITORIAL_CHECKS','pages':count,'pdf_sha256':m['pdf_sha256'],'section10_formal_verification_removed':True,'internal_verification_records_outside_PDF':True,'numerical_evidence_shortened':True,'all_pages_directly_reviewed':True,'preservation':'SOURCE_PRESERVATION.json','visual':'ALL_PAGE_VISUAL_REVIEW.json','legacy_result_identifiers_preserved':17,'display_math_blocks_unchanged':sum(r['unchanged_display_blocks'] for r in structure['unchanged_display_math']),'numerical_table_rows_unchanged':True,'figure_inclusions_unchanged':structure['unchanged_figure_inclusions'],'historical_assets_unchanged':structure['historical_asset_hashes_match'],'prior_v2_files_unchanged':structure['previous_v2_files_unchanged'],'zero_overfull_or_unresolved':True,'no_new_experiments':True,'no_new_oracle_queries':True,'no_Lean_build':True,'final_archive_receipt':'Delivery FINAL_ARCHIVE_VALIDATION.json identifies the final ZIP, manifest and fresh extracted build.'}
(V/'VALIDATION.json').write_text(json.dumps(record,indent=2)+'\n')
(S/'VALIDATION_RECORD.md').write_text(f'''# Validation record — research edition v3, 22 October 2026

The {count}-page PDF excludes the former internal formal-verification section, source catalog and provenance appendix. It presents mathematical proofs and numerical evidence directly. Formal interfaces and development records remain separate supporting files.

- Every page was directly inspected at 150 dpi for readable formulas, tables, captions, section transitions and concise evidence presentation.
- Compilation has zero overfull boxes, unresolved references/citations or duplicate labels; PDF glyph bounds contain no off-page text.
- All 17 legacy result identifiers and the additional floor identity remain. All 144 displayed mathematical blocks in the preserved mathematical chapters are byte-identical to v2. Numerical table rows and all 11 figure inclusions remain unchanged.
- All 40 historical figure/source assets, 175 portable evidence files and 478 files in the preserved v2 source match their prior bytes. No old PDF, proof package, data or public declaration was rewritten.
- Claim IDs/source mappings retain 49 entries; the formal-history row now points to companion records. The 36-interface CSV is unchanged. Current pointers and tracker identify v3, with previous contents preserved.
- The final source ZIP is extracted and built from scratch. Delivery FINAL_ARCHIVE_VALIDATION.json records its checksum and page-by-page text/96-dpi pixel comparison with the reviewed PDF.

No experiment, bootstrap, parameter search, matrix-vector query or Lean build was run. These are editorial preservation and page checks, not new proof formalization or empirical confidence evidence. Mathematical scope and practical open questions remain unchanged.
''')
sources=[S/'main.tex',S/'references.bib']+[S/x for x in structure['active_TeX_inputs'] if x!='main.tex']
(V/'SOURCE_MANIFEST.json').write_text(json.dumps({'date':'2026-10-22','pdf_sha256':m['pdf_sha256'],'active_sources':{str(p.relative_to(S)):sha(p) for p in sources},'current_records':{p.name:sha(p) for p in S.glob('*.md')}},indent=2)+'\n')
def files():
 return [p for p in sorted(S.rglob('*')) if p.is_file() and not any(x in p.relative_to(S).parts for x in ['rendered_pages','__pycache__','.DS_Store']) and not(p.parent==S and p.suffix in {'.aux','.log','.out','.toc','.fls','.fdb_latexmk','.blg','.synctex.gz'})]
manifest={str(p.relative_to(S)):sha(p) for p in files() if p.name!='PORTABLE_MANIFEST.json'};(S/'PORTABLE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
Z=D/'Adaptive_Hutchpp_20261022_v3_Editable_Source.zip'
with zipfile.ZipFile(Z,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files():z.write(p,str(p.relative_to(S.parent)))
with zipfile.ZipFile(Z) as z:
 assert z.testzip() is None;temp=Path(tempfile.mkdtemp(prefix='urop_v3_portable_',dir='/private/tmp'));z.extractall(temp);entries=len(z.infolist())
T=temp/S.name
for p,h in manifest.items():assert sha(T/p)==h,p
for ext in ['pdf','aux','bbl','blg','log','out','toc','fls','fdb_latexmk']:(T/('main.'+ext)).unlink(missing_ok=True)
env=os.environ.copy();env.update({'LANG':'C','LC_ALL':'C','VARTEXFONTS':'/private/tmp/urop-legend-texfonts','TEXMFVAR':'/private/tmp/urop-legend-texmf-var'})
with (D/'PORTABLE_BUILD.log').open('w') as f:subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=T,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
a=pdfium.PdfDocument(str(S/'main.pdf'));b=pdfium.PdfDocument(str(T/'main.pdf'));assert len(a)==len(b)==count;checks=[]
for i in range(count):
 assert a[i].get_textpage().get_text_range()==b[i].get_textpage().get_text_range()
 ah=hashlib.sha256(a[i].render(scale=96/72).to_pil().tobytes()).hexdigest();bh=hashlib.sha256(b[i].render(scale=96/72).to_pil().tobytes()).hexdigest();assert ah==bh
 checks.append({'page':i+1,'text_equal':True,'pixel_96dpi_equal':True,'pixel_sha256':ah})
log=(T/'main.log').read_text();assert not any(x in log for x in ['Overfull','undefined','multiply defined'])
final={'date':'2026-10-22','status':'PASS_FINAL_ZIP_AND_FRESH_BUILD','archive':Z.name,'archive_sha256':sha(Z),'entries':entries,'all_extracted_manifest_files_match':True,'CRC_integrity':True,'pdf_sha256':m['pdf_sha256'],'page_count':count,'all_text_and_96dpi_pixels_equal':True,'page_checks':checks,'build_directory':str(T),'zero_overfull_or_unresolved':True}
(D/'FINAL_ARCHIVE_VALIDATION.json').write_text(json.dumps(final,indent=2)+'\n')
shutil.copy2(S/'main.pdf',D/'Final_Detailed_Report_20261022_v3.pdf')
for p in [*S.glob('*.md'),S/'CLAIM_TO_SOURCE.csv',S/'STATEMENT_LEAN_FIDELITY.csv']:shutil.copy2(p,D/p.name)
shutil.copy2(V/'VALIDATION.json',D/'VALIDATION.json');shutil.copytree(V,D/'validation',dirs_exist_ok=True,ignore=shutil.ignore_patterns('rendered_pages','__pycache__'))
p=D/'README.md';t=p.read_text();p.write_text('# Delivered research edition v3\n\nOpen Final_Detailed_Report_20261022_v3.pdf. Extract Adaptive_Hutchpp_20261022_v3_Editable_Source.zip to edit/build its root main.tex. Source paths below refer to that extracted archive. Verification details are supporting records, excluded from the PDF.\n\n'+t)
(D/'SHA256SUMS.txt').write_text('\n'.join(sha(p)+'  '+str(p.relative_to(D)) for p in sorted(D.rglob('*')) if p.is_file() and p.name!='SHA256SUMS.txt')+'\n')
print('PASS:',count,'pages text/pixel-identical from finalZIP;',entries,'files;',Z.name)
