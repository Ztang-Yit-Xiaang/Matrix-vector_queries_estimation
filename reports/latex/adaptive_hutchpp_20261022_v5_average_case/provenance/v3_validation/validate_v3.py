"""Deterministic editorial preservation checks; no experiments or proof build."""
from pathlib import Path
import hashlib,json,re,csv
import pypdfium2 as pdfium
S=Path(__file__).resolve().parents[1];W=S.parents[4];B=S.parent/'adaptive_hutchpp_20261022_negative_u_integrated_v2_notation';V=S/'validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,d):(V/n).write_text(json.dumps(d,indent=2)+'\n')
seen=[]
def collect(p):
 if p in seen:return
 seen.append(p)
 for q in re.findall(r'\\input\{([^}]+)\}',p.read_text()):collect(S/(q+'.tex'))
collect(S/'main.tex');text='\n'.join(p.read_text() for p in seen);names=[str(p.relative_to(S)) for p in seen]
assert not any(x in names for x in ['sections/formal_status.tex','sections/evidence_source_map.tex','sections/provenance.tex'])
labels=re.findall(r'\\label\{([^}]+)\}',text);refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text);legacy=[f'thm:T{i}' for i in range(1,16)]+['thm:T5b','cor:ideal'];assert all(labels.count(x)==1 for x in legacy+['eq:decomposition'])
assert not set(refs)-set(labels),sorted(set(refs)-set(labels))
assert len(labels)==len(set(labels))
bib=set(re.findall(r'@\w+\{([^,]+),',(S/'references.bib').read_text()));cites=[x.strip() for group in re.findall(r'\\cite(?:\[[^]]*\])?\{([^}]+)\}',text) for x in group.split(',')];assert not set(cites)-bib
log=(S/'main.log').read_text();warnings=re.findall(r'[^\n]*(?:Overfull|undefined|multiply defined|LaTeX Warning)[^\n]*',log);assert not warnings,warnings
protected=json.loads((V/'V2_PROTECTED_INPUTS.json').read_text());assert all(sha(W/p)==h for p,h in protected.items())
assets=json.loads((S/'provenance/v1_validation/HISTORICAL_ASSET_HASHES.json').read_text());assert all(sha(S/p)==h for p,h in assets.items())
mathnames=['preliminaries','mathematical_chain','allocation','capture','certification','confidence','delta_bounds','negative_u','technical','related_work','offline_allocation']
def displays(t):return re.findall(r'\\begin\{(?:equation\*?|align\*?|gather\*?|multline\*?)\}.*?\\end\{(?:equation\*?|align\*?|gather\*?|multline\*?)\}|\\\[.*?\\\]',t,re.S)
math=[]
for n in mathnames:
 p=S/'sections'/(n+'.tex');a=displays((B/'sections'/(n+'.tex')).read_text());b=displays(p.read_text());assert a==b,n;math.append({'section':n,'unchanged_display_blocks':len(a)})
tables=[]
for n in ['checking_development','experiments','offline_allocation']:
 a=(B/'sections'/(n+'.tex')).read_text();b=(S/'sections'/(n+'.tex')).read_text()
 rows=lambda t:[line for line in t.splitlines() if '&' in line and re.search(r'\\\\(?:\\(?:midrule|bottomrule))?\s*$',line)]
 assert rows(a)==rows(b),n
 tables.append({'section':n,'unchanged_table_rows':len(rows(a))})
baseactive='\n'.join((B/p.relative_to(S)).read_text() for p in seen)
fig=lambda t:re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',t)
assert fig(baseactive)==fig(text)
evidence=[p for folder in [S/'evidence',S/'provenance/evidence'] for p in folder.rglob('*') if p.is_file()];assert all(sha(p)==sha(B/p.relative_to(S)) for p in evidence)
assert (S/'STATEMENT_LEAN_FIDELITY.csv').read_bytes()==(B/'STATEMENT_LEAN_FIDELITY.csv').read_bytes()
a=list(csv.DictReader((B/'CLAIM_TO_SOURCE.csv').open()));b=list(csv.DictReader((S/'CLAIM_TO_SOURCE.csv').open()));assert len(a)==len(b)==49
assert all(all(x[k]==y[k] for k in ['claim_id','source','source_locator']) for x,y in zip(a,b))
assert [y['claim_id'] for x,y in zip(a,b) if x['report_locator']!=y['report_locator']]==['F-HISTORY']
# Build the current statement page crosswalk.
aux=(S/'main.aux').read_text();mapping={m[0]:(m[1],m[2]) for m in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
p=S/'STATEMENT_CROSSWALK.md';lines=[]
for line in p.read_text().splitlines():
 if line.startswith('| ') and 'Pending v3 compile' in line:
  label=line.split('|')[1].strip();num,page=mapping[label];line=line.replace('Pending v3 compile',num+' / '+page)
 lines.append(line)
p.write_text('\n'.join(lines)+'\n')
d=pdfium.PdfDocument(str(S/'main.pdf'));pdftext='\n'.join(d[i].get_textpage().get_text_range() for i in range(len(d)));(V/'REPORT_TEXT.txt').write_text(pdftext)
for keyword in ['Lean','propext','Quot.sound','250-declaration','Formal verification status','AUDIT_SOURCE_MAP','BUILD_ARTIFACTS','source fingerprint']:
 assert keyword not in pdftext,keyword
assert '???' not in pdftext
bounds=[]
for i in range(len(d)):
 p=d[i];tp=p.get_textpage();w,h=p.get_size();outside=[]
 for j in range(tp.count_chars()):
  if not tp.get_text_range(j,1).strip():continue
  x0,y0,x1,y1=tp.get_charbox(j)
  if x0<-1 or y0<-1 or x1>w+1 or y1>h+1:outside.append(j)
 assert not outside,(i+1,outside)
 bounds.append({'page':i+1,'off_page_glyphs':0})
receipt={'date':'2026-10-22','edition':'v3 research report','status':'PASS_SOURCE_STRUCTURE_AND_PRESERVATION','pdf_sha256':sha(S/'main.pdf'),'pages':len(d),'active_TeX_inputs':names,'former_section10_excluded':True,'internal_source_catalog_and_provenance_excluded':True,'no_internal_proof_test_keywords_in_PDF':True,'legacy_result_identifiers':17,'additional_floor_identity_retained':True,'unchanged_display_math':math,'unchanged_numerical_table_rows':tables,'unchanged_figure_inclusions':len(fig(text)),'historical_asset_hashes_match':len(assets),'previous_v2_files_unchanged':len(protected),'unchanged_portable_evidence_files':len(evidence),'claim_source_rows_retained':49,'formal_interface_CSV_unchanged':True,'formal_scope_record_moved_to_companion':True,'unresolved_references_or_citations':0,'overfull_boxes':0,'off_page_glyphs':0,'glyph_bounds':bounds,'new_experiments':0,'new_oracle_queries':0,'new_Lean_builds':0,'limits':'Editorial preservation and layout diagnostics, not new mathematical formalization or coverage evidence.'}
save('SOURCE_PRESERVATION.json',receipt)
print('PASS:',len(d),'pages;',sum(r['unchanged_display_blocks'] for r in math),'unchanged math displays;',len(assets),'assets;',len(evidence),'evidence files;',len(protected),'prior files.')
