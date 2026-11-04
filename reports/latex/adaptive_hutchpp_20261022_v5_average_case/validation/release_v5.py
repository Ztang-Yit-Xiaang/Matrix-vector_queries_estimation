"""Editorial release checks; no experiment, bootstrap or proof execution."""
from pathlib import Path
import csv, hashlib, json, os, re, shutil, subprocess, sys, tempfile, zipfile
import pypdfium2 as pdfium

SOURCE=Path(__file__).resolve().parents[1]
WORKSPACE=SOURCE.parents[4]
BASE=SOURCE.parent/'adaptive_hutchpp_20261022_v4_concise'
DELIVERY=WORKSPACE/'deliverables/UROP_Final_Deliverables_20261022_v5_Average_Case'
OUTPUTS={'main':'Adaptive_Hutchpp_Concise_Report_20261022_v5.pdf',
         'supplement':'Adaptive_Hutchpp_Technical_Supplement_20261022_v5.pdf'}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))

def validate():
    protected=json.loads((SOURCE/'provenance/v4_source_sha256.json').read_text())
    assert all((BASE/n).exists() and sha(BASE/n)==h for n,h in protected.items())
    unchanged={}
    for directory in ['sections','figures','figure_sources','evidence']:
        names=[n for n in protected if n.startswith(directory+'/')]
        assert all(sha(SOURCE/n)==protected[n] for n in names)
        unchanged[directory]=len(names)
    modules=list((BASE/'supplement_sections').glob('*.tex'))
    assert all(sha(p)==sha(SOURCE/'supplement_sections'/p.name) for p in modules)
    for name in ['risk_bounds.tex','numerical_evidence.tex','context_conclusion.tex']:
        assert sha(BASE/'concise'/name)==sha(SOURCE/'concise'/name)
    setup=(SOURCE/'concise/setup_allocation.tex').read_text()
    assert setup.replace('\\input{concise/average_allocation}\n\n','')==(
        BASE/'concise/setup_allocation.tex').read_text()
    assert len((SOURCE/'concise/average_allocation.tex').read_text().split())<450
    old={r['claim_id']:r for r in rows(BASE/'CLAIM_TO_SOURCE.csv')}
    new={r['claim_id']:r for r in rows(SOURCE/'CLAIM_TO_SOURCE.csv')}
    assert len(old)==50 and len(new)==56
    for key,r in old.items():
        for field in ['claim','source','source_locator','scope']:
            assert r[field]==new[key][field],(key,field)
    assert sha(BASE/'STATEMENT_LEAN_FIDELITY.csv')==sha(SOURCE/'STATEMENT_LEAN_FIDELITY.csv')
    evidence=SOURCE/'evidence/allocation_average_case_20261022_v1'
    meta=json.loads((evidence/'SOURCE_METADATA.json').read_text())
    assert meta['copied_artifact_count']==12
    for record in meta['files']:
        assert sha(SOURCE/record['copied_path'])==record['sha256']
        assert sha(Path(record['original_source']))==record['sha256']
    assert sha(SOURCE/meta['companion']['path'])==meta['companion']['sha256']
    numeric=json.loads((SOURCE/'validation/average_case_source_check.json').read_text())
    assert numeric['status']=='PASS_WITH_REPORTED_ROUNDING_CORRECTION'
    assert numeric['source_hashes_match_saved_audit']
    assert [r['recorded_mean_minimizer_q'] for r in numeric['per_budget']]==[8,18,35,70]
    assert all(r['mean_diminishing_gain_violation_count']==0 for r in numeric['per_budget'])
    saved=json.loads((evidence/'VALIDATION.json').read_text())
    assert saved['status']=='PASS' and saved['declarations_checked']==21
    assert saved['principal_theorems']==7
    assert sha(evidence/'AllocationAverage.lean')==saved['source_sha256']
    compiled={}
    for stem,count in [('main',15),('supplement',35)]:
        log=(SOURCE/f'{stem}.log').read_text(errors='replace')
        assert not re.search(r'Overfull|undefined|multiply defined|LaTeX Warning:',log)
        labels=re.findall(r'\\newlabel\{([^}]+)\}',(SOURCE/f'{stem}.aux').read_text())
        assert len(labels)==len(set(labels))
        doc=pdfium.PdfDocument(SOURCE/f'{stem}.pdf')
        assert len(doc)==count
        off_page=[]
        for i,page in enumerate(doc):
            width,height=page.get_size();text=page.get_textpage()
            for k in range(text.count_chars()):
                l,b,r,t=text.get_charbox(k)
                if l<-.5 or b<-.5 or r>width+.5 or t>height+.5:off_page.append((i,k))
        assert not off_page,(stem,off_page[:3])
        compiled[stem]={'pages':count,'sha256':sha(SOURCE/f'{stem}.pdf'),
                        'labels':len(labels),'off_page_characters':0}
    result={'status':'PASS','compiled':compiled,'protected_v4_files':len(protected),
            'unchanged_historical_files':unchanged,'unchanged_supplement_modules':len(modules),
            'inherited_claims':50,'current_claims':56,'new_original_artifacts':12,
            'saved_formal_scope':'Finite weighted scalar theorem/transfer; source receipt checked; no new Lean build',
            'numerical_status':numeric['status'],
            'visual_review':'Every main1–15 and supplement1–35 page inspected at150dpi; see VISUAL_REVIEW.md',
            'experiments_run':0,'bootstrap_draws':0,'oracle_queries':0}
    (SOURCE/'validation/EDITORIAL_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

def payload_files():
    excluded=set()
    for stem in OUTPUTS:
        excluded.update(f'{stem}.{suffix}' for suffix in
                        ['pdf','aux','log','out','toc','fls','fdb_latexmk','bbl','blg'])
    for path in sorted(SOURCE.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(SOURCE)
        if str(rel) in excluded or '__pycache__' in rel.parts:continue
        if rel.parts[:2] in [('validation','main_pages'),('validation','supplement_pages')]:continue
        yield path

def package():
    DELIVERY.mkdir(exist_ok=True)
    for stem,name in OUTPUTS.items():shutil.copy2(SOURCE/f'{stem}.pdf',DELIVERY/name)
    manifest={str(p.relative_to(SOURCE)):sha(p) for p in payload_files()
              if p!=SOURCE/'PORTABLE_MANIFEST.json'}
    (SOURCE/'PORTABLE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=DELIVERY/'Adaptive_Hutchpp_20261022_v5_Editable_Source.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in payload_files():z.write(path,Path(SOURCE.name)/path.relative_to(SOURCE))
    result={'archive_sha256':sha(archive),'status':'PASS','pdfs':{}}
    with tempfile.TemporaryDirectory(prefix='urop-v5-rebuild-',dir='/private/tmp') as temp:
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            result['payload_files']=len(z.namelist());z.extractall(temp)
        build=Path(temp)/SOURCE.name
        assert all(sha(build/n)==h for n,h in manifest.items())
        env=os.environ.copy();env.update(LANG='C',LC_ALL='C',
            VARTEXFONTS='/private/tmp/urop-legend-texfonts',
            TEXMFVAR='/private/tmp/urop-legend-texmf-var')
        for stem,name in OUTPUTS.items():
            with (DELIVERY/f'{stem.upper()}_PORTABLE_BUILD.log').open('w') as log:
                subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',
                                f'{stem}.tex'],cwd=build,env=env,stdout=log,
                               stderr=subprocess.STDOUT,check=True)
            a=pdfium.PdfDocument(SOURCE/f'{stem}.pdf')
            b=pdfium.PdfDocument(build/f'{stem}.pdf');assert len(a)==len(b)
            checks=[]
            for i in range(len(a)):
                assert a[i].get_textpage().get_text_range()==b[i].get_textpage().get_text_range()
                x=a[i].render(scale=96/72).to_pil();y=b[i].render(scale=96/72).to_pil()
                assert x.size==y.size and x.tobytes()==y.tobytes(),(stem,i+1)
                checks.append({'page':i+1,'text_equal':True,'pixels96dpi_equal':True})
            result['pdfs'][stem]={'pages':len(a),'sha256':sha(DELIVERY/name),'page_checks':checks}
    (DELIVERY/'FINAL_ARCHIVE_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','payload_files':result['payload_files'],
                      'pages':{k:v['pages'] for k,v in result['pdfs'].items()}},indent=2))

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--package':package()
    else:validate()
