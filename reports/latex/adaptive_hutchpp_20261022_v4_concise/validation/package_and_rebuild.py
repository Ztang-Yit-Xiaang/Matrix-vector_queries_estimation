"""Package both local TeX documents and compare a clean, extracted-source build."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, tempfile, zipfile
import pypdfium2 as pdfium

SOURCE=Path(__file__).resolve().parents[1]
WORKSPACE=SOURCE.parents[4]
DELIVERY=WORKSPACE/'deliverables/UROP_Final_Deliverables_20261022_v4_Concise'
OUTPUTS={
    'main':'Adaptive_Hutchpp_Concise_Report_20261022_v4.pdf',
    'supplement':'Adaptive_Hutchpp_Technical_Supplement_20261022_v4.pdf',
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def payload_files():
    excluded={'main.pdf','supplement.pdf','main.aux','supplement.aux','main.log',
              'supplement.log','main.bbl','supplement.bbl','main.blg','supplement.blg',
              'main.out','supplement.out','main.toc','supplement.toc','main.fls',
              'supplement.fls','main.fdb_latexmk','supplement.fdb_latexmk'}
    for path in sorted(SOURCE.rglob('*')):
        if not path.is_file():continue
        rel=path.relative_to(SOURCE)
        if str(rel) in excluded:continue
        if '__pycache__' in rel.parts:continue
        if rel.parts[:2] in [('validation','main_pages'),('validation','supplement_pages')]:continue
        if rel.parts[0]=='validation' and rel.name=='ARCHIVE_VALIDATION.json':continue
        yield path

def build_package():
    DELIVERY.mkdir(exist_ok=True)
    for stem,name in OUTPUTS.items():shutil.copy2(SOURCE/f'{stem}.pdf',DELIVERY/name)
    manifest={str(p.relative_to(SOURCE)):sha(p) for p in payload_files()
              if p!=SOURCE/'PORTABLE_MANIFEST.json'}
    (SOURCE/'PORTABLE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=DELIVERY/'Adaptive_Hutchpp_20261022_v4_Editable_Source.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in payload_files():z.write(path,Path(SOURCE.name)/path.relative_to(SOURCE))
    result={'zip_sha256':sha(archive),'payload_files':0,'pdfs':{}}
    with tempfile.TemporaryDirectory(prefix='urop-v4-rebuild-',dir='/private/tmp') as temp:
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            result['payload_files']=len(z.namelist())
            z.extractall(temp)
        rebuilt=Path(temp)/SOURCE.name
        saved=json.loads((rebuilt/'PORTABLE_MANIFEST.json').read_text())
        assert all(sha(rebuilt/n)==h for n,h in saved.items())
        env=os.environ.copy()
        env.update(LANG='C',LC_ALL='C',VARTEXFONTS='/private/tmp/urop-legend-texfonts',
                   TEXMFVAR='/private/tmp/urop-legend-texmf-var')
        for stem in OUTPUTS:
            log_path=DELIVERY/f'{stem.upper()}_PORTABLE_BUILD.log'
            with log_path.open('w') as log:
                subprocess.run(['latexmk','-pdf','-interaction=nonstopmode',
                                '-halt-on-error',f'{stem}.tex'],cwd=rebuilt,
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            original=pdfium.PdfDocument(SOURCE/f'{stem}.pdf')
            fresh=pdfium.PdfDocument(rebuilt/f'{stem}.pdf')
            assert len(original)==len(fresh)
            pages=[]
            for i in range(len(original)):
                text_equal=(original[i].get_textpage().get_text_range()
                            ==fresh[i].get_textpage().get_text_range())
                a=original[i].render(scale=96/72).to_pil()
                b=fresh[i].render(scale=96/72).to_pil()
                pixel_equal=a.size==b.size and a.tobytes()==b.tobytes()
                assert text_equal and pixel_equal,(stem,i+1)
                pages.append({'page':i+1,'text_equal':text_equal,'pixels96dpi_equal':pixel_equal})
            result['pdfs'][stem]={'pages':len(original),'delivered_sha256':sha(DELIVERY/OUTPUTS[stem]),
                                 'all_text_and_pixels_equal':True,'page_checks':pages}
    result['status']='PASS'
    (DELIVERY/'FINAL_ARCHIVE_VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'payload_files':result['payload_files'],
                      'pages':{k:v['pages'] for k,v in result['pdfs'].items()}},indent=2))
    return result

if __name__=='__main__':build_package()
