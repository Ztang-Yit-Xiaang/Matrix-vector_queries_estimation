"""Render selected report pages for visual QA; no experiment or oracle calls."""
from pathlib import Path
import argparse,hashlib,json
import pypdfium2 as pdfium
from PIL import Image
from pypdf import PdfReader
p=argparse.ArgumentParser();p.add_argument("pdf");p.add_argument("output");p.add_argument("first",type=int);p.add_argument("last",type=int);a=p.parse_args()
source=Path(a.pdf);out=Path(a.output);(out/"rendered_pages").mkdir(exist_ok=True,parents=True)
pdf=pdfium.PdfDocument(str(source));reader=PdfReader(source);index=[]
for i in range(a.first-1,a.last):
    page=pdf[i];im=page.render(scale=150/72).to_pil().convert("RGB")
    path=out/"rendered_pages"/f"page_{i+1:03}.jpg";im.save(path,quality=92)
    tp=page.get_textpage();outside=[]
    for c in range(tp.count_chars()):
        b=tp.get_charbox(c)
        if b[0]<0 or b[1]<0 or b[2]>612.1 or b[3]>792.1:outside.append({"index":c,"box":b})
    t=reader.pages[i].extract_text()
    index.append({"page":i+1,"characters":len(t),"outside_page_characters":outside,"first_text":t[:120],"render_sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
receipt={"pdf_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"dpi":150,"pages":index}
(out/f"FINAL_RENDER_SEGMENT_{a.first}_{a.last}.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("Pages",a.first,"to",a.last,"rendered;",sum(len(x["outside_page_characters"]) for x in index),"off-page characters")
