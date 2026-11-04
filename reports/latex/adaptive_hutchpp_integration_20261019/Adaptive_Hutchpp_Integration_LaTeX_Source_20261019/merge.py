from pypdf import PdfReader,PdfWriter
from pathlib import Path
root=Path(__file__).parent
final=root.parent/'deliverables'/'Adaptive_Hutchpp_Integrated_Research_Report_20261019.pdf'
w=PdfWriter()
w.append(str(root/'frontmatter.pdf'),import_outline=False)
w.add_outline_item('Updated front matter and abstract',0)
w.add_outline_item('Reader guide and scientific status',1)
w.add_outline_item('Part I - Original 30-page manuscript (preserved)',2)
w.append(str(root/'original_30pp.pdf'),import_outline=True)
w.add_outline_item('Part II - Offline allocation and spectral-floor mechanisms',32)
w.append(str(root/'update.pdf'),import_outline=True)
w.add_metadata({
 '/Title':'Adaptive Hutch++: Query Allocation, Subspace Capture, Risk Certification, and Offline MSE Boundaries',
 '/Author':'Yit Xiaang Ztang',
 '/Subject':'Integrated research edition, October 19 2026; original 30-page manuscript preserved, V1-V4 new research section added',
 '/Keywords':'Hutch++; trace estimation; MSE; randomized numerical linear algebra; spectral floor; sketch allocation; research manuscript'
})
with open(final,'wb') as f: w.write(f)
print('final=',final, 'pages',len(w.pages), 'size',final.stat().st_size)
# Checks based on text preservation and content
ri=PdfReader(root/'original_30pp.pdf')
rw=PdfReader(final)
for i in (0,4,7,15,22,29):
 a=(ri.pages[i].extract_text() or '').replace(' ','').replace('\n','')
 b=(rw.pages[i+2].extract_text() or '').replace(' ','').replace('\n','')
 assert a==b,(i,len(a),len(b))
print('Verified original pages at indices 1,5,8,16,23,30 text-identical in merged PDF')
assert len(rw.pages)==2+len(ri.pages)+len(PdfReader(root/'update.pdf').pages)
