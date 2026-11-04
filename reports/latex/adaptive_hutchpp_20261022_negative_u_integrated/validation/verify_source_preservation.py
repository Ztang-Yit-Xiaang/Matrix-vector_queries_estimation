"""Verify preserved statement/proof blocks and empirical assets locally."""
from pathlib import Path
import re,hashlib,json
BASE=Path(__file__).resolve().parent.parent
old=BASE/"provenance/oct19_legacy_sections"
pattern=re.compile(r"\\begin\{(theorem|proposition|lemma|identity|corollary)\}(?:\[([^\]]*)\])?.*?\\end\{\1\}(?:\s*\\begin\{proof\}.*?\\end\{proof\})?",re.S)
rows=[]
for p in sorted(old.glob("*.tex")):
    current=(BASE/"sections"/p.name).read_text()
    for m in pattern.finditer(p.read_text()):
        labels=re.findall(r"\\label\{([^}]+)\}",m.group())
        assert labels, p.name
        assert m.group() in current, (p.name,labels)
        rows.append({"label":labels[0],"kind":m[1],"title":m[2],"file":p.name,
                     "statement_and_proof_sha256":hashlib.sha256(m.group().encode()).hexdigest(),
                     "byte_identical":True})
assert len(rows)==18, len(rows)
core=[r for r in rows if r["file"]!="offline_allocation.tex"]
assert len(core)==17
assets=json.loads((BASE/"validation/HISTORICAL_ASSET_HASHES.json").read_text())
for rel,digest in assets.items(): assert hashlib.sha256((BASE/rel).read_bytes()).hexdigest()==digest, rel
def auxlabels(p):
    return {m[1]:(m[2],m[3]) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}",p.read_text())}
before=auxlabels(BASE/"provenance/oct19_main.aux")
after=auxlabels(BASE/"main.aux") if (BASE/"main.aux").exists() else {}
md=["# Statement crosswalk — October 19 → October 22","",
    "All 17 original statement/proof blocks and the additional offline identity are byte-identical. Section numbering shifts; semantic labels remain stable.","",
    "| Stable label | Statement | October 19 number / page | New number / page |",
    "|---|---|---|---|"]
for r in rows:
    a=before.get(r["label"],("—","—"));b=after.get(r["label"],("compile first","—"))
    md.append("| "+r["label"]+" | "+r["title"]+" | "+a[0]+" / "+a[1]+" | "+b[0]+" / "+b[1]+" |")
(BASE/"STATEMENT_CROSSWALK.md").write_text("\n".join(md)+"\n")
out={"status":"PASS","core_statement_proof_blocks":17,"additional_offline_identity_blocks":1,
     "all_statement_proof_blocks":rows,"empirical_assets_and_source_files":len(assets),
     "historical_assets_identical":True}
(BASE/"validation/STATEMENT_ASSET_PRESERVATION.json").write_text(json.dumps(out,indent=2)+"\n")
print("PASS:",len(rows),"statement/proof blocks;",len(assets),"historical assets/source files")
