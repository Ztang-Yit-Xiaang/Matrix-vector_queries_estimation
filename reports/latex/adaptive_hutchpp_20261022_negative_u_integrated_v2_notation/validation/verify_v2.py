"""Deterministic v2 editorial and evidence checks; no sampling or proof build."""
from pathlib import Path
import csv,hashlib,json,re,math
from fractions import Fraction as F
from math import comb
S=Path(__file__).resolve().parents[1]
W=S.parents[4]
V=S/'validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(V/name).write_text(json.dumps(data,indent=2)+'\n')
def checkmap(rows,root):
 return [{'path':p,'expected':h,'actual':sha(root/p) if (root/p).is_file() else None,'matches':(root/p).is_file() and sha(root/p)==h} for p,h in rows.items()]
# Preservation concerns exact historical artifacts, not revised theorem prose.
old=checkmap(json.loads((V/'V1_PROTECTED_INPUTS.json').read_text()),W)
assets=checkmap(json.loads((S/'provenance/v1_validation/HISTORICAL_ASSET_HASHES.json').read_text()),S)
audit=json.loads((S/'provenance/v1_validation/evidence_literature_audit.json').read_text())
inputs=checkmap({r['portable']:r['sha256'] for r in audit['inputs']},S)
neg=json.loads((S/'provenance/v1_validation/negative_u_fidelity.json').read_text())
proofrows={}
for r in neg['modules']:
 proofrows[r['source']]=r['recorded_source_sha256'];proofrows[r['compiled_file']]=r['recorded_compiled_sha256']
for pkg in neg['older_known_prior_history_review']['packages']:
 for r in pkg['source_compiled_fingerprints']:
  proofrows[r['source']]=r['source_sha256'];proofrows[r['compiled_file']]=r['compiled_sha256']
proof=checkmap(proofrows,W)
delta=json.loads((S/'provenance/v1_validation/delta_fidelity.json').read_text())
companion=checkmap({r['path']:r['sha256'] for r in delta['source_fingerprints']},W)
existing=checkmap(neg['evidence_file_sha256'],W)
allrows=old+assets+inputs+proof+companion+existing
save('PRESERVATION_CHECK.json',{'date':'2026-10-22','status':'PASS' if all(r['matches'] for r in allrows) else 'FAIL','old_v1_files':old,'historical_assets':assets,'evidence_snapshots':inputs,'proof_source_compiled_fingerprints':proof,'companion_inputs':companion,'existing_audit_records':existing,'no_new_experiments':True,'no_new_Lean_build':True})
# Stable labels and source bibliography. Inspect all active TeX, not historical snapshots.
files=[S/'main.tex']+sorted((S/'sections').glob('*.tex'))
text='\n'.join(p.read_text() for p in files)
oldtext='\n'.join(p.read_text() for p in (S.parent/'adaptive_hutchpp_20261022_negative_u_integrated/sections').glob('*.tex'))
labels=re.findall(r'\\label\{([^}]+)\}',text);refs=re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
legacy=[f'thm:T{i}' for i in range(1,16)]+['thm:T5b','cor:ideal']
bib=set(re.findall(r'@\w+\{([^,]+),',(S/'references.bib').read_text()))
cites=[x.strip() for g in re.findall(r'\\cite(?:\[[^]]*\])?\{([^}]+)\}',text) for x in g.split(',')]
log=(S/'main.log').read_text(errors='replace')
static={'status':'PASS','single_register_inputs':text.count(r'\input{sections/notation_register}'),'single_register_caption_count':text.count('The single report-wide notation register.'),'legacy_17_labels_preserved':all(labels.count(x)==1 for x in legacy),'missing_v1_labels':sorted(set(re.findall(r'\\label\{([^}]+)\}',oldtext))-set(labels)),'duplicate_labels':sorted({x for x in labels if labels.count(x)>1}),'undefined_references':sorted(set(refs)-set(labels)),'undefined_citations':sorted(set(cites)-bib),'overfull_boxes':len(re.findall('Overfull',log)),'unresolved_log_warnings':re.findall(r'[^\n]*(?:undefined|multiply defined|Rerun to get|LaTeX Warning)[^\n]*',log),'retired_aliases_in_reader_formulas':{'psi1_psi2':bool(re.search(r'\\psi_[12]',text)),'old_cap_macro':r'\newcommand{\pcap}{\widehat\Delta_{25}}' in text,'duplicate_J_b':r'J_b(G)' in text},'notation_contract':'Generic R,H; action/width indices when necessary; hats distinguish empirical risks/means; old symbols occur only in explicit artwork/public-signature correspondence.'}
assert static['single_register_inputs']==1 and static['single_register_caption_count']==1
assert static['legacy_17_labels_preserved'] and not static['missing_v1_labels'] and not static['duplicate_labels'] and not static['undefined_references'] and not static['undefined_citations'] and not static['overfull_boxes'] and not static['unresolved_log_warnings']
assert not any(static['retired_aliases_in_reader_formulas'].values())
save('STATIC_REFERENCE_NOTATION_CHECK.json',static)
# Ledger fields refer to literal historical interfaces; preserve their values.
for name,count in [('CLAIM_TO_SOURCE',49),('STATEMENT_LEAN_FIDELITY',36)]:
 rows=list(csv.DictReader((S/(name+'.csv')).open()));base=list(csv.DictReader((S/'provenance'/('v1_'+name+'.csv')).open()));assert len(rows)==len(base)==count
 keys=list(base[0]);protected=keys if name=='STATEMENT_LEAN_FIDELITY' else ['claim_id','report_locator','source','source_locator']
 assert all(all(a[k]==b[k] for k in protected) for a,b in zip(rows,base))
# Deterministic scalar identities, enumerate the 17 possible observation counts only.
coverage=1-F(1,40)-F(59,75)**16
ell0,ella=158,140
rad=2*math.sqrt((.95/(16*.05))*((14+2/15)*(1/ella**2+1/ell0**2)+2/(ella*ell0)))
cases=[]
for n in range(17):
 sv=F(4*n*(16-n),16*15);endpoint=-sv/F(40*ell0)
 cases.append({'high_observation_count':n,'sample_variance':str(sv),'U_sep':str(endpoint),'strict_acceptance':endpoint<0,'mass':str(F(comb(16,n),2**16))})
accept=sum(F(c['mass']) for c in cases if c['strict_acceptance']);assert accept==1-F(1,2**15)
policy=(1-accept)/ella;ratio=policy*ell0
assert policy==F(1,4587520) and ratio==F(79,2293760)
positive_upper=F(158,140)*(F(1,2**15)+(1-F(1,2**15))*F(1,10001))
assert positive_upper==F(211167,1433743360)
assert abs(rad-.0808940754654)<1e-12
values={'status':'PASS','method':'exact rational arithmetic and 17 deterministic counts; no stochastic experiment','coverage_fraction':str(coverage),'coverage_decimal':float(coverage),'Delta':str(-F(1,158)),'known_envelope_radius':rad,'known_endpoint_lower_bound':rad-float(F(16,15*158)),'perfect_removal_strict_acceptance':str(accept),'perfect_removal_actual_policy_MSE':str(policy),'perfect_removal_policy_baseline_ratio':str(ratio),'positive_class_acceptance_lower':str(accept),'positive_class_policy_ratio_upper':str(positive_upper),'positive_class_retained_variance_fraction_upper':str(F(1,10001)),'count_cases':cases}
save('EXACT_VALUES.json',values)
# Populate final statement numbers/pages from this edition's auxiliary file.
aux=(S/'main.aux').read_text();mapping={m[0]:(m[1],m[2]) for m in re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}\{([^}]+)\}',aux)}
p=S/'STATEMENT_CROSSWALK.md';t=p.read_text();lines=[]
for line in t.splitlines():
 if line.startswith('| ') and 'Pending final v2 compile' in line:
  label=line.split('|')[1].strip();num,page=mapping[label];line=line.replace('Pending final v2 compile',num+' / '+page)
 lines.append(line)
t='\n'.join(lines)+'\n';t=t.replace('final v2 numbers/pages must be regenerated from its own compiled labels.','v2 numbers/pages below are generated from this edition’s compiled labels.');p.write_text(t)
save('LABEL_CROSSWALK.json',{x:{'number':mapping[x][0],'page':mapping[x][1]} for x in legacy+['eq:decomposition']})
assert all(r['matches'] for r in allrows),[r for r in allrows if not r['matches']]
print('PASS:',len(old),'v1 files;',len(assets),'assets;',len(inputs),'evidence files;',len(proof),'proof fingerprints; 17 labels; 49 claims; 36 signatures; deterministic values')
