"""Read saved prose/tables; emit the report's source ledger, without experiments."""
from pathlib import Path
from hashlib import sha256
import csv
import gzip
import json
import math
import re

REPORT = Path(__file__).resolve().parents[1]
ROOT = next(p for p in REPORT.parents if (p / 'UROP_TRACKER.md').exists())
files = {}

def add(source, portable):
    p = ROOT / source
    if not p.is_file():
        raise FileNotFoundError(p)
    files[source] = {'source': source, 'portable': portable,
                     'sha256': sha256(p.read_bytes()).hexdigest(),
                     'bytes': p.stat().st_size}

groups = {
 'results/checking_24pct_baseline_20261020_v1': [
  'RESULTS.md','VALIDATION.json','FROZEN_CONFIG.json',
  'run_verified/method_summary.csv','run_verified/SUMMARY.json'],
 'results/checking_repayment_20261021_v1': [
  'REPORT.md','REPORT_VALIDATION.json','FROZEN_EXPERIMENT.json',
  'FREEZE_RECEIPT.json','matrix_roster.csv','tables/cohort_comparison.csv',
  'tables/decisions.csv','tables/cost_decomposition.csv',
  'tables/rank_floor_comparison.csv','run/SUMMARY.json'],
 'results/observable_confidence_policy_20261021_v1': [
  'REPORT.md','BOUND_AUDIT.md','TRANSCRIPT_AUDIT.md','GATE_DECISION.json',
  'SCREEN_CONFIG.json','DEVELOPMENT_MATRIX_ROSTER.csv',
  'tables/complete_alternative_grid.csv','tables/confidence_calibration.csv',
  'tables/six_method_anchor_comparison.csv','development/SUMMARY.json',
  'development/VALIDATION.json','development/OLD_MAIN_VERIFICATION.json',
  'development/path_risks.csv.gz'],
 'results/checking_repairability_20261021_v1': [
  'REPORT.md','BREAK_EVEN.csv','AUDIT.json'],
 'deliverables/Allocation_Literature_Pitch_20261021': [
  'main.tex','Allocation_Literature_Pitch_20261021.pdf','PAPER_REGISTER.json',
  'CITATIONS.md','CHECKS.json','REVIEW_AUDIT.txt'],
 'deliverables/Delta_Upper_Bound_20261021': [
  'main.tex','Delta_Upper_Bound_20261021.pdf','PROOF_STATUS.json',
  'USEFULNESS_AUDIT.txt','AUDIT.txt','CHECKS.json'],
 'deliverables/Mathematical_Chain_20261021': [
  'Mathematical_Chain_20261021.pdf','chain_manifest.json','formalization.tex',
  'scope.tex','policy.tex','experiments.tex','CHECKS.json'],
 'results/negative_u_lean_20261021_v1': [
  'README.txt','OUTCOME.md','VALIDATION.json','required-signatures.json',
  'TARGET_FIDELITY.md','coverage-fidelity.md','example-fidelity.md',
  'power-fidelity.md','ASSUMPTION_REGISTER.json','DEPENDENCY_REGISTER.json',
  'OBSERVABLE_INPUT_AND_COST_LEDGER.md','EXACT_ARITHMETIC.json',
  'LITERATURE_AND_POWER.md','PUBLIC_SIGNATURES.txt','MODULES.json',
  'BUILD_ARTIFACTS.json'],
}
folder_alias = {
 'Allocation_Literature_Pitch_20261021':'allocation_literature_pitch_20261021',
 'Delta_Upper_Bound_20261021':'delta_upper_bound_20261021',
 'Mathematical_Chain_20261021':'mathematical_chain_20261021',
}
for folder, names in groups.items():
    alias = folder_alias.get(Path(folder).name, Path(folder).name)
    for name in names:
        add(folder+'/'+name, 'evidence/'+alias+'/'+name)
for name in ['policy_heldout_summary.csv','common_ratio_tuning.csv','RESULTS_REPORT.md']:
    add('q_finding/results_20261019_v1/main/'+name, 'evidence/allocation_v1/'+name)
add('deliverables/Negative_U_Report_Revision_Prompt_20261022/LITERATURE_NOTES.md',
    'evidence/report_handoff_20261022/LITERATURE_NOTES.md')
add('deliverables/Negative_U_Slide_Revision_Prompt_20261022/CLAIM_REGISTER.json',
    'evidence/negative_u_claim_register_20261022.json')
add('deliverables/Negative_U_Slide_Revision_Prompt_20261022/Negative_U_Detailed_Result_Archive_20261022.zip',
    'evidence/Negative_U_Detailed_Result_Archive_20261022.zip')

def rows(source):
    with (ROOT/source).open(newline='') as f:
        return list(csv.DictReader(f))

heldout=next(r for r in rows('q_finding/results_20261019_v1/main/policy_heldout_summary.csv')
 if r['stratum']=='ALL' and r['method']=='offline_tuned_group_holdout')
training=next(r for r in rows('q_finding/results_20261019_v1/main/common_ratio_tuning.csv')
 if r['mode']=='group_holdout' and r['selected']=='True')
assert training['ratio']=='0.24' and training['train_groups']=='19'
assert heldout['matrix_budget_cases']=='744' and heldout['matrix_configurations']=='186'
assert abs(float(heldout['saving_vs_standard_pct'])-19.79274653544545)<1e-10
control=json.loads((ROOT/'results/checking_24pct_baseline_20261020_v1/run_verified/SUMMARY.json').read_text())
assert control['overall_accept_probability']==0
assert next(r for r in control['method_summaries'] if r['rank_scope']=='all' and r['method']=='checked24')['pooled_ratio_of_mean_risks']==1.272727272727273
repayment=json.loads((ROOT/'results/checking_repayment_20261021_v1/run/SUMMARY.json').read_text())
assert (repayment['matrices'],repayment['paths'],repayment['repetitions'])==(57,3648,116736)
main=next(r for r in repayment['method_summaries'] if r['cohort']=='main' and r['method']=='observable_checking')
assert abs(main['ratio_of_mean_mses']-1.4870640518906468)<1e-12
assert abs(main['fraction_paths_harmed_sampled']-.5234375)<1e-12
assert abs(main['fraction_paths_harmed_conditional_offline']-.5335286458333334)<1e-12
grid=rows('results/observable_confidence_policy_20261021_v1/tables/complete_alternative_grid.csv')
assert len(grid)==16 and all(r['complete']=='True' and r['paths']=='3072' and r['matrices']=='48' for r in grid)
assert all(float(r['ratio_of_mean_ideal'])>1 for r in grid)
best=min(grid,key=lambda r:float(r['ratio_of_mean_ideal']))
assert (best['qa'],best['s'])==('28','8')
with gzip.open(ROOT/'results/observable_confidence_policy_20261021_v1/development/path_risks.csv.gz','rt') as f:
    raw=list(csv.DictReader(f))
assert len(raw)==49152
raw_groups={}
for r in raw:
    qa,s=int(r['qa']),int(r['s'])
    assert int(r['q0'])==int(r['r0'])==23 and int(r['ra'])==qa
    assert qa+int(r['ra'])+s+int(r['ell_paid'])==96
    assert int(r['ell_original'])==50
    raw_groups.setdefault((qa,s),[]).append(r)
raw_checks=[]
for cell in grid:
    key=(int(cell['qa']),int(cell['s'])); group=raw_groups[key]
    assert len(group)==3072
    assert len({(r['matrix_index'],r['path']) for r in group})==3072
    assert len({r['matrix_index'] for r in group})==48
    ratio=sum(float(r['risk_ideal_paid']) for r in group)/sum(float(r['risk_original']) for r in group)
    assert abs(ratio-float(cell['ratio_of_mean_ideal']))<1e-12
    raw_checks.append({'qa':key[0],'s':key[1],'rows':len(group),'reconstructed_ratio':ratio})
frontier=rows('results/checking_repairability_20261021_v1/BREAK_EVEN.csv')
assert [int(r['maximum_integer_checks_with_ideal_headroom']) for r in frontier]==[1,2,4,4]
for r in frontier:
    qa=int(r['qa']); group=raw_groups[(qa,8)]
    mean_min=sum(min(float(v['sigma2_base_offline']),float(v['sigma2_candidate_offline'])) for v in group)/len(group)
    mean_base=sum(float(v['sigma2_base_offline']) for v in group)/len(group)
    ceiling=96-2*qa-50*mean_min/mean_base
    assert abs(ceiling-float(r['strict_checking_ceiling']))<1e-11
    assert math.ceil(ceiling)-1==int(r['maximum_integer_checks_with_ideal_headroom'])
assert (2/3)**7>.05 and (2/3)**8<.05
coefficients={'maurer_pontil':7*math.log(40)/21,
 'peel_equation12':5*math.log(80)/8,
 'nguyen_equation20':8**(-.5)*8**(-.25)*math.log(40)**.75+math.log(40)/6}
assert all(c>1 for c in coefficients.values())

claims=[]
def claim(cid,loc,text,source,source_loc,status,scope):
    claims.append(dict(claim_id=cid,report_locator=loc,claim=text,source=source,
     source_locator=source_loc,status=status,scope=scope))
for section in ['preliminaries','allocation','capture','certification','confidence','technical']:
    text=(REPORT/'sections'/f'{section}.tex').read_text()
    for m in re.finditer(r'\\begin\{(theorem|identity|lemma|proposition|corollary)\}(?:\[([^\]]*)\])?\\label\{([^}]*)\}',text):
        claim('OLD-'+m.group(3),m.group(3),m.group(2) or m.group(1),
         f'sections/{section}.tex',m.group(3),'Retained mathematical statement/proof',
         'Individual hypotheses in statement; exact later Lean scope is separately mapped in sec:formal-status, not asserted for every historical result')
assert sum(c['claim_id'].startswith('OLD-') for c in claims)==17
claim('OFFLINE-DECOMPOSITION','eq:decomposition',
 'Fixed-projector floor/power/cross energy decomposition and normalized PSD component bounds',
 'sections/offline_allocation.tex','eq:decomposition; eq:floor-bounds',
 'Additional preserved October19 identity block',
 'Fixed residual projector and normalized PSD power component; not a theorem for the actual randomized width-risk curve')
nr='evidence/negative_u_lean_20261021_v1/'
new=[
 ('N-COVERAGE','thm:negative-u-coverage','Fixed-model endpoint coverage and joint strict-false-approval bound','RandNLA.NegativeU.endpointSep_coverage; endpointSep_joint_safety','Finite fixed sign-check model; general measurable random-history/procedure lift open'),
 ('N-OBSERVABLE','sec:negative-u','Exact cached-product reconstruction without a supplied norm','RandNLA.NegativeU.residualProduct_from_cached','Full cached AQ and paid Ag products must be available; scalar summaries insufficient'),
 ('N-CALIBRATION','thm:negative-u-coverage','1-1/40-(59/75)^16 = 0.9534894273614812','RandNLA.NegativeU.endpointSep_coverage_sixteen; calibration_coverage_interval','A lower bound below literal0.9535; approximately95.35% is rounded'),
 ('N-DETECTION','ex:negative-u-perfect','Exact3D strict acceptance probability1-2^-15','RandNLA.NegativeUExample.U_sep_acceptance_probability','Specific matrix, fixed ledger; not general power or an empirical acceptance rate'),
 ('N-EXAMPLE-COVERAGE','ex:negative-u-perfect','Exact3D coverage probability1','RandNLA.NegativeUExample.U_sep_coverage_probability','Every checking transcript in the specified perfect-removal example'),
 ('N-POLICY','thm:negative-u-paid-policy','Actual complete-policy MSE ratio79/2293760','RandNLA.NegativeUExample.U_sep_complete_policy_mse_ratio','Checking and independent fresh-final randomness; both branches paid140, original158; frozen construction'),
 ('N-MIXTURE','thm:negative-u-paid-policy','Actual selected-estimator MSE equals the paid mixture','RandNLA.NegativeU.selectedTraceEstimator_mse','Fixed orthonormal bases, common positive paid count and independent fresh-final law'),
 ('N-POSITIVE','thm:negative-u-positive','5D positive-residual class: detection lower bound and complete-policy ratio upper bound211167/1433743360','RandNLA.NegativeUPower.useful_positive_residual_class','Explicit geometry0<t<=1/100; inequalities retained, exact stronger power equalities informal'),
 ('N-PAIRED','eq:literature-u-identity','All-pairs contrast identity and expectationDelta','RandNLA.NegativeU.paired_contrast_identity; pairedKernel_mean','16iid base observations yield120dependent pairs, not120independent values'),
]
for cid,loc,text,handle,scope in new:
    claim(cid,loc,text,nr+'required-signatures.json',handle,'Existing Lean-checked result; report integration does not rebuild',scope)
claim('D-OLD','sec:checking-development','Earlier observable baseline-norm all-pairs endpoint can remain nonnegative',
 'evidence/delta_upper_bound_20261021/USEFULNESS_AUDIT.txt','Perfect-removal example calibration','Existing informally audited note',
 'Separate from historical T13 known-prior/disjoint-pair theorem and newU_sep')
claim('D-SCALAR','sec:negative-u','Existing scalar-range alternative can detect exact removal',
 'evidence/delta_upper_bound_20261021/main.tex','Scalar-range alternative','Informal; not Lean checked',
 'Certified/observed scalar widths require their stated argument; severe general dimension penalty')
claim('F-HISTORY','sec:formal-status','Historical known-prior/history and newer fixed-model negative-endpoint scope are distinct',
 'evidence/mathematical_chain_20261021/formalization.tex','Dated status table; current formal-status crosswalk','Preserved historical companion',
 'The dated companion is background; later exact signatures control the new claims')
emp=[
 ('E-ALLOCATION','sec:policy-reliability','Training-selected24% held-out gain19.7927465%',
  'evidence/allocation_v1/policy_heldout_summary.csv','stratumALL;methodoffline_tuned_group_holdout',
  '186heldout matrices,16groups,4budgets744cases; ratio of mean Frobenius-normalized risks; training19groups988cases'),
 ('C1-CONTROL','sec:checking24-control','Matched heuristic q38to39 incurs84/66conditional-risk penalty',
  'evidence/checking_24pct_baseline_20261020_v1/run_verified/method_summary.csv','rank_scopeall;methodchecked24',
  '3fixed matrices600paths120000checks; no U_sep or Cantelli certificate tested'),
 ('C2-COHORT','tab:checking-repayment','Later frozen57matrix study uses116736actual checking/fresh-final repetitions',
  'evidence/checking_repayment_20261021_v1/run/SUMMARY.json','matrices,paths,repetitions;method_summaries',
  '48main plus9control matrices,3648sketchpaths; later reuse is development evidence'),
 ('C2-MSE','tab:checking-repayment','Main heuristic sampled mean-MSE ratio1.487064 versus offline mean-risk ratio1.459522',
  'evidence/checking_repayment_20261021_v1/tables/cohort_comparison.csv','cohortmain;methodobservable_checking',
  'Named uncheckedq23baseline, actual final error distinct from offline risk; designed roster'),
 ('C2-HARM','sec:checking-development','52.34375%sampled path harm versus53.3528646%offline conditional path harm',
  'evidence/checking_repayment_20261021_v1/tables/cohort_comparison.csv','cohortmain;methodobservable_checking;separateharmcolumns',
  'Each sampled path averages32checking/final repetitions; no universal rate'),
 ('C3-STOP','sec:checking-development','All16predefined alternatives fail complete-cohort ideal headroom; best1.1165726929',
  'evidence/observable_confidence_policy_20261021_v1/tables/complete_alternative_grid.csv','q24/26/28/32crosss8/12/16/24',
  'All48matrices3072paths per alternative49152rows; stopped before independent production'),
 ('C3-NONACCEPT','sec:checking-development','Old observable baseline-norm formula cannot accept on declared PSD grid',
  'evidence/observable_confidence_policy_20261021_v1/BOUND_AUDIT.md','Deterministic PSD nonacceptance argument',
  'Analytical looseness for oldformula/calibrations/dimensions; not empirical coverage failure or claim aboutU_sep'),
 ('C4-FRONTIER','tab:checking-affordability','Four fixed candidates afford at most1/2/4/4newchecks even with perfect selection',
  'evidence/checking_repairability_20261021_v1/BREAK_EVEN.csv','qa24,26,28,32',
  'Posthoc algebraic development diagnostic; saved actions,96budget,equalmatrix/pathweights'),
 ('C4-ALLOWANCE','sec:development-affordability','At least8checks needed for a feasible95%currentnorm-proof allowance',
  'evidence/checking_repairability_20261021_v1/REPORT.md','(2/3)^7>.05andpositiveotherfailureallocation',
  'Lower limit of proved allowance, never a lower bound on actual failure;16newchecks do not repair this cohortcostfrontier'),
]
for cid,loc,text,source,source_loc,scope in emp:
    claim(cid,loc,text,source,source_loc,'Existing saved evidence; read-only table/record check',scope)
literature=[
 ('L-HUTCHPP','sec:related-work','Quarter-sketch Gaussian Hutch++ is established prior art','https://arxiv.org/pdf/2010.09649v5','Section5Algorithm3;Theorem10','Gaussian sketch and Rademacher final probes; no project superiority comparison'),
 ('L-ADAPTIVE','sec:related-work','Adaptive splitting and residual-norm diagnostics are established prior art','https://arxiv.org/html/2109.10659v3','Sections2.1to2.2and3.2','Prototype separated batches and practical reuse have distinct guarantee scopes'),
 ('L-XTRACE','sec:related-work','Exchangeable leave-one-out estimators have another dependence architecture','https://arxiv.org/pdf/2301.07825v2','Sections1.2.1to1.2.2','FrozenQ/freshfinal theorem not automatically an XTrace theorem'),
 ('L-MP','tab:literature-small-n','Bounded independent empiricalBernstein route; additive coefficient1.229626','https://www.cs.mcgill.ca/~colt2009/papers/012.pdf','Theorems4and11;PDFpages2and4','8independent disjoint contrasts; certified population range; not120iidpairs'),
 ('L-PEEL','tab:literature-small-n','Bounded symmetricUstatistic route; additive coefficient2.738767','https://papers.neurips.cc/paper/4081-empirical-bernstein-inequalities-for-u-statistics.pdf','Theorem3eq12;PDFpages4to5','16baseobservations,order2;higherorder variance/symmetrization; no unresolved normalization criticism imported'),
 ('L-NGUYEN','tab:literature-small-n','One-sided boundedUstatistic route; eq20coefficient1.174382','https://arxiv.org/pdf/1903.01679v1','Theorem1eq20to21;PDFpages11to12','Effectivecounts8and4; symmetrized variance kernel;2019arxivmetadata only'),
]
for cid,loc,text,source,source_loc,scope in literature:
    claim(cid,loc,text,source,source_loc,'Primary source rechecked; not Lean imported',scope)

with (REPORT/'CLAIM_TO_SOURCE.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(claims[0]));writer.writeheader();writer.writerows(claims)
md=['# Claim-to-source ledger — October22 integrated report','',
 'This ledger separates retained mathematics, the existing checked continuation, saved empirical evidence, and external literature. The report integration runs no experiment, bootstrap, oracle query, or Lean build. Portable evidence destinations are listed in `validation/evidence_literature_audit.json`. Exact public signatures and the report formal-status table control the Lean scope.','',
 '| Claim ID / report label | Claim | Source / locator | Status and scope |',
 '|---|---|---|---|']
# All ledger cells are plain text without embedded vertical bars.
md=md[:6]+['| '+' | '.join([c['claim_id']+' / '+c['report_locator'],c['claim'],c['source']+'; '+c['source_locator'],c['status']+'. '+c['scope']]).replace('\n',' ')+' |' for c in claims]
(REPORT/'CLAIM_TO_SOURCE.md').write_text('\n'.join(md)+'\n')
audit={
 'date':'2026-10-22','task':'New report evidence/literature integration',
 'status':'PASS_READ_ONLY_SOURCE_AND_TABLE_CHECKS',
 'claim_count':len(claims),'retained_historical_statement_labels':17,
 'new_stochastic_experiments':0,'new_bootstraps':0,'new_oracle_queries':0,
 'new_lean_builds':0,'new_empirical_confidence_validation':False,
 'inputs':list(files.values()),
 'read_checks':{
  'training':training,'heldout_selected_row':heldout,
  'matched_control_paid_multiplier':84/66,
  'later_study_counts':{k:repayment[k] for k in ['matrices','paths','repetitions']},
  'later_main_heuristic_saved_metrics':{k:main[k] for k in ['ratio_of_mean_mses','ratio_of_mean_conditional_risks_offline','fraction_paths_harmed_sampled','fraction_paths_harmed_conditional_offline']},
  'complete_development_alternatives':len(grid),'paths_each':3072,
  'retained_risk_rows':16*3072,'best_development':best,
  'raw_saved_row_reconstruction':raw_checks,
  'maximum_integer_checks':[int(r['maximum_integer_checks_with_ideal_headroom']) for r in frontier],
  'norm_allowance_infimum_s7':(2/3)**7,
  'literature_additive_range_coefficients':coefficients},
 'primary_sources':[{'url':s,'locator':l,'claim_id':cid} for cid,_,_,s,l,_ in literature],
 'literature_audit':{
  'maurer_pontil':'Theorems4/11; independent bounded scalar observations; eight disjoint pairs',
  'peel_anthoine_ralaivola':'Theorem3eq12; bounded symmetric kernel, iidbaseobservations and higherorder variance/symmetrization',
  'nguyen':'Theorem1eq20/21; bounded symmetric kernel, effectivecounts8/4 and permutation-symmetrized variance kernel',
  'range':'Certified population widthsW_a,W_0; sample extrema or samebatch conditioning insufficient',
  'negative_u_proof':'Local Markov/PaleyZygmund/repetition/union; literature inequalities are not this proof or Leanimports',
  'wording':'No novelty, untested superiority, universal impossibility, or olddata validation of newendpoint asserted'},
 'limitations':['Source/table/primarytheorem readback, not a new proof-kernel build',
  'No raw newtranscript reproduction, stochastic rerun, bootstrap, or oraclecall',
  'Formal status for individual oldknownprior/history/newnegative endpoints is separate',
  'Root integration still performs compile/render/portable-source and final preservation checks']}
(REPORT/'validation/evidence_literature_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
deck=ROOT/'presentations/Adaptive_Hutchpp_Presentation_20261015/Beamer_v36_20261022'
communication_files=['main.tex','SPEAKER_NOTES.md','CHANGES_v36.md',
 'verification/CURRENT_LEAN_SCOPE.md','verification/NUMERICAL_CHECK_v36.json']
communication={
 'date':'2026-10-22','edition':'Beamer_v36_20261022','status':'PASS_SOURCE_SCOPE_READBACK',
 'method':'Read visible-frame source, synchronized speaker/technical notes and existing exact-number/scope registers; proof package remains authoritative',
 'inputs':[{'path':str((deck/name).relative_to(ROOT)),
            'sha256':sha256((deck/name).read_bytes()).hexdigest()} for name in communication_files],
 'matches':[
  'General fixed-model coverage floor95.3489%, separately example coverage1 and detection1-2^-15',
  'Actual3D selected-policy ratio79/2293760 and paid140/original158 kept in notes',
  'Restrictive5D0<t<=1/100 retains detectionlower/MSEupper directions, explicit retained variance fraction1/10001',
  'General random-history/procedure lift for newendpoint remainsopen; oldknownprior history theorem distinct',
  'Historical120000checking repetitions and27.3%penalty are not newendpoint empirical validation',
  'At most1/2/4/4saved newchecks versus proofallowance requiringatleast8 remains method/cohort-specific',
  '17%descriptive test minimum versus24%earlier trainingselection remains explicit'],
 'communication_choices':[
  'Main slides omit exact selected-policy fractions and Lean labels for accessibility',
  'These omissions change presentation emphasis, not the mathematical statements retained in the report and proof register'],
 'slides_edited':False,'new_compile':False,'new_lean_build':False,
 'new_stochastic_experiment':False,'new_oracle_queries':0}
(REPORT/'validation/beamer_v36_consistency_check.json').write_text(json.dumps(communication,indent=2)+'\n')
print(json.dumps({'claims':len(claims),'input_files':len(files),'status':audit['status']},indent=2))
