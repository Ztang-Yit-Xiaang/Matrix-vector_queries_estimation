"""Build, audit, fingerprint and preserve the new negative-U formalization.

No random experiments, operator products or dependency updates are performed.
The bundled mathproof checker receives exact source copies in dependency order;
only import lines for those same new modules are removed from the audit copy.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
PROJECT=ROOT/'lean'
LAKE=Path('/Users/chenyixin/.elan/bin/lake')
CHECKER=Path('/Users/chenyixin/.agents/skills/mathproof-skill/scripts/lean_check.py')
os.environ['PATH']=str(LAKE.parent)+os.pathsep+os.environ.get('PATH','')

REQUIRED=[
 'RandNLA.NegativeU.sampleVariance_mean',
 'RandNLA.NegativeU.candidateProductSq_mean',
 'RandNLA.NegativeU.candidateProductSq_second_le',
 'RandNLA.NegativeU.sampleVariance_markov_lower',
 'RandNLA.NegativeU.product_norm_batch_miss',
 'RandNLA.NegativeU.endpointSep_coverage',
 'RandNLA.NegativeU.endpointSep_joint_safety',
 'RandNLA.NegativeU.endpointSep_coverage_sixteen',
 'RandNLA.NegativeU.paired_contrast_identity',
 'RandNLA.NegativeU.pairedKernel_mean',
 'RandNLA.NegativeU.sampleVariance_contrast_mean',
 'RandNLA.NegativeU.calibration_coverage_interval',
 'RandNLA.NegativeU.selectedTraceEstimator_mean',
 'RandNLA.NegativeU.selectedTraceEstimator_mse',
 'RandNLA.NegativeU.residualProduct_from_cached',
 'RandNLA.NegativeU.originalDelta_eq_actual_fresh_mse',
 'RandNLA.NegativeU.original_basis_certificate',
 'RandNLA.NegativeUExample.sample_variance_count',
 'RandNLA.NegativeUExample.residual_projectors_nested',
 'RandNLA.NegativeUExample.U_sep_coverage_probability',
 'RandNLA.NegativeUExample.U_sep_acceptance_probability',
 'RandNLA.NegativeUExample.U_sep_complete_policy_mse_ratio',
 'RandNLA.NegativeUPower.useful_positive_residual_class',
]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(cmd,log,timeout=3600):
    print('Running:', ' '.join(map(str,cmd)),flush=True)
    proc=subprocess.run(list(map(str,cmd)),cwd=PROJECT,capture_output=True,text=True,timeout=timeout)
    (OUT/log).write_text(proc.stdout+proc.stderr)
    print('Exit:',proc.returncode,'log:',log,flush=True)
    return proc.returncode

def sources():
    paths={f'RandNLA.{p.stem}':p for p in (PROJECT/'RandNLA').glob('NegativeU*.lean')}
    imports={m:re.findall(r'^import\s+([\w.]+)\s*$',p.read_text(),re.M) for m,p in paths.items()}
    done=[]
    def visit(m,trail):
        if m in done:return
        if m in trail:raise RuntimeError('Cyclic new-module imports: '+m)
        for dep in imports[m]:
            if dep in paths:visit(dep,trail+[m])
        done.append(m)
    for m in sorted(paths):visit(m,[])
    return paths,imports,done

def main():
    paths,imports,order=sources()
    frozen_sources={m:sha(p) for m,p in paths.items()}
    assert 'RandNLA.NegativeUConfidence' in paths,'Public new import missing'
    build=run([LAKE,'build','RandNLA.NegativeUConfidence','RandNLA.MatrixConfidence',
               'RandNLA.HistoryConfidence','RandNLA'],'build.log')
    assert build==0,'Build failed; inspect build.log'

    external=sorted({d for ds in imports.values() for d in ds if d not in paths})
    merged=['\n'.join('import '+d for d in external)+'\nset_option autoImplicit false\n']
    segments=[]
    for mod in order:
        src=paths[mod].read_text()
        body=re.sub(r'^import\s+([\w.]+)\s*\n','',src,flags=re.M)
        segment='\n/- Exact source copy: '+str(paths[mod].relative_to(ROOT))+' -/\n'+body+'\n'
        merged.append(segment)
        segments.append({'module':mod,'source':str(paths[mod].relative_to(ROOT)),
                         'source_sha256':sha(paths[mod]),'body_sha256':hashlib.sha256(body.encode()).hexdigest()})
    audit=OUT/'AllNewProofsSkillAudit.lean'
    audit.write_text(''.join(merged))
    (OUT/'AUDIT_SOURCE_MAP.json').write_text(json.dumps({'method':'Exact source copies, only top-level imports removed; all external imports hoisted unchanged',
            'external_imports':external,'topological_order':order,'segments':segments},indent=2)+'\n')
    cmd=[sys.executable,str(CHECKER),str(audit),'--project',str(PROJECT),'--timeout','2400','--json']
    for name in REQUIRED:cmd.extend(['--require',name])
    code=run(cmd,'skill-check.json',timeout=2500)
    report=json.loads((OUT/'skill-check.json').read_text())
    assert code==0 and report['status']=='PASS',report.get('problems')
    decls=report['declarations']
    assert set(REQUIRED)<={d['name'] for d in decls},'A required exact declaration name is missing'
    assert all(not set(d['axioms'])-{'propext','Classical.choice','Quot.sound'} for d in decls)
    (OUT/'DECLARATIONS.json').write_text(json.dumps(decls,indent=2)+'\n')
    signatures=[]
    for d in decls:
        signatures.extend([d['name']+' : '+d['type'],'axioms: '+(', '.join(d['axioms']) or 'none'),''])
    (OUT/'PUBLIC_SIGNATURES.txt').write_text('\n'.join(signatures))
    (OUT/'required-signatures.json').write_text(json.dumps([d for d in decls if d['name'] in REQUIRED],indent=2)+'\n')

    # Explicit imported-module #print axioms audit, distinct from the source-copy checker.
    named=[d['name'] for d in decls if d['name'].startswith('RandNLA.') and not '._private.' in d['name']]
    assert set(REQUIRED)<=set(named),'A required actual imported declaration is missing'
    axsrc='import RandNLA.NegativeUConfidence\nset_option pp.universes true\n'
    axsrc+='\n'.join('#check @'+n+'\n#print axioms '+n for n in named)+'\n'
    (OUT/'AxiomAudit.lean').write_text(axsrc)
    axcode=run([LAKE,'env','lean','-j','1',OUT/'AxiomAudit.lean'],'signatures-and-axioms.log')
    assert axcode==0,'Imported declarations axiom audit failed'
    log=(OUT/'signatures-and-axioms.log').read_text()
    assert 'sorryAx' not in log and 'Lean.ofReduceBool' not in log
    sets=re.findall(r'depends on axioms:\s*\[([^\]]*)\]',log)
    assert sets,'No explicit transitive axiom sets were printed'
    normalized=[re.sub(r'\.\{[^}]*\}', '',s) for s in sets]
    assert all({a.strip() for a in s.split(',') if a.strip()}<=
               {'propext','Classical.choice','Quot.sound'} for s in normalized)
    printed=re.findall(r"'([^']+)' (?:depends on axioms:|does not depend on any axioms)",log)
    assert set(named)<=set(printed), sorted(set(named)-set(printed))

    # Scan every actual source through the skill's own comment/string stripper.
    spec=importlib.util.spec_from_file_location('mathproof_checker',CHECKER)
    checker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    forbidden=[]
    for mod in order:
        code_src=checker.strip_strings(checker.strip_comments(paths[mod].read_text()))
        for pattern,label in checker.FORBIDDEN_SOURCE:
            if pattern.search(code_src):forbidden.append([mod,label])
        for token in ['native_decide','Lean.ofReduceBool']:
            if re.search(r'\b'+re.escape(token)+r'\b',code_src):forbidden.append([mod,token])
    assert not forbidden,forbidden

    before=json.loads((OUT/'protected_hashes_before.json').read_text())
    changes=[p for p,h in before.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    assert not changes,changes
    assert frozen_sources=={m:sha(p) for m,p in paths.items()},'A new proof source changed during validation'
    build_artifacts=[]
    snap=OUT/'sources'
    snap.mkdir(exist_ok=True)
    for mod in order:
        p=paths[mod]
        (snap/p.name).write_text(p.read_text())
        ole=PROJECT/'.lake/build/lib/lean'/Path(*mod.split('.')).with_suffix('.olean')
        build_artifacts.append({'module':mod,'source':str(p.relative_to(ROOT)),
           'source_sha256':sha(p),'olean':str(ole.relative_to(ROOT)),
           'olean_exists':ole.is_file(),'olean_sha256':sha(ole) if ole.is_file() else None})
    assert all(a['olean_exists'] for a in build_artifacts)
    (OUT/'BUILD_ARTIFACTS.json').write_text(json.dumps(build_artifacts,indent=2)+'\n')
    (OUT/'MODULES.json').write_text(json.dumps(order,indent=2)+'\n')
    validation={'specification_date':'2026-10-21','completion_date':'2026-10-22','status':'PASS','build_exit':build,
        'skill_checker_exit':code,'skill_checker_status':report['status'],
        'skill_checker':str(CHECKER),'skill_checker_sha256':sha(CHECKER),
        'audit_source':str(audit.relative_to(ROOT)),'declaration_count':len(decls),
        'explicit_imported_axiom_audit_exit':axcode,
        'explicit_named_declarations_checked':len(named),'explicit_nonempty_axiom_sets':len(sets),
        'nonstandard_axioms':[],'forbidden_source_constructs':forbidden,
        'protected_files_checked':len(before),'protected_changes':changes,
        'new_modules':len(order),'all_compiled_artifacts_present':True,
        'lean_toolchain':(PROJECT/'lean-toolchain').read_text().strip(),
        'manifest_sha256':sha(PROJECT/'lake-manifest.json'),
        'no_stochastic_experiment':True,'new_oracle_queries':0,
        'remaining':['new endpoint measurable random-history lift and transport',
             'general useful power outside the declared structural class',
             'floating-point/QR/oracle program refinement',
             'multiple candidates/repeated or adaptive checks',
             'affordable valid rescue of saved development cohort actions',
             'scalar-range alternative and imported literature inequalities not formalized']}
    (OUT/'VALIDATION.json').write_text(json.dumps(validation,indent=2)+'\n')
    print('PASS:',len(order),'modules;',len(decls),'source-copy declarations;',len(before),'protected files unchanged',flush=True)

if __name__=='__main__':main()
