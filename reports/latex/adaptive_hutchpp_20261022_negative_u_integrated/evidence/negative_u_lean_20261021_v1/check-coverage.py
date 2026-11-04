"""Sequential standard-skill checks of the four prior-free coverage modules."""
from pathlib import Path
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CHECKER = Path('/Users/chenyixin/.agents/skills/mathproof-skill/scripts/lean_check.py')
PYTHON = Path('/tmp/hutchpp-lean-audit-venv/bin/python')
TARGETS = {
    'NegativeUSample': ['sampleVariance_mean', 'sampleVariance_nonneg'],
    'NegativeUNorm': ['candidateProductSq_mean', 'candidateProductSq_second_le'],
    'NegativeUProbability': ['nonnegative_markov_lower', 'sampleVariance_markov_lower',
                             'paley_zygmund_three'],
    'NegativeUCoverage': ['endpointSep_coverage', 'endpointSep_joint_safety',
                          'structural_endpointSep_certificate', 'endpointSep_coverage_sixteen'],
}
summary = {}
for mod, required in TARGETS.items():
    cmd = [str(PYTHON), str(CHECKER), str(ROOT / 'lean' / 'RandNLA' / (mod+'.lean')),
           '--project', str(ROOT/'lean'), '--json', '--timeout', '900']
    for name in required:
        cmd += ['--require', 'RandNLA.NegativeU.'+name]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (OUT/(mod+'-skill-check.json')).write_text(result.stdout)
    (OUT/(mod+'-skill-check.stderr')).write_text(result.stderr)
    report = json.loads(result.stdout) if result.stdout.strip().startswith('{') else {}
    summary[mod] = {'exit_code': result.returncode, 'status': report.get('status', 'NO REPORT'),
                    'declaration_count': len(report.get('declarations', [])), 'command': cmd}
    print(mod, summary[mod], flush=True)
(OUT/'coverage-skill-check-summary.json').write_text(json.dumps(summary, indent=2)+'\n')
raise SystemExit(0 if all(r['exit_code']==0 for r in summary.values()) else 1)
