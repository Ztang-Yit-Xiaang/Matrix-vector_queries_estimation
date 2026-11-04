"""Record the actual new-module import DAG without invoking Lean.

This is an import/dependency inventory, not a replacement for kernel checking
or exact theorem-signature/axiom inspection. Rerun after adding a public import.
"""
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / 'lean'
OUT = Path(__file__).resolve().parent
new_paths = sorted((LEAN / 'RandNLA').glob('NegativeU*.lean'))
new_names = {'RandNLA.' + p.stem for p in new_paths}
imports = {}
paths = {}

def load(name):
    if name in imports or not (name == 'RandNLA' or name.startswith('RandNLA.')):
        return
    path = LEAN / (name.replace('.', '/') + '.lean')
    if not path.is_file():
        raise RuntimeError('Missing local import: ' + name)
    source = path.read_text()
    direct = re.findall(r'^(?:public\s+)?import\s+(\S+)', source, re.M)
    imports[name] = direct
    paths[name] = str(path.relative_to(ROOT))
    for dep in direct:
        load(dep)

for path in new_paths:
    load('RandNLA.' + path.stem)

order = []
seen = set()
active = []
def visit(name):
    if name in seen:
        return
    if name in active:
        raise RuntimeError('Import cycle: ' + ' -> '.join(active+[name]))
    active.append(name)
    for dep in imports[name]:
        if dep in imports:
            visit(dep)
    active.pop()
    seen.add(name)
    order.append(name)

for name in sorted(new_names):
    visit(name)

components = [
    {'id': 'finite_sign_law', 'depends_on': [],
     'source': ['RandNLA.RademacherModel'],
     'statement': 'Actual finite product of equiprobable coordinate signs, moments, and quadratic mean/variance.'},
    {'id': 'frobenius_algebra', 'depends_on': [],
     'source': ['RandNLA.ResidualGeometry', 'RandNLA.FourthAlgebra'],
     'statement': 'Entrywise squared Frobenius quantities, off-diagonal comparison and multiplication bound.'},
    {'id': 'sample_statistics', 'depends_on': ['finite_sign_law'],
     'source': ['RandNLA.NegativeUSample', 'RandNLA.PairStatistics'],
     'statement': 'Ordinary s-observation sample variance; actual iid-law unbiasedness and nonnegativity.'},
    {'id': 'product_norm_moments', 'depends_on': ['finite_sign_law', 'frobenius_algebra'],
     'source': ['RandNLA.NegativeUNorm'],
     'statement': 'T(g)=g^T H^T H g, E T=FrobeniusSq H and E T^2<=3(FrobeniusSq H)^2.'},
    {'id': 'markov_lower_event', 'depends_on': ['sample_statistics'],
     'source': ['RandNLA.NegativeUProbability'],
     'statement': 'Actual baseline sample-variance Markov lower bound, including the zero-variance branch.'},
    {'id': 'paley_zygmund', 'depends_on': ['product_norm_moments'],
     'source': ['RandNLA.NegativeUProbability'],
     'statement': 'Nonnegative-square integral proof of the one-observation product-norm detection bound.'},
    {'id': 'repeated_norm_event', 'depends_on': ['paley_zygmund', 'finite_sign_law'],
     'source': ['RandNLA.NegativeUCoverage'],
     'statement': 'Independent checking coordinates give the actual rectangular-event miss probability and power-s failure allowance, with zero norm handled.'},
    {'id': 'raw_coverage_and_joint_safety', 'depends_on': ['markov_lower_event', 'repeated_norm_event', 'frobenius_algebra'],
     'source': ['RandNLA.NegativeUCoverage'],
     'statement': 'Good-event deterministic domination plus a union bound; separate strict-acceptance/nonnegative-Delta joint event.'},
    {'id': 'all_pairs_algebra', 'depends_on': ['sample_statistics'],
     'source': ['RandNLA.NegativeUAlgebra'],
     'statement': 'Ordinary sample variance as the dependent all-pairs average, paired contrast identity and actual paired-kernel expectation; exact calibration arithmetic.'},
    {'id': 'fixed_fresh_estimator', 'depends_on': ['finite_sign_law'],
     'source': ['RandNLA.FrozenEstimator'],
     'statement': 'Actual fresh-final product law, unbiased fixed-basis trace estimator and squared-error integral.'},
    {'id': 'structural_budget_interface', 'depends_on': ['raw_coverage_and_joint_safety', 'fixed_fresh_estimator'],
     'source': ['RandNLA.NegativeUInterface'],
     'statement': 'Prior-free orthonormal nested actions, fully charged positive counts, actual fresh-MSE interpretation and cached-product identity.'},
    {'id': 'selected_fresh_policy', 'depends_on': ['fixed_fresh_estimator'],
     'source': ['RandNLA.NegativeUPolicy'],
     'statement': 'Checking/final product law; selection reads checking only; actual joint selected expectation and paid-count MSE mixture.'},
    {'id': 'exact_example_geometry', 'depends_on': ['finite_sign_law', 'fixed_fresh_estimator'],
     'source': ['RandNLA.NegativeUExample'],
     'statement': 'Explicit Fin3 matrix/bases, actual residuals, fair scalar law and variances1/0.'},
    {'id': 'fair_sixteen_law', 'depends_on': ['finite_sign_law'],
     'source': ['RandNLA.NegativeUExampleLaw'],
     'statement': 'Exact probability1-2^-15 that sixteen iid fair finite predicates mix both values.'},
    {'id': 'binary_sample_statistics', 'depends_on': ['fair_sixteen_law'],
     'source': ['RandNLA.NegativeUExampleStatistics'],
     'statement': 'Binary ordinary sample variance4k(16-k)/(16*15), bounds and strict-positivity event.'},
    {'id': 'exact_example_endpoint_and_policy', 'depends_on': ['exact_example_geometry', 'fair_sixteen_law', 'binary_sample_statistics', 'selected_fresh_policy'],
     'source': ['RandNLA.NegativeUExampleEndpoint'],
     'statement': 'Every-transcript coverage separately from exact acceptance, then actual selected policy MSE and original-baseline ratio.'},
    {'id': 'exact_example_general_endpoint_bridge', 'depends_on': ['exact_example_endpoint_and_policy', 'raw_coverage_and_joint_safety'],
     'source': ['RandNLA.NegativeUExampleBridge'],
     'statement': 'Identifies the specialized endpoint with the actual same-batch U_sep and transfers coverage/acceptance/paid-policy statements.'},
    {'id': 'positive_residual_geometry', 'depends_on': ['product_norm_moments', 'sample_statistics'],
     'source': ['RandNLA.NegativeUPower'],
     'statement': 'Explicit Fin5 block class; actual residuals, variances1+t^2/t^2, product bound and beneficial small residuals.'},
    {'id': 'positive_residual_power_and_policy_target', 'depends_on': ['positive_residual_geometry', 'all_pairs_algebra', 'raw_coverage_and_joint_safety', 'binary_sample_statistics', 'fair_sixteen_law', 'selected_fresh_policy'],
     'source': ['RandNLA.NegativeUPowerEndpoint'],
     'statement': 'Currently compiling target: for0<t<=1/100, actual acceptance>=1-2^-15 and complete paid-policy MSE ratio upper bound; not asserted checked by this register.'}
]
component_ids = set()
for component in components:
    if not set(component['depends_on']) <= component_ids:
        raise RuntimeError('Non-topological mathematical component: '+component['id'])
    component_ids.add(component['id'])

register = {
    'task_date': '2026-10-21',
    'prepared_date': '2026-10-22',
    'timezone': 'America/Chicago',
    'status': 'ACTUAL_IMPORT_DAG_RECORDED; FINAL_BUILD_AND_AXIOM_VALIDATION_PENDING',
    'edge_orientation': 'Each module lists the modules it imports directly; topological orders place prerequisites before consumers.',
    'inventory_method': 'Read actual import statements in every lean/RandNLA/NegativeU*.lean and recursively resolve local RandNLA imports; external Mathlib imports are terminal dependencies. No Lean process is invoked.',
    'new_modules': {name: {'source': paths[name], 'direct_imports': imports[name],
                           'new_module_dependencies': [dep for dep in imports[name] if dep in new_names],
                           'existing_local_dependencies': [dep for dep in imports[name] if dep in imports and dep not in new_names]}
                    for name in sorted(new_names)},
    'existing_local_import_closure': {name: {'source': paths[name], 'direct_imports': imports[name]}
                                     for name in sorted(imports) if name not in new_names},
    'new_module_topological_order': [name for name in order if name in new_names],
    'complete_local_topological_order': order,
    'local_import_graph_acyclic': True,
    'mathematical_components_in_topological_order': components,
    'mathematical_component_graph_acyclic': True,
    'not_a_claim': 'The declared mathematical dependency map does not replace the actual kernel proof terms or transitive axiom audit. Final exact signatures and axiom sets are separate evidence.',
    'scope_boundaries': ['new conditional-history lift OPEN', 'procedure transport OPEN',
                         'execution-level oracle/QR/floating-point refinement OPEN',
                         'multiple/repeated-check control OPEN', 'no stochastic experiment or new oracle query'],
    'refresh_command': '/tmp/hutchpp-lean-audit-venv/bin/python results/negative_u_lean_20261021_v1/refresh-dependency-register.py'
}
(OUT/'DEPENDENCY_REGISTER.json').write_text(json.dumps(register, indent=2)+'\n')
print(json.dumps({'new_module_count':len(new_names), 'local_closure_count':len(imports),
                  'acyclic':True, 'output':'DEPENDENCY_REGISTER.json'}))
