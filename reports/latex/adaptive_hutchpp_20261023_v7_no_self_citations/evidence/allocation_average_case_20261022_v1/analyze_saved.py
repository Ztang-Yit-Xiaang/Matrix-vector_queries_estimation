"""Deterministic reanalysis only. Exact arithmetic on saved decimal outputs."""
import csv, json, hashlib
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
curve=ROOT/'q_finding/results_20261019_v1/main/risk_curves_by_q.csv'
sweep=ROOT/'results/allocation_fraction_sweep_20261021_v1/fraction_sweep_summary.csv'
by=defaultdict(lambda:defaultdict(dict))
rank_errors=[]
for x in csv.DictReader(curve.open()):
    if x['split']!='test': continue
    m,q=int(x['m']),int(x['q'])
    by[m][x['id']][q]=F(x['frobenius_scaled_mse'])
    if int(x['rank_min'])!=q or int(x['rank_max'])!=q or int(x['ell_min'])!=m-2*q or int(x['ell_max'])!=m-2*q:
        rank_errors.append((x['id'],m,q))
assert not rank_errors,rank_errors[:3]
results=[]
for m,cases in sorted(by.items()):
    grid=list(range(m//2))
    assert all(sorted(v)==grid for v in cases.values())
    J={q:sum((v[q] for v in cases.values()),F(0))/len(cases) for q in grid}
    V={q:(m-2*q)*J[q] for q in grid}
    D={q:V[q]-V[q+1] for q in grid[:-1]}
    violations=[q for q in grid[:-2] if D[q+1]>D[q]]
    indiv_violations=0
    for v in cases.values():
        individualV={q:(m-2*q)*v[q] for q in grid}
        if any(individualV[q]-2*individualV[q+1]+individualV[q+2]<0 for q in grid[:-2]):
            indiv_violations+=1
    opt=min(grid,key=J.get); k=(24*m+50)//100
    thresholds=lambda j: 2*V[j]/(m-2*j)
    results.append({'m':m,'matrices':len(cases),'integer_widths':len(grid),
        'mean_diminishing_gain_violations_exact':violations,
        'individual_matrices_with_diminishing_gain_violations':indiv_violations,
        'recorded_mean_optimal_q':opt,'recorded_mean_optimal_fraction':opt/m,
        'q24':k,'mean24_over_integer_min':float(J[k]/J[opt]),
        'local_condition_at_recorded_min':bool(D[opt]<=thresholds(opt)<=D[opt-1]),
        'local_condition_at_24':bool(D[k]<=thresholds(k)<=D[k-1]),
        'local_values_at_24':{'previous_mean_variance_drop':float(D[k-1]),
            'threshold':float(thresholds(k)),'next_mean_variance_drop':float(D[k])},
        'normalized_risk24':float(J[k]),'normalized_risk_integer_min':float(J[opt])})
rows=[x for x in csv.DictReader(sweep.open()) if x['policy'].startswith('fraction_')]
assert len(rows)==49
vals={int(x['policy'][9:11]):F(x['mean_normalized_mse']) for x in rows}
b=min(vals,key=vals.get); v24=vals[24]
assert v24 <= F(103524,100000)*vals[b]
report={'method':'Exact rational arithmetic on recorded decimal values; not exact matrix risks or population confidence bounds.',
    'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (curve,sweep)},
    'all_recorded_ranks_full':not rank_errors,'per_budget':results,
    'fraction_grid':{'choices':49,'best_percent':b,'risk24':float(v24),
      'best_recorded_risk':float(vals[b]),'risk24_over_recorded_min':float(v24/vals[b]),
      'certified_decimal_inequality':'recorded mean24 <= 1.03524 * recorded mean for EVERY fraction 1%-49%',
      'within_5pct_best':[k for k in sorted(vals) if vals[k]<=F(105,100)*vals[b]],
      'rank24':1+sum(v<v24 for v in vals.values())}}
(OUT/'SAVED_AVERAGE_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
