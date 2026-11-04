"""Deterministic rational cross-checks; no random draws or operator products."""
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path
import json

DEST = Path(__file__).resolve().parent

def record(x):
    with localcontext() as ctx:
        ctx.prec = 45
        return {"exact": str(x), "decimal": str(Decimal(x.numerator) / Decimal(x.denominator))}

def main():
    eps = F(59,75)**16
    coverage = 1-F(1,40)-eps
    rows=[]
    for k in range(17):
        sv=F(4*k*(16-k),16*15)
        u=-sv/F(40*158)
        rows.append({"k":k,"sample_variance":record(sv),"U_sep":record(u),
                     "covers_delta":F(-1,158)<=u,"strict_accept":u<0})
    reject=F(1,2**15)
    t=F(1,100)
    ratio=F(79,70)*(t*t+reject)/(1+t*t)
    out={
      "method":"exact rational arithmetic; no stochastic experiment or oracle query",
      "epsilon_norm":record(eps),"total_failure_allowance":record(F(1,40)+eps),
      "coverage_lower":record(coverage),
      "at_least_95_percent":coverage>=F(19,20),
      "literal_at_least_95_35_percent":coverage>=F(9535,10000),
      "observed_ratio_threshold":record(F(1,40)*F(140,2*158)),
      "exact_removal_delta":record(F(-1,158)),
      "exact_removal_acceptance":record(1-reject),
      "exact_removal_full_policy_ratio":record(F(158,140)*reject),
      "positive_residual_t":record(t),"positive_residual_variance":record(t*t),
      "positive_residual_delta":record(t*t/140-(1+t*t)/158),
      "positive_residual_margin_holds":25280*t*t<7*(1-t)**2,
      "positive_residual_informal_exact_policy_ratio":record(ratio),
      "positive_residual_formal_upper_target":record(ratio),
      "seven_check_norm_allowance_infimum":record(F(2,3)**7),
      "transcript_counts":rows,
      "scope":"Numbers cross-check derivations; Lean proof status is in VALIDATION.json, not inferred here."
    }
    assert all(r["covers_delta"] for r in rows)
    assert [r["k"] for r in rows if r["strict_accept"]]==list(range(1,16))
    assert coverage>F(19,20) and coverage<F(9535,10000)
    assert ratio==F(211167,1433743360)
    (DEST/'EXACT_ARITHMETIC.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS: exact calibration, all 17 transcript-count cases, and positive-residual constants')

if __name__=='__main__':
    main()
