"""Deterministic editorial checks of existing closed-form results; no simulation."""
from fractions import Fraction as F
from pathlib import Path
import json, math

def check_values():
    coverage = 1 - F(1, 40) - F(59, 75)**16
    detection = 1 - F(1, 2)**15
    radius = 2 * math.sqrt(
        .95 / (16*.05)
        * ((14+2/15)*(1/140**2+1/158**2)+2/(140*158))
    )
    lower = radius-16/(15*158)
    paid_mse = F(1, 2)**15 / 140
    paid_ratio = paid_mse / F(1, 158)
    positive_ratio = F(79,70) * (F(1,10000)+F(1,32768))/(1+F(1,10000))
    assert paid_mse == F(1,4587520)
    assert paid_ratio == F(79,2293760)
    assert positive_ratio == F(211167,1433743360)
    assert float(coverage) >= .953489
    assert abs(radius-.0808940754654) < 1e-13
    assert lower > .07414302
    transcripts=[]
    old_radius = 20*math.sqrt(
        39/16 * ((14+2/15)*(1/140**2+1/158**2)+2/(140*158))
    )
    for n in range(17):
        sample = F(4*n*(16-n),16*15)
        endpoint = -sample/(40*158)
        norm = 0 if n==0 else 10
        old_raw = -float(sample)/158 + (old_radius if norm else 0)
        old = min(2*norm/140,old_raw)
        assert endpoint >= -F(1,5925) > -F(1,158)
        assert (endpoint<0) == (0<n<16)
        assert abs(old-(0 if n==0 else 1/7)) < 1e-14
        transcripts.append({'twos':n,'sample_variance':str(sample),
                            'U_sep':str(endpoint),'U_old':old})
    assert F(2,3)**7 > F(1,20)
    assert F(25280,10000)<F(68607,10000)
    return {
        'method':'exact rational or closed-form deterministic calculation; no random draws',
        'coverage_lower_bound':str(coverage),'coverage_decimal':float(coverage),
        'perfect_detection':str(detection),'perfect_detection_decimal':float(detection),
        'known_envelope_radius':radius,'endpoint_lower_bound':lower,
        'perfect_policy_mse':str(paid_mse),'perfect_policy_ratio':str(paid_ratio),
        'positive_policy_ratio_upper':str(positive_ratio),
        'positive_policy_ratio_decimal':float(positive_ratio),
        'scalar_nominal_coverage_s16':1-(3/4)**15,
        'scalar_width_threshold_d500':math.sqrt(140/158)/(500*499),
        'transcripts':transcripts,
    }

if __name__=='__main__':
    target=Path(__file__).with_name('EXACT_VALUES.json')
    target.write_text(json.dumps(check_values(),indent=2)+'\n')
    print('Existing constants and all 17 exact-example observation counts agree.')
