"""Deterministic arithmetic validation; no random sampling or oracle calls."""
from fractions import Fraction as F
from math import comb
from decimal import Decimal, localcontext
from pathlib import Path
import csv, json
OUT=Path(__file__).resolve().parent
def dec(x):
    with localcontext() as ctx:
        ctx.prec=55
        return str(Decimal(x.numerator)/Decimal(x.denominator))
coverage=1-F(1,40)-F(59,75)**16
assert F(953489,1000000)<coverage<F(953490,1000000)
assert coverage<F(9535,10000)  # 95.35% is rounded, not an exact lower guarantee.
ell0,ellpaid=160-2,160-4-16
assert (ell0,ellpaid)==(158,140)
delta=-F(1,ell0)
with localcontext() as ctx:
    ctx.prec=55
    beta=F(14)+F(2,15)
    varradius2=4*F(19,16)*(beta*(F(1,140**2)+F(1,158**2))+F(2,140*158))
    radius=(Decimal(varradius2.numerator)/Decimal(varradius2.denominator)).sqrt()
    min_known=radius-Decimal(16)/Decimal(15*158)
    assert abs(radius-Decimal("0.08089408"))<Decimal(".000000005")
    assert min_known>Decimal("0.07414302")
    raw_old2=400*F(39,16)*(beta*(F(1,140**2)+F(1,158**2))+F(2,140*158))
    raw_old_radius=(Decimal(raw_old2.numerator)/Decimal(raw_old2.denominator)).sqrt()
    assert raw_old_radius-Decimal(16)/Decimal(15*158)>Decimal(1)/Decimal(7)
rows=[]
accept=F(0); mse=F(0)
for k in range(17):
    weight=F(comb(16,k),2**16)
    s0sq=F(4*k*(16-k),16*15)
    usep=-s0sq/F(40*158)
    assert delta<=usep
    chosen=usep<0
    assert chosen==(0<k<16)
    accept+=weight*chosen
    mse+=weight*(F(0) if chosen else F(1,ellpaid))
    scalar_endpoint=-F(1,3*158) if chosen else F(0)
    assert delta<=scalar_endpoint
    rows.append({"k":k,"multiplicity":comb(16,k),"probability":str(weight),
                 "S0_squared":str(s0sq),"U_sep":str(usep),"strict_accept":chosen,
                 "conditional_paid_MSE":str(F(0) if chosen else F(1,ellpaid))})
assert accept==F(32767,32768)
assert mse==F(1,4587520)
ratio=mse/F(1,ell0)
assert ratio==F(79,2293760)
tmax=F(1,100)
power_ratio=F(79,70)*(tmax**2+F(1,32768))/(1+tmax**2)
assert power_ratio==F(211167,1433743360)<1
margin=tmax**2/F(7)-(1-tmax)**2/F(25280)
assert margin<0
assert tmax**2/(1+tmax**2)==F(1,10001)
assert F(2,3)**7>F(1,20) and F(2,3)**8<F(1,20)
# Exact finite 3D matrix algebra, using projectors with rational entries.
def mm(a,b): return [[sum((x*y for x,y in zip(row,col)),F(0)) for col in zip(*b)] for row in a]
A=[[F(1,2),F(1,2),F(0)],[F(1,2),F(1,2),F(0)],[F(0),F(0),F(1)]]
R0=[[F(1),F(0),F(0)],[F(0),F(1),F(0)],[F(0),F(0),F(0)]]
Ra=[[F(1,2),-F(1,2),F(0)],[-F(1,2),F(1,2),F(0)],[F(0),F(0),F(0)]]
H0=mm(mm(R0,A),R0); Ha=mm(mm(Ra,A),Ra)
assert mm(Ra,R0)==Ra and mm(Ra,Ra)==Ra and mm(R0,R0)==R0
assert all(x==0 for row in Ha for x in row)
assert H0==[[F(1,2),F(1,2),F(0)],[F(1,2),F(1,2),F(0)],[F(0),F(0),F(0)]]
result={"status":"PASS","method":"exact rational arithmetic and finite count enumeration; no stochastic experiment",
"checking_count_cases":17,"calibration_coverage":str(coverage),"calibration_decimal":dec(coverage),
"Delta":str(delta),"Delta_decimal":dec(delta),"known_envelope_radius":str(radius),
"known_envelope_minimum_endpoint":str(min_known),"U_old_possible_values":["0","1/7"],
"strict_acceptance":str(accept),"strict_acceptance_percent":dec(100*accept),
"complete_policy_MSE":str(mse),"complete_policy_original_ratio":str(ratio),
"complete_policy_original_ratio_decimal":dec(ratio),"ratio_percent_of_original":dec(100*ratio),
"five_dimensional_ratio_upper":str(power_ratio),"five_dimensional_ratio_upper_decimal":dec(power_ratio),
"five_dimensional_worst_sufficient_endpoint_upper":str(margin),
"five_dimensional_retained_variance_fraction_upper":"1/10001",
"scalar_range_confidence_s16":dec(1-F(3,4)**15),"seven_check_infimum":dec(F(2,3)**7),
"norm_allowance_minimum_possible_check_count_for_95_percent":8,
"new_stochastic_experiments":0,"new_oracle_queries":0,"new_Lean_builds":0}
(OUT/"EXACT_VALUES.json").write_text(json.dumps(result,indent=2)+"\n")
with (OUT/"EXACT_17_COUNT_CASES.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps(result,indent=2))
