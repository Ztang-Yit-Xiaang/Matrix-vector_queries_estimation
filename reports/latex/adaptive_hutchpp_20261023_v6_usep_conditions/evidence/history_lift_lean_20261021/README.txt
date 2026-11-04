Measurable random-prehistory Hutch++ checking certificate
2026-10-21

Public import: lean/RandNLA/HistoryConfidence.lean
Namespace: RandNLA.HistoryCertificate

This is the history/conditioning extension of the completed fixed-model
known-prior certificate in results/matrix_certificate_lean_20261021/.
The latter formalizes the factor15 input to current report T13, Theorem6.3,
from T14, Lemma A.1. The prior register pins the exact October19 integrated
and report_v5 sources by hash. No historical constants or newer observable-norm
theorem are substituted here. The chain remains 15 -> 8 -> 32 -> 64/s -> radius8.

THE CHECKED STATEMENT

Let H have any measurable space and probability law nu. At every history h,
m(h) is a valid FrozenModel: symmetric A, nested symmetric idempotent residual
projectors, and a valid nonnegative prior M(h) on ||H0(h)||_F. The matrix
coordinates and prior are measurable. The appropriate charged budget record
b(h) has measurable raw fields and a positive checking-pair count n(h).
The confidence allowance delta(h) is measurable and in (0,1).

The checking space is an infinite product of independent Rademacher probe
pairs, independent of H. Only the first n(h) pairs are read. Every finite
prefix is proved to have exactly the finite checkingLaw from the matrix
certificate, with no deterministic cap on n(h).

For the actual pair-average contrast Dhat(h,w), comparison target Delta(h),
and unchanged known-prior radius r(h), define

  Coverage := {Delta <= Dhat+r}
  JointHarm := {Dhat+r <= 0 AND 0 < Delta}.

The concrete theorems prove these events measurable and prove

  P(Coverage | complete prechecking history) >= 1-delta(H), a.s.
  P(JointHarm | complete prechecking history) <= delta(H), a.s.
  P(Coverage) >= 1-E[delta(H)]
  P(JointHarm) <= E[delta(H)].

Constant-delta corollaries give the usual 1-delta/delta bounds.
Conditional probability is represented by conditional expectation of the
actual event indicator. The regular conditional stream law and indicator
identity are proved, rather than assumed to be the desired tail inequality.
H needs no standard-Borel assumption. The stream is standard Borel and
nonempty by its countable product of finite Boolean coordinates.

TWO DISTINCT COMPARATORS

OriginalComparison:
  original unchecked reference: B-baselineConstruction
  paid candidate: B-committedConstruction-normInformation-2*n

PaidComparison:
  both actions: B-committedConstruction-normInformation-2*n

The budget records prove every final count positive and s=2*n>=2. Their
semantic input is that construction is the actual union of paid calls,
including cached calls, with norm-information cost charged separately here.

PUBLIC ENTRY POINTS

  original_history_certificate / paid_history_certificate
    Product construction, arbitrary measurable delta(h): global + conditional.

  original_history_fixed_confidence / paid_history_fixed_confidence
    Product construction, fixed delta: global + conditional.

  original_procedure_certificate / paid_procedure_certificate
    Existing probability space P with measurable complete history X and
    stream Y, explicitly assumed IndepFun X Y P and P.map Y=streamLaw.
    Joint and conditional laws are derived, and both concrete matrix bounds
    transfer. The global allowance is integral delta d(P.map X).

Exact fully explicit Lean signatures for every registered public declaration
are in signatures-and-axioms.log; the main interfaces and structure constructors
are also extracted in PUBLIC_SIGNATURES.txt. AxiomAudit.lean reproduces them.

ASSUMPTIONS AND LIMITS

M(h) may depend on earlier random information. It must be valid before this
fresh checking stream is read. A norm estimate from that same stream does not
fit this interface. A merely probabilistic earlier norm bound needs its own
validity event and joint failure accounting. No universal bound-acquisition
procedure is asserted.

This is one comparison fixed by prechecking history. Selecting among multiple
candidates after inspecting checks, or repeatedly testing without allocating
joint error, is not covered by the single-event result. A confidence allowance
chosen after inspecting this stream is also outside the interface.

JointHarm is acceptance AND positive true comparison difference. Its
conditional guarantee conditions on history, not on acceptance. No bound on
P(harm | acceptance), useful acceptance rate, or repayment follows here.

No obligation remains within the stated measurable-history checking lift once
the recorded builds/audits pass. For a whole adaptive estimator, the next
unformalized step is construction of the post-check selected fresh-final
estimator and its conditional unbiasedness/MSE on the joint process. The
fixed-action fresh-final MSE theorems remain available in the prior package.
Executable oracle/QR refinement, multi-check control, affordable information,
and the first scientific missing premise of useful paid-policy repayment
remain separate. The T14 trace-form/spectral refinements and the newer
all-pairs/observable-norm theorem were not added or changed.

EVIDENCE AND REPRODUCTION

  MODULES.json                 Seven new compiled modules
  ASSUMPTION_REGISTER.json     Exact model, versions, scope and remaining work
  DEPENDENCY_REGISTER.json     Acyclic proof dependency map
  DECLARATIONS.json            All registered public named declarations
  AxiomAudit.lean              #check / #print axioms for those declarations
  signatures-and-axioms.log    Exact signatures and transitive axiom sets
  build.log                   Aggregate build of new and existing public imports
  matrix-axioms-regression.log Earlier 195-declaration audit rerun read-only
  legacy-axioms-regression.log Historical 28-lemma audit rerun read-only
  BUILD_ARTIFACTS.json         Source and compiled .olean fingerprints
  VALIDATION.json              Machine-readable validation and preservation
  protected_hashes_before.json Pre-turn hashes of existing source/report/data
  CONCURRENT_CHANGES.json      Separately recorded concurrent presentation edits
  INDEPENDENT_REVIEW.txt       Independent interface/scope review
  validate.py                 Reproducible validator

Run from the workspace in the existing virtual environment:
  /tmp/hutchpp-lean-audit-venv/bin/python results/history_lift_lean_20261021/validate.py

The validator permits only the standard Lean axioms propext, Classical.choice,
and Quot.sound. It rejects proof holes/custom axioms/native-decision/unsafe
source constructs, checks all registered declarations and compiled artifacts,
and verifies the protected hashes. Three concurrent v28 presentation updates
(opening speaker notes, revision validation and slide changelog) are retained
and recorded with exact before/after hashes; the validator permits only those
reviewed external changes. Existing reports, presentations and data are not
edited by this proof task. No experiment or matrix-vector query is run.
