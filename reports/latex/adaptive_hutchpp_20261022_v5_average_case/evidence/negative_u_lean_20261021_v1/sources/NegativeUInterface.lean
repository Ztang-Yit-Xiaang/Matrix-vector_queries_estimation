import RandNLA.NegativeUCoverage
import RandNLA.NegativeUPolicy

/-! Prior-free structural and paid-budget interfaces for U_sep. The nested
research actions are retained without a known norm field. The confidence
argument itself uses no nesting. Oracle cost attribution is an explicit
semantic boundary, not a claim about an executable range finder. -/

open MeasureTheory ProbabilityTheory

namespace RandNLA.NegativeU
noncomputable section
open RademacherModel

structure StructuralActions (d r0 ra : Type*) [Fintype d] [DecidableEq d]
    [Fintype r0] [DecidableEq r0] [Fintype ra] [DecidableEq ra] where
  A : Matrix d d ℝ
  Q0 : Matrix d r0 ℝ
  Qa : Matrix d ra ℝ
  symmetric : A.transpose = A
  baseline_orthonormal : Q0.transpose * Q0 = 1
  candidate_orthonormal : Qa.transpose * Qa = 1
  nested : residualProjector Qa * residualProjector Q0 = residualProjector Qa

structure ChargedBudget where
  budget : ℕ
  baselineConstruction : ℕ
  committedConstruction : ℕ
  checks : ℕ
  checks_ge_two : 2 ≤ checks
  baseline_committed : baselineConstruction ≤ committedConstruction
  paid_feasible : committedConstruction + checks < budget

namespace ChargedBudget
def originalProbes (b : ChargedBudget) : ℕ := b.budget - b.baselineConstruction
def paidProbes (b : ChargedBudget) : ℕ := b.budget - (b.committedConstruction + b.checks)

theorem originalProbes_pos (b : ChargedBudget) : 0 < b.originalProbes := by
  have := b.paid_feasible
  have := b.baseline_committed
  unfold originalProbes
  omega

theorem paidProbes_pos (b : ChargedBudget) : 0 < b.paidProbes := by
  have := b.paid_feasible
  unfold paidProbes
  omega

theorem original_ledger (b : ChargedBudget) :
    b.baselineConstruction + b.originalProbes = b.budget := by
  have := b.paid_feasible
  have := b.baseline_committed
  unfold originalProbes
  omega

theorem paid_ledger (b : ChargedBudget) :
    b.committedConstruction + b.checks + b.paidProbes = b.budget := by
  have := b.paid_feasible
  unfold paidProbes
  omega
end ChargedBudget

variable {d r0 ra : Type*} [Fintype d] [DecidableEq d]
  [Fintype r0] [DecidableEq r0] [Fintype ra] [DecidableEq ra]

namespace StructuralActions
def H0 (m : StructuralActions d r0 ra) : Matrix d d ℝ :=
  residualProjector m.Q0 * m.A * residualProjector m.Q0
def Ha (m : StructuralActions d r0 ra) : Matrix d d ℝ :=
  residualProjector m.Qa * m.A * residualProjector m.Qa

theorem Ha_symmetric (m : StructuralActions d r0 ra) : m.Ha.transpose = m.Ha :=
  residual_symmetric m.A (residualProjector m.Qa) m.symmetric (basis_residual_symmetric m.Qa)

theorem H0_symmetric (m : StructuralActions d r0 ra) : m.H0.transpose = m.H0 :=
  residual_symmetric m.A (residualProjector m.Q0) m.symmetric (basis_residual_symmetric m.Q0)
end StructuralActions

/-- Full products Ag and cached AQ suffice algebraically. No new oracle
product occurs on the right once those two inputs have been paid for. -/
theorem residualProduct_from_cached (A : Matrix d d ℝ) (Q : Matrix d ra ℝ)
    (g : d → ℝ) :
    (residualProjector Q * A * residualProjector Q).mulVec g =
      (residualProjector Q).mulVec
        (A.mulVec g - (A * Q).mulVec (Q.transpose.mulVec g)) := by
  simp only [residualProjector, ← Matrix.mulVec_mulVec,
    Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub]

/-- The original target is the difference of actual independent fresh-final
MSEs with distinct fully charged original and candidate denominators. -/
theorem originalDelta_eq_actual_fresh_mse (m : StructuralActions d r0 ra)
    (b : ChargedBudget) :
    mseDifference m.Ha m.H0 b.paidProbes b.originalProbes =
      (∫ g, (frozenTraceEstimator m.A m.Qa b.paidProbes g - Matrix.trace m.A) ^ 2
        ∂finalProbeLaw d b.paidProbes) -
      (∫ g, (frozenTraceEstimator m.A m.Q0 b.originalProbes g - Matrix.trace m.A) ^ 2
        ∂finalProbeLaw d b.originalProbes) := by
  rw [frozenTraceEstimator_mse m.A m.Qa m.candidate_orthonormal
      b.paidProbes b.paidProbes_pos,
    frozenTraceEstimator_mse m.A m.Q0 m.baseline_orthonormal
      b.originalProbes b.originalProbes_pos]
  rfl

/-- Actual frozen nested actions with no supplied norm, moment or tail input.
The pointwise geometric nesting field is not needed by this endpoint. -/
theorem original_basis_certificate (m : StructuralActions d r0 ra)
    (b : ChargedBudget) (θ δ : ℝ) (hθ : 0 < θ) (hθ1 : θ < 1) (hδ : 0 < δ) :
    (1 - δ - normFailureAllowance b.checks θ ≤ (batchLaw d b.checks).real
      {w | mseDifference m.Ha m.H0 b.paidProbes b.originalProbes ≤
        endpointSep m.Ha m.H0 b.paidProbes b.originalProbes θ δ b.checks w}) ∧
    ((batchLaw d b.checks).real
      {w | endpointSep m.Ha m.H0 b.paidProbes b.originalProbes θ δ b.checks w < 0 ∧
        0 ≤ mseDifference m.Ha m.H0 b.paidProbes b.originalProbes} ≤
      δ + normFailureAllowance b.checks θ) := by
  have hLa : (0 : ℝ) < b.paidProbes := by exact_mod_cast b.paidProbes_pos
  have hL0 : (0 : ℝ) < b.originalProbes := by exact_mod_cast b.originalProbes_pos
  exact ⟨endpointSep_coverage m.Ha m.H0 m.Ha_symmetric _ _ θ δ b.checks
      b.checks_ge_two hLa hL0 hθ hθ1 hδ,
    endpointSep_joint_safety m.Ha m.H0 m.Ha_symmetric _ _ θ δ b.checks
      b.checks_ge_two hLa hL0 hθ hθ1 hδ⟩

end
end RandNLA.NegativeU
