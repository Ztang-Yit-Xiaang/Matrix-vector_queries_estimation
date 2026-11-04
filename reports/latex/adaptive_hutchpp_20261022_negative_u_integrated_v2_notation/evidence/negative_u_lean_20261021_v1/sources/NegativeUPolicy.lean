import RandNLA.FrozenEstimator
import RandNLA.Chain

/-!
Actual selected-final estimators on a finite checking space, with an independent
fresh coordinate-Rademacher final batch. This closes the probability mixture
step; a separate example must identify its actual acceptance event and risks.
No known norm prior or coverage premise occurs here.
-/

open MeasureTheory ProbabilityTheory

namespace RandNLA.NegativeU

noncomputable section

open RademacherModel

variable {Ω d r0 ra : Type*} [Fintype Ω] [MeasurableSpace Ω]
  [DiscreteMeasurableSpace Ω] [Fintype d] [DecidableEq d]
  [Fintype r0] [DecidableEq r0] [Fintype ra] [DecidableEq ra]

/-- The checking and final arrays are independent by the product construction. -/
def selectedFinalLaw (μ : Measure Ω) (ell : ℕ) :
    Measure (Ω × (Fin ell → SignCube d)) :=
  μ.prod (finalProbeLaw d ell)

/-- Accept on `C`, otherwise return to the baseline using the same paid count. -/
def selectedTraceEstimator (A : Matrix d d ℝ) (Q0 : Matrix d r0 ℝ)
    (Qa : Matrix d ra ℝ) (ell : ℕ) (C : Set Ω)
    (z : Ω × (Fin ell → SignCube d)) : ℝ := by
  classical
  exact if z.1 ∈ C then frozenTraceEstimator A Qa ell z.2
    else frozenTraceEstimator A Q0 ell z.2

private theorem integral_choice (μ : Measure Ω) [IsProbabilityMeasure μ]
    (C : Set Ω) [DecidablePred (· ∈ C)] (a b : ℝ) :
    (∫ ω, (if ω ∈ C then a else b) ∂μ) = μ.real C * a + (1 - μ.real C) * b := by
  classical
  have heq : (fun ω : Ω => if ω ∈ C then a else b) =
      fun ω => C.indicator (fun _ => a) ω + Cᶜ.indicator (fun _ => b) ω := by
    funext ω
    by_cases h : ω ∈ C <;> simp [h]
  rw [heq, integral_add Integrable.of_finite Integrable.of_finite,
    integral_indicator_const a (MeasurableSet.of_discrete),
    integral_indicator_const b (MeasurableSet.of_discrete)]
  simp only [smul_eq_mul]
  rw [probReal_compl_eq_one_sub (MeasurableSet.of_discrete)]

/-- The selected estimator is unbiased, derived on the joint checking/final
law rather than assumed as a conditional-risk premise. -/
theorem selectedTraceEstimator_mean (μ : Measure Ω) [IsProbabilityMeasure μ]
    (A : Matrix d d ℝ) (Q0 : Matrix d r0 ℝ) (Qa : Matrix d ra ℝ)
    (hQ0 : Q0.transpose * Q0 = 1) (hQa : Qa.transpose * Qa = 1)
    (ell : ℕ) (hell : 0 < ell) (C : Set Ω) :
    (∫ z, selectedTraceEstimator A Q0 Qa ell C z ∂selectedFinalLaw (d := d) μ ell) =
      Matrix.trace A := by
  classical
  unfold selectedFinalLaw
  rw [integral_prod _ Integrable.of_finite]
  have hin : ∀ ω : Ω, (∫ g, selectedTraceEstimator A Q0 Qa ell C (ω, g)
      ∂finalProbeLaw d ell) = Matrix.trace A := by
    intro ω
    by_cases h : ω ∈ C
    · simpa [selectedTraceEstimator, h] using
        frozenTraceEstimator_mean A Qa hQa ell hell
    · simpa [selectedTraceEstimator, h] using
        frozenTraceEstimator_mean A Q0 hQ0 ell hell
  simp_rw [hin]
  simp

/-- Complete two-action paid-policy MSE, integrating actual squared error
over both the checking array and the independent fresh final array. -/
theorem selectedTraceEstimator_mse (μ : Measure Ω) [IsProbabilityMeasure μ]
    (A : Matrix d d ℝ) (Q0 : Matrix d r0 ℝ) (Qa : Matrix d ra ℝ)
    (hQ0 : Q0.transpose * Q0 = 1) (hQa : Qa.transpose * Qa = 1)
    (ell : ℕ) (hell : 0 < ell) (C : Set Ω) :
    (∫ z, (selectedTraceEstimator A Q0 Qa ell C z - Matrix.trace A) ^ 2
      ∂selectedFinalLaw (d := d) μ ell) =
      ((1 - μ.real C) *
          variance (quadraticForm ((1 - Q0 * Q0.transpose) * A *
            (1 - Q0 * Q0.transpose))) (cubeLaw d) +
        μ.real C *
          variance (quadraticForm ((1 - Qa * Qa.transpose) * A *
            (1 - Qa * Qa.transpose))) (cubeLaw d)) / (ell : ℝ) := by
  classical
  unfold selectedFinalLaw
  rw [integral_prod _ Integrable.of_finite]
  have hin : ∀ ω : Ω,
      (∫ g, (selectedTraceEstimator A Q0 Qa ell C (ω,g) - Matrix.trace A) ^ 2
        ∂finalProbeLaw d ell) =
      if ω ∈ C then
        variance (quadraticForm ((1 - Qa * Qa.transpose) * A *
          (1 - Qa * Qa.transpose))) (cubeLaw d) / (ell : ℝ)
      else variance (quadraticForm ((1 - Q0 * Q0.transpose) * A *
          (1 - Q0 * Q0.transpose))) (cubeLaw d) / (ell : ℝ) := by
    intro ω
    by_cases h : ω ∈ C
    · simpa [selectedTraceEstimator, h] using
        frozenTraceEstimator_mse A Qa hQa ell hell
    · simpa [selectedTraceEstimator, h] using
        frozenTraceEstimator_mse A Q0 hQ0 ell hell
  simp_rw [hin]
  rw [integral_choice]
  ring

end
end RandNLA.NegativeU
