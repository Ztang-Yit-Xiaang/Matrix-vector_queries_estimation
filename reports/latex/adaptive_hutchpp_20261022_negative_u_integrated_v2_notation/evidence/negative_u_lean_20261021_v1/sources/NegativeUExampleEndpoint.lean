import RandNLA.NegativeUExample
import RandNLA.NegativeUExampleStatistics
import RandNLA.NegativeUPolicy

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUExample
noncomputable section
open RademacherModel

abbrev Transcript := Fin 16 → SignCube (Fin 3)
def checkingLaw : Measure Transcript := sixteenLaw (cubeLaw (Fin 3))
instance : IsProbabilityMeasure checkingLaw := by unfold checkingLaw; infer_instance

def highPredicate (ω : Transcript) (i : Fin 16) : Prop := ω i 0 = ω i 1
instance (ω : Transcript) : DecidablePred (highPredicate ω) := fun i => inferInstanceAs (Decidable (ω i 0 = ω i 1))

def observationMean (ω : Transcript) : ℝ := (∑ i, quadraticForm H0 (ω i))/16

def baselineSampleVariance (ω : Transcript) : ℝ :=
  (∑ i, (quadraticForm H0 (ω i)-observationMean ω)^2)/15

/-- Specialized runtime endpoint. The candidate norm term is identically zero,
as derived from its actual residual matrix, not a supplied norm prior. -/
def endpoint (ω : Transcript) : ℝ := -baselineSampleVariance ω / (40*158)

theorem sample_variance_binary (ω : Transcript) :
    baselineSampleVariance ω = binarySampleVariance (highPredicate ω) := by
  simp [baselineSampleVariance,observationMean,binarySampleVariance,binaryMean,
    binaryObservation,highPredicate,baseline_quadratic]
  rfl

theorem sample_variance_count (ω : Transcript) :
    baselineSampleVariance ω =
      4*(highCount (highPredicate ω):ℝ)*(16-(highCount (highPredicate ω):ℝ))/(16*15) := by
  rw [sample_variance_binary,binary_sample_variance_formula]

theorem endpoint_negative_iff (ω : Transcript) :
    endpoint ω < 0 ↔ (∃ i, highPredicate ω i) ∧ (∃ j, ¬highPredicate ω j) := by
  rw [endpoint,sample_variance_binary]
  have h := binary_sample_variance_pos_iff (highPredicate ω)
  constructor
  · intro hn
    apply h.mp
    linarith
  · intro hp
    have := h.mpr hp
    linarith

/-- Coverage is exact on every checking transcript, separately from acceptance. -/
theorem every_transcript_covered (ω : Transcript) : -(1:ℝ)/158 ≤ endpoint ω := by
  have hb := binary_sample_variance_le (highPredicate ω)
  rw [←sample_variance_binary] at hb
  unfold endpoint
  linarith

theorem coverage_probability :
    checkingLaw.real {ω | -(1:ℝ)/158 ≤ endpoint ω} = 1 := by
  have hs : {ω : Transcript | -(1:ℝ)/158 ≤ endpoint ω} = Set.univ := by
    ext ω
    simp [every_transcript_covered]
  rw [hs,probReal_univ]

/-- Exact acceptance probability under sixteen actual independent 3D sign vectors. -/
theorem acceptance_probability :
    checkingLaw.real {ω | endpoint ω < 0} = 1-(1/2:ℝ)^15 := by
  have hs : {ω : Transcript | endpoint ω < 0} =
      {ω | (∃ i, highPredicate ω i) ∧ (∃ j, ¬highPredicate ω j)} := by
    ext ω
    exact endpoint_negative_iff ω
  rw [hs]
  exact fair_mixed_probability (cubeLaw (Fin 3)) (fun g => g 0 = g 1)
    baseline_high_probability

/-- Actual unchecked baseline MSE under a separate independent fresh batch. -/
theorem original_baseline_mse :
    (∫ g, (frozenTraceEstimator A Q0 158 g-Matrix.trace A)^2
      ∂finalProbeLaw (Fin 3) 158) = (1:ℝ)/158 := by
  rw [frozenTraceEstimator_mse A Q0 Q0_orthonormal 158 (by norm_num),
    ]
  have hv := congrArg (fun H : Matrix (Fin 3) (Fin 3) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 3))) baseline_residual
  have hv' : variance (quadraticForm ((1-Q0*Q0.transpose)*A*(1-Q0*Q0.transpose)))
      (cubeLaw (Fin 3)) = 1 := hv.trans baseline_variance
  simpa only [hv'] using (show (1:ℝ)/(158:ℕ) = 1/158 by norm_num)

/-- The selected estimator remains unbiased on the constructed joint law. -/
theorem complete_selected_policy_mean :
    (∫ z, NegativeU.selectedTraceEstimator A Q0 Qa 140 {ω | endpoint ω < 0} z
      ∂NegativeU.selectedFinalLaw (d:=Fin 3) checkingLaw 140) = Matrix.trace A := by
  exact NegativeU.selectedTraceEstimator_mean checkingLaw A Q0 Qa Q0_orthonormal
    Qa_orthonormal 140 (by norm_num) _

/-- Actual complete selected paid policy: accept candidate on strict endpoint
negativity, otherwise use Q0 with all checking costs still charged. -/
theorem complete_selected_policy_mse :
    (∫ z, (NegativeU.selectedTraceEstimator A Q0 Qa 140 {ω | endpoint ω < 0} z-
      Matrix.trace A)^2 ∂NegativeU.selectedFinalLaw (d:=Fin 3) checkingLaw 140) =
      (1:ℝ)/4587520 := by
  rw [NegativeU.selectedTraceEstimator_mse checkingLaw A Q0 Qa Q0_orthonormal
    Qa_orthonormal 140 (by norm_num)]
  have hv0 := congrArg (fun H : Matrix (Fin 3) (Fin 3) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 3))) baseline_residual
  have hva := congrArg (fun H : Matrix (Fin 3) (Fin 3) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 3))) candidate_residual
  have hv0' : variance (quadraticForm ((1-Q0*Q0.transpose)*A*(1-Q0*Q0.transpose)))
      (cubeLaw (Fin 3)) = 1 := hv0.trans baseline_variance
  have hva' : variance (quadraticForm ((1-Qa*Qa.transpose)*A*(1-Qa*Qa.transpose)))
      (cubeLaw (Fin 3)) = 0 := hva.trans candidate_variance
  simpa only [hv0',hva',acceptance_probability] using
    (show ((1-(1-(1/2:ℝ)^15))*1+(1-(1/2:ℝ)^15)*0)/(140:ℕ)=1/4587520 by norm_num)

theorem complete_selected_policy_mse_ratio :
    (∫ z, (NegativeU.selectedTraceEstimator A Q0 Qa 140 {ω | endpoint ω < 0} z-
      Matrix.trace A)^2 ∂NegativeU.selectedFinalLaw (d:=Fin 3) checkingLaw 140) /
    (∫ g, (frozenTraceEstimator A Q0 158 g-Matrix.trace A)^2
      ∂finalProbeLaw (Fin 3) 158) = (79:ℝ)/2293760 := by
  rw [complete_selected_policy_mse,original_baseline_mse]
  norm_num

end
end RandNLA.NegativeUExample
