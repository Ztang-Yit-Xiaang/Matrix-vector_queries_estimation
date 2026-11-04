import RandNLA.NegativeUExampleEndpoint
import RandNLA.NegativeUCoverage

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUExample
noncomputable section
open RademacherModel

/-- Candidate products are actually zero for every sign vector. -/
theorem candidate_product_zero (g : SignCube (Fin 3)) :
    NegativeU.candidateProductSq Ha g = 0 := by
  simp [NegativeU.candidateProductSq,Ha]

theorem candidate_norm_estimate_zero (ω : Transcript) :
    NegativeU.normEstimateSq Ha 16 (1/5) ω = 0 := by
  unfold NegativeU.normEstimateSq
  have hf : (fun i : Fin 16 => NegativeU.candidateProductSq Ha (ω i)) = fun _ => 0 := by
    funext i
    exact candidate_product_zero (ω i)
  rw [hf,Finset.fold_const 0 (by simp)]
  split_ifs <;> simp

/-- The hand-readable endpoint is exactly the general observable U_sep,
including its same-batch candidate maximum and all-pairs sample variance. -/
theorem endpoint_is_U_sep (ω : Transcript) :
    NegativeU.endpointSep Ha H0 140 158 (1/5) (1/40) 16 ω = endpoint ω := by
  unfold NegativeU.endpointSep
  rw [candidate_norm_estimate_zero]
  simp [NegativeU.sampleVariance,NegativeU.sampleMean,endpoint,
    baselineSampleVariance,observationMean]
  ring

theorem U_sep_covered_everywhere (ω : Transcript) :
    NegativeU.mseDifference Ha H0 140 158 ≤
      NegativeU.endpointSep Ha H0 140 158 (1/5) (1/40) 16 ω := by
  rw [NegativeU.mseDifference,exact_delta,endpoint_is_U_sep]
  exact every_transcript_covered ω

theorem U_sep_coverage_probability :
    (NegativeU.batchLaw (Fin 3) 16).real
      {ω | NegativeU.mseDifference Ha H0 140 158 ≤
        NegativeU.endpointSep Ha H0 140 158 (1/5) (1/40) 16 ω} = 1 := by
  simpa only [NegativeU.mseDifference,exact_delta,endpoint_is_U_sep,
    checkingLaw,sixteenLaw,NegativeU.batchLaw,NegativeU.iidLaw] using coverage_probability

theorem U_sep_acceptance_probability :
    (NegativeU.batchLaw (Fin 3) 16).real
      {ω | NegativeU.endpointSep Ha H0 140 158 (1/5) (1/40) 16 ω < 0} =
      1-(1/2:ℝ)^15 := by
  simpa only [endpoint_is_U_sep,checkingLaw,sixteenLaw,NegativeU.batchLaw,
    NegativeU.iidLaw] using acceptance_probability

/-- Complete selected-final policy for precisely the general U_sep acceptance
rule, integrated over actual independent checking and final coordinate signs. -/
theorem U_sep_complete_policy_mse_ratio :
    (∫ z, (NegativeU.selectedTraceEstimator A Q0 Qa 140
      {ω | NegativeU.endpointSep Ha H0 140 158 (1/5) (1/40) 16 ω < 0} z-
      Matrix.trace A)^2 ∂NegativeU.selectedFinalLaw (d:=Fin 3) checkingLaw 140) /
    (∫ g, (frozenTraceEstimator A Q0 158 g-Matrix.trace A)^2
      ∂finalProbeLaw (Fin 3) 158) = (79:ℝ)/2293760 := by
  simpa only [endpoint_is_U_sep] using complete_selected_policy_mse_ratio

end
end RandNLA.NegativeUExample
