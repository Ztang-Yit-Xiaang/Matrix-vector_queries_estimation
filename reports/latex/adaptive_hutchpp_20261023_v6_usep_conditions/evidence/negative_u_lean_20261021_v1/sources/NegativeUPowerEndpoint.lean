import RandNLA.NegativeUPower
import RandNLA.NegativeUAlgebra
import RandNLA.NegativeUCoverage
import RandNLA.NegativeUExampleStatistics
import RandNLA.NegativeUPolicy

/-! Actual sixteen-check endpoint and fresh-final policy for the explicit
five-dimensional positive-residual class, separate from general coverage. -/
open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUPower
noncomputable section
open RademacherModel NegativeU NegativeUExample

abbrev Transcript := Fin 16 → SignCube (Fin 5)
def checkingLaw : Measure Transcript := batchLaw (Fin 5) 16
instance : IsProbabilityMeasure checkingLaw := by unfold checkingLaw; infer_instance

def bigPredicate (w : Transcript) (i : Fin 16) : Prop := w i 0 = w i 1
def smallPredicate (w : Transcript) (i : Fin 16) : Prop := w i 2 = w i 3
instance (w : Transcript) : DecidablePred (bigPredicate w) :=
  fun i => inferInstanceAs (Decidable (w i 0 = w i 1))
instance (w : Transcript) : DecidablePred (smallPredicate w) :=
  fun i => inferInstanceAs (Decidable (w i 2 = w i 3))

def endpoint (t : ℝ) (w : Transcript) : ℝ :=
  endpointSep (Ha t) (H0 t) 140 158 (1/5) (1/40) 16 w

theorem sampleVariance_binary (p : Fin 16 → Prop) [DecidablePred p] :
    sampleVariance 16 (binaryObservation p) = binarySampleVariance p := by
  norm_num [sampleVariance,sampleMean,binarySampleVariance,binaryMean]

theorem sampleVariance_affine (x : Fin 16 → ℝ) (a b : ℝ) :
    sampleVariance 16 (fun i => a+b*x i) = b^2*sampleVariance 16 x := by
  have hm : sampleMean 16 (fun i => a+b*x i) = a+b*sampleMean 16 x := by
    unfold sampleMean
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,
      Fintype.card_fin,nsmul_eq_mul,←Finset.mul_sum]
    norm_num
    ring
  unfold sampleVariance
  rw [hm]
  have hp (i : Fin 16) : (a+b*x i-(a+b*sampleMean 16 x))^2 =
      b^2*(x i-sampleMean 16 x)^2 := by ring
  simp_rw [hp,←Finset.mul_sum]
  ring

theorem binary_mixed_variance_lower (p : Fin 16 → Prop) [DecidablePred p]
    (hp : (∃ i,p i) ∧ (∃ j,¬p j)) : (1:ℝ)/4 ≤ binarySampleVariance p := by
  have hpos := (binary_sample_variance_pos_iff p).mpr hp
  have hkzero : highCount p ≠ 0 := by
    intro hz
    rw [binary_sample_variance_formula] at hpos
    norm_num [hz] at hpos
  have hkfull : highCount p ≠ 16 := by
    intro hz
    rw [binary_sample_variance_formula] at hpos
    norm_num [hz] at hpos
  have hklo : (1:ℝ) ≤ highCount p := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hkzero
  have hkhi : (highCount p:ℝ) ≤ 15 := by
    have : highCount p ≤ 15 := by have := highCount_le p; omega
    exact_mod_cast this
  rw [binary_sample_variance_formula]
  nlinarith [mul_nonneg (sub_nonneg.mpr hklo) (sub_nonneg.mpr hkhi)]

theorem perturbed_binary_pair_lower (p q : Fin 16 → Prop)
    [DecidablePred p] [DecidablePred q] (t : ℝ) (ht : 0≤t) (ht1 : t≤1)
    (i j : Fin 16) :
    (1-t)^2*(binaryObservation p i-binaryObservation p j)^2 ≤
      ((binaryObservation p i+t*binaryObservation q i)-
        (binaryObservation p j+t*binaryObservation q j))^2 := by
  have habs : |1-t| ≤ 1 := by
    rw [abs_of_nonneg (by linarith : 0≤1-t)]
    linarith
  by_cases pi : p i <;> by_cases pj : p j <;>
    by_cases qi : q i <;> by_cases qj : q j <;>
    norm_num [binaryObservation,pi,pj,qi,qj] <;>
    nlinarith [sq_nonneg t,mul_nonneg ht (sub_nonneg.mpr ht1)]

theorem perturbed_binary_variance_lower (p q : Fin 16 → Prop)
    [DecidablePred p] [DecidablePred q] (t : ℝ) (ht : 0≤t) (ht1 : t≤1) :
    (1-t)^2*binarySampleVariance p ≤
      sampleVariance 16 (fun i => binaryObservation p i+t*binaryObservation q i) := by
  have hsum := Finset.sum_le_sum (s:=Finset.univ) (fun i _ =>
    Finset.sum_le_sum (s:=Finset.univ) (fun j _ =>
      perturbed_binary_pair_lower p q t ht ht1 i j))
  simp_rw [←Finset.mul_sum] at hsum
  rw [←sampleVariance_binary,sampleVariance_ordered_pairs 16 (by norm_num),
    sampleVariance_ordered_pairs 16 (by norm_num)]
  norm_num
  nlinarith

theorem baseline_sample_variance_lower (t : ℝ) (ht : 0≤t) (ht1 : t≤1)
    (w : Transcript)
    (hmix : (∃ i,bigPredicate w i) ∧ (∃ j,¬bigPredicate w j)) :
    (1-t)^2/4 ≤ sampleVariance 16 (fun i => quadraticForm (H0 t) (w i)) := by
  have hcomp := perturbed_binary_variance_lower (bigPredicate w) (smallPredicate w) t ht ht1
  have hbin := binary_mixed_variance_lower (bigPredicate w) hmix
  have hmul := mul_le_mul_of_nonneg_left hbin (sq_nonneg (1-t))
  have hf : (fun i => quadraticForm (H0 t) (w i)) =
      fun i => binaryObservation (bigPredicate w) i+t*binaryObservation (smallPredicate w) i := by
    funext i
    simp [baseline_quadratic,binaryObservation,bigPredicate,smallPredicate]
  rw [hf]
  nlinarith

theorem norm_estimate_le (t : ℝ) (w : Transcript) :
    normEstimateSq (Ha t) 16 (1/5) w ≤ 10*t^2 := by
  have hf : Finset.univ.fold max 0 (fun i => candidateProductSq (Ha t) (w i)) ≤ 2*t^2 :=
    (Finset.fold_max_le (2*t^2)).mpr
      ⟨by nlinarith [sq_nonneg t],fun i _ => candidate_product_le t (w i)⟩
  unfold normEstimateSq
  nlinarith

/-- Genuine strict negativity from actual matrices and an observed mixed
large-block transcript, retaining a positive candidate variance when t>0. -/
theorem endpoint_negative_of_mixed (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100)
    (w : Transcript)
    (hmix : (∃ i,bigPredicate w i) ∧ (∃ j,¬bigPredicate w j)) : endpoint t w < 0 := by
  have hn := norm_estimate_le t w
  have hs := baseline_sample_variance_lower t ht (by linarith) w hmix
  have hm := small_residual_margin t ht ht1
  unfold endpoint endpointSep
  nlinarith

theorem big_predicate_fair : (cubeLaw (Fin 5)).real {g | g 0 = g 1} = (1:ℝ)/2 := by
  have hm := quadraticForm_mean (H0 0)
  have hf : quadraticForm (H0 0) =
      {g : SignCube (Fin 5) | g 0 = g 1}.indicator (fun _ => (2:ℝ)) := by
    funext g
    rw [baseline_quadratic]
    simp [Set.indicator_apply]
  rw [hf,integral_indicator_const 2 (Set.to_countable _ |>.measurableSet)] at hm
  norm_num [H0,Fin.sum_univ_succ,smul_eq_mul] at hm
  linarith

/-- Quantified useful power for the actual finite sign law, not a supplied
acceptance assumption. No positive norm prior is present in this endpoint. -/
theorem acceptance_probability_lower (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100) :
    1-(1/2:ℝ)^15 ≤ checkingLaw.real {w | endpoint t w < 0} := by
  have hm : checkingLaw.real {w | (∃ i,bigPredicate w i) ∧ (∃ j,¬bigPredicate w j)} =
      1-(1/2:ℝ)^15 := by
    exact fair_mixed_probability (cubeLaw (Fin 5)) (fun g => g 0 = g 1) big_predicate_fair
  rw [←hm]
  exact measureReal_mono (fun w hw => endpoint_negative_of_mixed t ht ht1 w hw)

theorem original_baseline_mse (t : ℝ) :
    (∫ g, (frozenTraceEstimator (A t) Q0 158 g-Matrix.trace (A t))^2
      ∂finalProbeLaw (Fin 5) 158) = (1+t^2)/158 := by
  rw [frozenTraceEstimator_mse (A t) Q0 Q0_orthonormal 158 (by norm_num),
    ]
  have hv := congrArg (fun H : Matrix (Fin 5) (Fin 5) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 5))) (baseline_residual t)
  have hv' : variance (quadraticForm ((1-Q0*Q0.transpose)*(A t)*(1-Q0*Q0.transpose)))
      (cubeLaw (Fin 5)) = 1+t^2 := hv.trans (baseline_variance t)
  simpa only [hv'] using (show (1+t^2)/(158:ℕ) = (1+t^2)/158 by norm_num)

theorem complete_selected_policy_mean (t : ℝ) :
    (∫ z, selectedTraceEstimator (A t) Q0 Qa 140 {w | endpoint t w < 0} z
      ∂selectedFinalLaw (d:=Fin 5) checkingLaw 140) = Matrix.trace (A t) := by
  exact selectedTraceEstimator_mean checkingLaw (A t) Q0 Qa Q0_orthonormal
    Qa_orthonormal 140 (by norm_num) _

/-- Complete selected policy averaged over checking and an independent fresh
final batch. On rejection the original basis has only 140 final probes. -/
theorem complete_selected_policy_mse_le (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100) :
    (∫ z, (selectedTraceEstimator (A t) Q0 Qa 140 {w | endpoint t w < 0} z-
      Matrix.trace (A t))^2 ∂selectedFinalLaw (d:=Fin 5) checkingLaw 140) ≤
      (t^2+(1/2:ℝ)^15)/140 := by
  rw [selectedTraceEstimator_mse checkingLaw (A t) Q0 Qa Q0_orthonormal
    Qa_orthonormal 140 (by norm_num)]
  have hv0 := congrArg (fun H : Matrix (Fin 5) (Fin 5) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 5))) (baseline_residual t)
  have hva := congrArg (fun H : Matrix (Fin 5) (Fin 5) ℝ =>
    variance (quadraticForm H) (cubeLaw (Fin 5))) (candidate_residual t)
  have hv0' : variance (quadraticForm ((1-Q0*Q0.transpose)*(A t)*(1-Q0*Q0.transpose)))
      (cubeLaw (Fin 5)) = 1+t^2 := hv0.trans (baseline_variance t)
  have hva' : variance (quadraticForm ((1-Qa*Qa.transpose)*(A t)*(1-Qa*Qa.transpose)))
      (cubeLaw (Fin 5)) = t^2 := hva.trans (candidate_variance t)
  have hp := acceptance_probability_lower t ht ht1
  simpa only [hv0',hva'] using
    (show ((1-checkingLaw.real {w | endpoint t w < 0})*(1+t^2)+
      checkingLaw.real {w | endpoint t w < 0}*t^2)/(140:ℕ) ≤ (t^2+(1/2:ℝ)^15)/140 by
        norm_num
        nlinarith)

/-- A useful nonzero-residual, fully paid-policy conclusion. This theorem is
about the actual fresh-final estimator and sign laws, not scalar risk symbols. -/
theorem complete_selected_policy_mse_ratio_le (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100) :
    (∫ z, (selectedTraceEstimator (A t) Q0 Qa 140 {w | endpoint t w < 0} z-
      Matrix.trace (A t))^2 ∂selectedFinalLaw (d:=Fin 5) checkingLaw 140) /
    (∫ g, (frozenTraceEstimator (A t) Q0 158 g-Matrix.trace (A t))^2
      ∂finalProbeLaw (Fin 5) 158) ≤ (211167:ℝ)/1433743360 := by
  rw [original_baseline_mse]
  have hden : (0:ℝ)<(1+t^2)/158 := by positivity
  rw [div_le_iff₀ hden]
  have hp := complete_selected_policy_mse_le t ht ht1
  have hs : t^2≤1/10000 := by nlinarith
  norm_num at hp ⊢
  nlinarith

theorem useful_positive_residual_class (t : ℝ) (ht : 0<t) (ht1 : t≤1/100) :
    0 < variance (quadraticForm (Ha t)) (cubeLaw (Fin 5)) ∧
    mseDifference (Ha t) (H0 t) 140 158 < 0 ∧
    1-(1/2:ℝ)^15 ≤ checkingLaw.real {w | endpoint t w < 0} ∧
    (∫ z, (selectedTraceEstimator (A t) Q0 Qa 140 {w | endpoint t w < 0} z-
      Matrix.trace (A t))^2 ∂selectedFinalLaw (d:=Fin 5) checkingLaw 140) /
    (∫ g, (frozenTraceEstimator (A t) Q0 158 g-Matrix.trace (A t))^2
      ∂finalProbeLaw (Fin 5) 158) ≤ (211167:ℝ)/1433743360 := by
  refine ⟨nonzero_candidate_variance t ht,beneficial_delta t ht.le ht1,
    acceptance_probability_lower t ht.le ht1,complete_selected_policy_mse_ratio_le t ht.le ht1⟩

end
end RandNLA.NegativeUPower
