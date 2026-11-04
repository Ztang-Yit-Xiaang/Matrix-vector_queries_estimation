import RandNLA.FrozenEstimator
import RandNLA.ResidualGeometry
import RandNLA.NegativeUCoverage
import RandNLA.NegativeUPolicy

/- Exact source copy for skill audit: NegativeUExampleLaw.lean -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUExample
noncomputable section

variable {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω] [MeasurableSingletonClass Ω]
  (μ : Measure Ω) [IsProbabilityMeasure μ] (p : Ω → Prop) [DecidablePred p]

/-- Actual sixteen independent repetitions of an arbitrary finite base law. -/
def sixteenLaw : Measure (Fin 16 → Ω) := Measure.pi (fun _ : Fin 16 => μ)
instance : IsProbabilityMeasure (sixteenLaw μ) := by unfold sixteenLaw; infer_instance

theorem all_probability (hfair : μ.real {x | p x} = 1/2) :
    (sixteenLaw μ).real {ω | ∀ i, p (ω i)} = (1/2:ℝ)^16 := by
  have hset : {ω : Fin 16 → Ω | ∀ i, p (ω i)} =
      Set.pi Set.univ (fun _ : Fin 16 => {x | p x}) := by ext ω; simp
  rw [hset,Measure.real,sixteenLaw,Measure.pi_pi,ENNReal.toReal_prod]
  simp only [← Measure.real_def,hfair,Finset.prod_const,Finset.card_univ,Fintype.card_fin]

theorem none_probability (hfair : μ.real {x | p x} = 1/2) :
    (sixteenLaw μ).real {ω | ∀ i, ¬p (ω i)} = (1/2:ℝ)^16 := by
  apply all_probability μ (fun x => ¬ p x)
  have hc := measureReal_compl (μ:=μ) (show MeasurableSet {x | p x} from Set.to_countable _ |>.measurableSet)
  change μ.real ({x | p x}ᶜ) = 1/2
  rw [hc,probReal_univ,hfair]
  norm_num

/-- Sixteen draws mix both values of a fair finite predicate with exact probability. -/
theorem fair_mixed_probability (hfair : μ.real {x | p x} = 1/2) :
    (sixteenLaw μ).real {ω | (∃ i, p (ω i)) ∧ (∃ j, ¬p (ω j))} =
      1 - (1/2:ℝ)^15 := by
  let E : Set (Fin 16 → Ω) := {ω | ∀ i, p (ω i)}
  let N : Set (Fin 16 → Ω) := {ω | ∀ i, ¬p (ω i)}
  have he : (sixteenLaw μ).real E = (1/2:ℝ)^16 := all_probability μ p hfair
  have hn : (sixteenLaw μ).real N = (1/2:ℝ)^16 := none_probability μ p hfair
  have hd : Disjoint E N := by
    rw [Set.disjoint_left]
    intro ω hE hN
    exact hN 0 (hE 0)
  have hu : (sixteenLaw μ).real (E ∪ N) = (1/2:ℝ)^16+(1/2:ℝ)^16 := by
    rw [measureReal_union hd (Set.to_countable _ |>.measurableSet),he,hn]
  have hm : {ω : Fin 16 → Ω | (∃ i, p (ω i)) ∧ (∃ j, ¬p (ω j))} = (E ∪ N)ᶜ := by
    ext ω
    simp [E,N,not_and_or,not_forall]
    tauto
  rw [hm,measureReal_compl (Set.to_countable _ |>.measurableSet),probReal_univ,hu]
  norm_num

end
end RandNLA.NegativeUExample

/- Exact source copy for skill audit: NegativeUExampleStatistics.lean -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUExample
noncomputable section

/-- Count of high values; used only in proofs, not as a hidden population input. -/
def highCount (p : Fin 16 → Prop) [DecidablePred p] : ℕ :=
  (Finset.univ.filter p).card

def binaryObservation (p : Fin 16 → Prop) [DecidablePred p] (i : Fin 16) : ℝ :=
  if p i then 2 else 0

def binaryMean (p : Fin 16 → Prop) [DecidablePred p] : ℝ :=
  (∑ i, binaryObservation p i) / 16

/-- Ordinary all-observation sample variance, with denominator s-1=15. -/
def binarySampleVariance (p : Fin 16 → Prop) [DecidablePred p] : ℝ :=
  (∑ i, (binaryObservation p i - binaryMean p)^2) / 15

theorem binary_sum (p : Fin 16 → Prop) [DecidablePred p] :
    ∑ i, binaryObservation p i = 2 * (highCount p : ℝ) := by
  simp [binaryObservation,highCount,Finset.sum_ite]
  ring

theorem binary_sq_sum (p : Fin 16 → Prop) [DecidablePred p] :
    ∑ i, binaryObservation p i ^ 2 = 4 * (highCount p : ℝ) := by
  have h (i : Fin 16) : binaryObservation p i ^ 2 = 2 * binaryObservation p i := by
    by_cases hi : p i <;> norm_num [binaryObservation,hi]
  simp_rw [h,←Finset.mul_sum,binary_sum]
  ring

theorem binary_sample_variance_formula (p : Fin 16 → Prop) [DecidablePred p] :
    binarySampleVariance p =
      4 * (highCount p : ℝ) * (16 - (highCount p : ℝ)) / (16*15) := by
  have h (i : Fin 16) :
      (binaryObservation p i - binaryMean p)^2 =
        binaryObservation p i^2 - 2 * binaryMean p * binaryObservation p i + binaryMean p^2 := by ring
  unfold binarySampleVariance
  simp_rw [h,Finset.sum_add_distrib,Finset.sum_sub_distrib,←Finset.mul_sum]
  rw [binary_sq_sum,binary_sum]
  simp [binaryMean,binary_sum]
  ring

theorem highCount_le (p : Fin 16 → Prop) [DecidablePred p] : highCount p ≤ 16 := by
  exact (Finset.card_filter_le _ _).trans (by simp)

theorem binary_sample_variance_nonnegative (p : Fin 16 → Prop) [DecidablePred p] :
    0 ≤ binarySampleVariance p := by
  unfold binarySampleVariance
  positivity

theorem binary_sample_variance_le (p : Fin 16 → Prop) [DecidablePred p] :
    binarySampleVariance p ≤ 16/15 := by
  rw [binary_sample_variance_formula]
  nlinarith [sq_nonneg ((highCount p:ℝ)-8)]

theorem binary_sample_variance_pos_iff (p : Fin 16 → Prop) [DecidablePred p] :
    0 < binarySampleVariance p ↔ (∃ i, p i) ∧ (∃ j, ¬p j) := by
  have hk : (highCount p : ℝ) ≤ 16 := by exact_mod_cast highCount_le p
  have hk0 : (0:ℝ) ≤ highCount p := Nat.cast_nonneg _
  have hzero : highCount p = 0 ↔ ∀ i, ¬p i := by
    simp [highCount,Finset.card_filter_eq_zero_iff]
  have hfull : highCount p = 16 ↔ ∀ i, p i := by
    simpa [highCount] using (Finset.card_filter_eq_iff (s:=Finset.univ) (p:=p))
  rw [binary_sample_variance_formula]
  constructor
  · intro h
    constructor
    · by_contra hnone
      have he : highCount p = 0 := hzero.mpr (by simpa using hnone)
      simp [he] at h
    · by_contra hnone
      have he : highCount p = 16 := hfull.mpr (by simpa using hnone)
      norm_num [he] at h
  · rintro ⟨hex,hnot⟩
    have hkn : highCount p ≠ 0 := by intro h; obtain ⟨i,hi⟩:=hex; exact hzero.mp h i hi
    have hkf : highCount p ≠ 16 := by intro h; obtain ⟨i,hi⟩:=hnot; exact hi (hfull.mp h i)
    have hkpos : (0:ℝ) < highCount p := by exact_mod_cast Nat.pos_of_ne_zero hkn
    have hklt : (highCount p:ℝ) < 16 := by exact_mod_cast Nat.lt_of_le_of_ne (highCount_le p) hkf
    positivity

end
end RandNLA.NegativeUExample

/- Exact source copy for skill audit: NegativeUExample.lean -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUExample
noncomputable section
open RademacherModel

/-- Coordinate labels 0,1,2 correspond to the prompt's e1,e2,e3. -/
def u (i : Fin 3) : ℝ := if i.val = 2 then 0 else (Real.sqrt 2)⁻¹
def A : Matrix (Fin 3) (Fin 3) ℝ := fun i j => if i.val < 2 ∧ j.val < 2 then 1/2 else if i.val=2 ∧ j.val=2 then 1 else 0
def Q0 : Matrix (Fin 3) (Fin 1) ℝ := fun i _j => if i.val=2 then 1 else 0
def Qa : Matrix (Fin 3) (Fin 2) ℝ :=
  fun i j => if j.val=0 then Q0 i 0 else u i
def H0 : Matrix (Fin 3) (Fin 3) ℝ := fun i j => if i.val < 2 ∧ j.val < 2 then 1/2 else 0
def Ha : Matrix (Fin 3) (Fin 3) ℝ := 0

private theorem sqrt_two_sq : Real.sqrt 2 * Real.sqrt 2 = 2 := by
  nlinarith [Real.sq_sqrt (show (0:ℝ) ≤ 2 by norm_num)]
private theorem inv_sqrt_two_sq : (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = (1:ℝ)/2 := by
  rw [← mul_inv_rev,sqrt_two_sq]
  norm_num

theorem A_symmetric : A.transpose = A := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [A]

theorem u_outer : (fun i j => u i * u j) = H0 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [u,H0,inv_sqrt_two_sq]

theorem A_decomposition : A = H0 + Q0 * Q0.transpose := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [A,H0,Q0,Matrix.transpose_apply,Matrix.mul_apply,Fin.sum_univ_succ]

theorem Q0_orthonormal : Q0.transpose * Q0 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [Q0,Matrix.mul_apply,Fin.sum_univ_succ]

theorem Qa_orthonormal : Qa.transpose * Qa = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [Qa,u,Q0,Matrix.transpose_apply,Matrix.mul_apply,Fin.sum_univ_succ,inv_sqrt_two_sq]

/-- The actual candidate residual is nested in the baseline residual.
This is proved from the displayed matrices, rather than supplied as an input. -/
theorem residual_projectors_nested :
    residualProjector Qa * residualProjector Q0 = residualProjector Qa := by
  unfold residualProjector
  ext i j
  simp only [Matrix.mul_apply,Matrix.sub_apply,Matrix.one_apply,Matrix.transpose_apply]
  simp only [Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;>
    norm_num [Qa,Q0,u,Fin.ext_iff,inv_sqrt_two_sq]

theorem baseline_residual : (1-Q0*Q0.transpose)*A*(1-Q0*Q0.transpose) = H0 := by
  ext i j
  simp only [Matrix.mul_apply,Matrix.sub_apply,Matrix.one_apply,Matrix.transpose_apply]
  simp only [Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;> norm_num [A,H0,Q0,Fin.ext_iff]

theorem candidate_residual : (1-Qa*Qa.transpose)*A*(1-Qa*Qa.transpose) = Ha := by
  ext i j
  simp only [Matrix.mul_apply,Matrix.sub_apply,Matrix.one_apply,Matrix.transpose_apply]
  simp only [Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;>
    norm_num [A,Ha,Qa,u,Q0,Fin.ext_iff,inv_sqrt_two_sq]

theorem baseline_variance : variance (quadraticForm H0) (cubeLaw (Fin 3)) = 1 := by
  rw [quadraticForm_variance]
  · norm_num [H0,Fin.sum_univ_succ]
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [H0]

theorem candidate_quadratic (g : SignCube (Fin 3)) : quadraticForm Ha g = 0 := by
  simp [quadraticForm,Ha]

theorem candidate_variance : variance (quadraticForm Ha) (cubeLaw (Fin 3)) = 0 := by
  have h : quadraticForm Ha = (fun _ => 0) := by funext g; exact candidate_quadratic g
  rw [h]
  rw [variance_eq_integral (measurable_const.aemeasurable)]
  simp

theorem baseline_quadratic (g : SignCube (Fin 3)) :
    quadraticForm H0 g = if g 0 = g 1 then 2 else 0 := by
  cases h0 : g 0 <;> cases h1 : g 1 <;>
    norm_num [quadraticForm,H0,Fin.sum_univ_succ,h0,h1,sign]

/-- The equality of the first two independent coordinate signs is a fair event. -/
theorem baseline_high_probability :
    (cubeLaw (Fin 3)).real {g | g 0 = g 1} = (1:ℝ)/2 := by
  have hm := quadraticForm_mean H0
  have hf : quadraticForm H0 =
      {g : SignCube (Fin 3) | g 0 = g 1}.indicator (fun _ => (2:ℝ)) := by
    funext g
    rw [baseline_quadratic]
    simp [Set.indicator_apply]
  rw [hf,integral_indicator_const 2 (Set.to_countable _ |>.measurableSet)] at hm
  norm_num [H0,Fin.sum_univ_succ,smul_eq_mul] at hm
  linarith

/-- The reference risk and candidate comparison use counts after every paid call. -/
theorem exact_delta :
    variance (quadraticForm Ha) (cubeLaw (Fin 3)) / 140 -
      variance (quadraticForm H0) (cubeLaw (Fin 3)) / 158 = -(1:ℝ)/158 := by
  rw [baseline_variance,candidate_variance]
  norm_num

end
end RandNLA.NegativeUExample

/- Exact source copy for skill audit: NegativeUExampleEndpoint.lean -/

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

/- Exact source copy for skill audit: NegativeUExampleBridge.lean -/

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

