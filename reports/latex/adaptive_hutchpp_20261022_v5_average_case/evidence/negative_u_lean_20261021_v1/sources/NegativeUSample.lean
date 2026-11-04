import RandNLA.PairStatistics
import RandNLA.RademacherModel

/-! Ordinary all-observation sample variance under an actual finite iid law.
The product law is constructed, and no sample-variance moment is assumed. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators

namespace RandNLA.NegativeU
noncomputable section

def sampleMean (s : ℕ) (x : Fin s → ℝ) : ℝ := (∑ i, x i) / (s : ℝ)

def sampleVariance (s : ℕ) (x : Fin s → ℝ) : ℝ :=
  (∑ i, (x i - sampleMean s x) ^ 2) / ((s : ℝ) - 1)

theorem sampleVariance_nonneg (s : ℕ) (hs : 2 ≤ s) (x : Fin s → ℝ) :
    0 ≤ sampleVariance s x := by
  unfold sampleVariance
  apply div_nonneg (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
  have h : (2 : ℝ) ≤ s := by exact_mod_cast hs
  linarith

theorem sampleVariance_sums (s : ℕ) (hs : 0 < s) (x : Fin s → ℝ) :
    sampleVariance s x =
      ((∑ i, x i ^ 2) - (s : ℝ) * sampleMean s x ^ 2) / ((s : ℝ) - 1) := by
  have hz : (s : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hs)
  have hsum : (∑ i, x i) = (s : ℝ) * sampleMean s x := by
    unfold sampleMean
    field_simp
  unfold sampleVariance
  congr 1
  simp_rw [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [← Finset.sum_mul]
  rw [← Finset.mul_sum, hsum]
  ring

variable {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω]
  [DiscreteMeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

def iidLaw (s : ℕ) : Measure (Fin s → Ω) := Measure.pi (fun _ : Fin s => μ)

instance (s : ℕ) : IsProbabilityMeasure (iidLaw μ s) := by
  unfold iidLaw
  infer_instance

theorem sampleVariance_mean (X : Ω → ℝ) (s : ℕ) (hs : 2 ≤ s) :
    (∫ w, sampleVariance s (fun i => X (w i)) ∂iidLaw μ s) = variance X μ := by
  have hsp : 0 < s := by omega
  have hsr : (s : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hsp)
  have hsm : (s : ℝ) - 1 ≠ 0 := by
    have h : (2 : ℝ) ≤ s := by exact_mod_cast hs
    linarith
  have hm : (fun w : Fin s → Ω => sampleMean s (fun i => X (w i))) =
      pairBatchMean X s := rfl
  have hv := pairBatchMean_variance μ X s hsp
  have hex := pairBatchMean_mean μ X s hsp
  have hsq : (∫ w, pairBatchMean X s w ^ 2 ∂iidLaw μ s) =
      variance X μ / (s : ℝ) + (∫ z, X z ∂μ) ^ 2 := by
    rw [variance_eq_sub (MemLp.of_discrete : MemLp (pairBatchMean X s) 2
      (Measure.pi (fun _ : Fin s => μ))), hex] at hv
    change (∫ w, pairBatchMean X s w ^ 2 ∂Measure.pi (fun _ : Fin s => μ)) -
      (∫ z, X z ∂μ)^2 = _ at hv
    dsimp [iidLaw]
    linarith
  simp_rw [sampleVariance_sums s hsp]
  rw [integral_div, integral_sub Integrable.of_finite Integrable.of_finite,
    integral_finsetSum _ (fun _ _ => Integrable.of_finite)]
  have hi (i : Fin s) : (∫ w : Fin s → Ω, X (w i) ^ 2 ∂iidLaw μ s) =
      ∫ z, X z ^ 2 ∂μ := by
    exact integral_comp_eval (μ := fun _ : Fin s => μ) (i := i)
      (show AEStronglyMeasurable (fun z => X z ^ 2) μ from .of_discrete)
  simp_rw [hi]
  rw [integral_const_mul]
  change ((∑ _ : Fin s, ∫ z, X z ^ 2 ∂μ) - (s : ℝ) *
    (∫ w, pairBatchMean X s w ^ 2 ∂iidLaw μ s)) / _ = _
  rw [hsq]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hsecond := variance_eq_sub (MemLp.of_discrete : MemLp X 2 μ)
  change variance X μ = (∫ z, X z ^ 2 ∂μ) - (∫ z, X z ∂μ) ^ 2 at hsecond
  rw [hsecond]
  field_simp
  ring

end
end RandNLA.NegativeU
