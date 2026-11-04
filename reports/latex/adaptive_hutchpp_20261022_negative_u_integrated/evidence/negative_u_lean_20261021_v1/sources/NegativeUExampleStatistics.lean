import RandNLA.NegativeUExampleLaw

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
