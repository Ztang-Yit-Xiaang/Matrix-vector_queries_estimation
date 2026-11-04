import RandNLA.NegativeUSample

/-! Exact arithmetic and all-pairs algebra for the new endpoint.
These lemmas alone do not establish matrix moments or confidence coverage. -/

open scoped BigOperators
open MeasureTheory ProbabilityTheory

namespace RandNLA.NegativeU
noncomputable section

theorem calibration_failure_lt_five_percent :
    (1 / 40 : ℝ) + (59 / 75 : ℝ) ^ 16 < 1 / 20 := by norm_num

theorem calibration_coverage_interval :
    (95348 / 100000 : ℝ) < 1 - 1 / 40 - (59 / 75 : ℝ) ^ 16 ∧
      1 - 1 / 40 - (59 / 75 : ℝ) ^ 16 < (9535 / 10000 : ℝ) := by norm_num

/-- Strict negativity is an observed statistic ratio, not a population power
theorem. Both final counts and the observed baseline variance are positive. -/
theorem endpoint_negative_iff (M S δ La L0 : ℝ)
    (hS : 0 < S) (hLa : 0 < La) (hL0 : 0 < L0) :
    2 * M / La - δ * S / L0 < 0 ↔ M / S < δ * La / (2 * L0) := by
  have h2 : 0 < 2 * L0 := by positivity
  rw [div_lt_div_iff₀ hS h2]
  constructor
  · intro h
    have hh : 2 * M / La < δ * S / L0 := by linarith
    rw [div_lt_div_iff₀ hLa hL0] at hh
    nlinarith
  · intro h
    have hh : 2 * M / La < δ * S / L0 := by
      rw [div_lt_div_iff₀ hLa hL0]
      nlinarith
    linarith

theorem example_observed_ratio_threshold :
    ((1 / 40 : ℝ) * 140 / (2 * 158)) = (7 / 632 : ℝ) := by norm_num

theorem seven_check_norm_allowance_obstruction :
    (1 / 20 : ℝ) < (2 / 3 : ℝ) ^ 7 := by norm_num

theorem sixteen_pair_count : Nat.choose 16 2 = 120 := by decide

/-- Expansion over ordered pairs. The diagonal contributes zero. -/
theorem ordered_pair_square_sum (s : ℕ) (x : Fin s → ℝ) :
    (∑ i, ∑ j, (x i - x j) ^ 2) =
      2 * (s : ℝ) * (∑ i, x i ^ 2) - 2 * (∑ i, x i) ^ 2 := by
  simp_rw [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
  ring_nf
  all_goals simp only [← Finset.mul_sum, ← Finset.sum_mul]
  all_goals ring

section Expectations

variable {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω]
  [DiscreteMeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

/-- Shared observations may be arbitrarily dependent between the actions;
only the two whole paired vectors are independent in this expectation. -/
def pairedKernel (Xa X0 : Ω → ℝ) (La L0 : ℝ) (p : Ω × Ω) : ℝ :=
  (Xa p.1 - Xa p.2) ^ 2 / (2 * La) -
    (X0 p.1 - X0 p.2) ^ 2 / (2 * L0)

theorem pairedKernel_mean (Xa X0 : Ω → ℝ) (La L0 : ℝ) :
    (∫ p, pairedKernel Xa X0 La L0 p ∂μ.prod μ) =
      variance Xa μ / La - variance X0 μ / L0 := by
  have heq : pairedKernel Xa X0 La L0 =
      fun p => pairStatistic Xa p / La - pairStatistic X0 p / L0 := by
    funext p
    unfold pairedKernel pairStatistic
    ring
  rw [heq, integral_sub Integrable.of_finite Integrable.of_finite,
    integral_div, integral_div, pairStatistic_mean, pairStatistic_mean]

theorem sampleVariance_contrast_mean (Xa X0 : Ω → ℝ)
    (s : ℕ) (hs : 2 ≤ s) (La L0 : ℝ) :
    (∫ w, (sampleVariance s (fun i => Xa (w i)) / La -
      sampleVariance s (fun i => X0 (w i)) / L0) ∂iidLaw μ s) =
      variance Xa μ / La - variance X0 μ / L0 := by
  rw [integral_sub Integrable.of_finite Integrable.of_finite,
    integral_div, integral_div, sampleVariance_mean μ Xa s hs,
    sampleVariance_mean μ X0 s hs]

end Expectations

/-- The ordinary sample variance is an all-pairs U-statistic. This is an
algebraic identity, not an assertion that the pair terms are independent. -/
theorem sampleVariance_ordered_pairs (s : ℕ) (hs : 2 ≤ s) (x : Fin s → ℝ) :
    sampleVariance s x =
      (∑ i, ∑ j, (x i - x j) ^ 2) / (2 * (s : ℝ) * ((s : ℝ) - 1)) := by
  have hsp : 0 < s := by omega
  have hsr : (s : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hsp)
  have hsm : (s : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ s := by exact_mod_cast hs
    linarith
  rw [sampleVariance_sums s hsp, ordered_pair_square_sum]
  unfold sampleMean
  field_simp

/-- The paired all-observation contrast preserves both actions' shared
checking transcript. Sixteen observations yield 120 dependent unordered pairs. -/
theorem paired_contrast_identity (s : ℕ) (hs : 2 ≤ s)
    (xa x0 : Fin s → ℝ) (La L0 : ℝ) :
    ((∑ i, ∑ j,
        ((xa i - xa j) ^ 2 / (2 * La) - (x0 i - x0 j) ^ 2 / (2 * L0))) /
      ((s : ℝ) * ((s : ℝ) - 1))) =
      sampleVariance s xa / La - sampleVariance s x0 / L0 := by
  simp_rw [Finset.sum_sub_distrib, ← Finset.sum_div]
  rw [sampleVariance_ordered_pairs s hs xa, sampleVariance_ordered_pairs s hs x0]
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

end
end RandNLA.NegativeU
