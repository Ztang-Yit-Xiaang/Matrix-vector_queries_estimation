import RandNLA.NegativeUSample
import RandNLA.NegativeUNorm

/-! Nonnegative Markov lower confidence bound and a finite-space
Paley–Zygmund argument, including their zero-mean boundaries. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators

namespace RandNLA.NegativeU
noncomputable section
set_option maxHeartbeats 50000

variable {Ω : Type*} [Fintype Ω] [MeasurableSpace Ω]
  [DiscreteMeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]

theorem nonnegative_markov_lower (Y : Ω → ℝ) (hY : ∀ w, 0 ≤ Y w)
    (v δ : ℝ) (hv : (∫ w, Y w ∂μ) = v) (hδ : 0 < δ) :
    μ.real {w | v < δ * Y w} ≤ δ := by
  have hv0 : 0 ≤ v := by rw [← hv]; exact integral_nonneg hY
  by_cases hz : v = 0
  · have hyzero : Y =ᵐ[μ] 0 :=
      (integral_eq_zero_iff_of_nonneg hY Integrable.of_finite).mp (hv.trans hz)
    have hnull : μ {w | v < δ * Y w} = 0 := by
      apply measure_mono_null (t := {w | Y w ≠ 0})
      · intro w hw
        by_contra he
        simp only [Set.mem_setOf_eq, not_not] at he
        simp [hz, he] at hw
      · exact ae_iff.mp hyzero
    rw [Measure.real, hnull, ENNReal.toReal_zero]
    exact hδ.le
  · have hvpos : 0 < v := lt_of_le_of_ne hv0 (Ne.symm hz)
    have hm := mul_meas_ge_le_integral_of_nonneg
      (ae_of_all μ (fun w => mul_nonneg hδ.le (hY w)))
      (Integrable.of_finite : Integrable (fun w => δ * Y w) μ) v
    rw [integral_const_mul, hv] at hm
    have hp : v * μ.real {w | v < δ * Y w} ≤ δ * v := by
      calc
        _ ≤ v * μ.real {w | v ≤ δ * Y w} :=
          mul_le_mul_of_nonneg_left (measureReal_mono (show
            {w : Ω | v < δ*Y w} ⊆ {w : Ω | v ≤ δ*Y w} from by
              intro w hw
              change v ≤ δ * Y w
              exact le_of_lt (show v < δ * Y w from hw))) hv0
        _ ≤ _ := hm
    nlinarith

theorem sampleVariance_markov_lower (X : Ω → ℝ) (s : ℕ) (hs : 2 ≤ s)
    (δ : ℝ) (hδ : 0 < δ) :
    (iidLaw μ s).real {w | variance X μ <
      δ * sampleVariance s (fun i => X (w i))} ≤ δ := by
  exact nonnegative_markov_lower (iidLaw μ s)
    (fun w => sampleVariance s (fun i => X (w i)))
    (fun _ => sampleVariance_nonneg s hs _) (variance X μ) δ
    (sampleVariance_mean μ X s hs) hδ

theorem paley_zygmund_three (Y : Ω → ℝ) (m θ : ℝ)
    (_hY : ∀ w, 0 ≤ Y w) (hm : 0 < m) (hθ : 0 < θ) (hθ1 : θ < 1)
    (hmean : (∫ w, Y w ∂μ) = m)
    (hsecond : (∫ w, Y w ^ 2 ∂μ) ≤ 3 * m ^ 2) :
    (1 - θ)^2 / 3 ≤ μ.real {w | θ * m ≤ Y w} := by
  let G : Set Ω := {w | θ * m ≤ Y w}
  let Z : Ω → ℝ := G.indicator Y
  let I : Ω → ℝ := G.indicator (fun _ => 1)
  have hG : MeasurableSet G := MeasurableSet.of_discrete
  have hZ : (1 - θ) * m ≤ ∫ w, Z w ∂μ := by
    have hp : ∀ w, Y w ≤ θ * m + Z w := by
      intro w
      by_cases hw : w ∈ G
      · simp [Z, Set.indicator_of_mem hw]
        positivity
      · have hlt : Y w < θ * m := lt_of_not_ge hw
        simpa [Z, Set.indicator_of_notMem hw] using hlt.le
    have hi := integral_mono (Integrable.of_finite : Integrable Y μ)
      (Integrable.of_finite : Integrable (fun w => θ*m+Z w) μ) hp
    rw [integral_add (integrable_const _) Integrable.of_finite, hmean] at hi
    simp only [integral_const, probReal_univ, smul_eq_mul, one_mul] at hi
    linarith
  let c := 3 * m / (1 - θ)
  have hc : 0 < c := by dsimp [c]; positivity
  have hcg : c * (1 - θ) = 3 * m := by
    dsimp [c]
    field_simp [ne_of_gt (sub_pos.mpr hθ1)]
  have hsquare : 0 ≤ ∫ w, (Y w-c*I w)^2 ∂μ := integral_nonneg (fun w => sq_nonneg _)
  have hexp : (fun w => (Y w - c * I w)^2) =
      (fun w => Y w ^ 2 - 2*c*Z w + c^2*I w) := by
    funext w
    by_cases hw : w ∈ G
    · simp [I, Z, Set.indicator_of_mem hw]
      ring
    · simp [I, Z, Set.indicator_of_notMem hw]
  rw [hexp, integral_add Integrable.of_finite Integrable.of_finite,
    integral_sub Integrable.of_finite Integrable.of_finite,
    integral_const_mul, integral_const_mul] at hsquare
  have hi : (∫ w, I w ∂μ) = μ.real G := by
    exact integral_indicator_one hG
  rw [hi] at hsquare
  have hzscaled : 2*c*((1-θ)*m) ≤ 2*c*(∫ w, Z w ∂μ) :=
    mul_le_mul_of_nonneg_left hZ (by positivity)
  have hcsq : 3 * m^2 ≤ c^2 * μ.real G := by
    have heq : 2*c*((1-θ)*m) = 6*m^2 := by calc
      _ = 2*(c*(1-θ))*m := by ring
      _ = _ := by rw [hcg]; ring
    rw [heq] at hzscaled
    linarith
  have heq : c^2 * ((1-θ)^2/3) = 3*m^2 := by
    dsimp [c]
    field_simp [ne_of_gt (sub_pos.mpr hθ1)]
    <;> ring
  have hfinal : c^2 * ((1-θ)^2/3) ≤ c^2 * μ.real G := by
    rw [heq]
    exact hcsq
  exact le_of_mul_le_mul_left hfinal (sq_pos_of_pos hc)

end
end RandNLA.NegativeU
