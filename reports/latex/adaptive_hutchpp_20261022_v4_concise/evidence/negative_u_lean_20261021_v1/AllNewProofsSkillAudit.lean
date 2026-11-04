import Mathlib.Data.Finset.Fold
import Mathlib.MeasureTheory.Constructions.Pi
import RandNLA.Chain
import RandNLA.FourthAlgebra
import RandNLA.FrozenEstimator
import RandNLA.MatrixCertificate
import RandNLA.PairStatistics
import RandNLA.RademacherModel
import RandNLA.ResidualGeometry
set_option autoImplicit false

/- Exact source copy: lean/RandNLA/NegativeUSample.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUAlgebra.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUNorm.lean -/
/-! Candidate product-norm moments derived directly from finite matrix algebra
and the actual coordinate-Rademacher law; no known-prior model is used. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators

namespace RandNLA.NegativeU
noncomputable section
open RademacherModel

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def candidateProductSq (H : Matrix ι ι ℝ) (g : SignCube ι) : ℝ :=
  ∑ i, (∑ j, H i j * sign (g j)) ^ 2

theorem candidateProductSq_nonneg (H : Matrix ι ι ℝ) (g : SignCube ι) :
    0 ≤ candidateProductSq H g :=
  Finset.sum_nonneg (fun _ _ => sq_nonneg _)

theorem candidateProductSq_eq_quadratic (H : Matrix ι ι ℝ) :
    candidateProductSq H = quadraticForm (H.transpose * H) := by
  funext g
  simp only [candidateProductSq, quadraticForm, Matrix.mul_apply,
    Matrix.transpose_apply, pow_two, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro k _
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem candidateProductSq_mean (H : Matrix ι ι ℝ) :
    (∫ g, candidateProductSq H g ∂cubeLaw ι) = frobeniusSq H := by
  rw [candidateProductSq_eq_quadratic, quadraticForm_mean]
  exact trace_transpose_mul_eq_frobeniusSq H

theorem candidateProductSq_second_le (H : Matrix ι ι ℝ) :
    (∫ g, candidateProductSq H g ^ 2 ∂cubeLaw ι) ≤ 3 * frobeniusSq H ^ 2 := by
  have hsym : (H.transpose * H).transpose = H.transpose * H := by simp
  have hv := MatrixCertificate.quadratic_variance_eq_offDiagonal (H.transpose * H) hsym
  rw [← candidateProductSq_eq_quadratic] at hv
  have hb : offDiagonalSq (H.transpose * H) ≤ frobeniusSq H ^ 2 := by
    calc
      _ ≤ frobeniusSq (H.transpose * H) := offDiagonalSq_le_frobeniusSq _
      _ ≤ frobeniusSq H.transpose * frobeniusSq H := frobeniusSq_mul_le _ _
      _ = _ := by rw [frobeniusSq_transpose]; ring
  rw [variance_eq_sub (MemLp.of_discrete : MemLp (candidateProductSq H) 2 (cubeLaw ι)),
    candidateProductSq_mean] at hv
  change (∫ g, candidateProductSq H g ^ 2 ∂cubeLaw ι) - _ = _ at hv
  linarith

end
end RandNLA.NegativeU


/- Exact source copy: lean/RandNLA/NegativeUProbability.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUCoverage.lean -/
/-! Prior-free U_sep certificate for two fixed finite symmetric matrices.
The two actions share each probe. Independence is only across the actual
checking coordinates. Nesting is not required for this confidence endpoint. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators

namespace RandNLA.NegativeU
noncomputable section
open RademacherModel

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def batchLaw (ι : Type*) [Fintype ι] (s : ℕ) : Measure (Fin s → SignCube ι) :=
  iidLaw (cubeLaw ι) s

instance (s : ℕ) : IsProbabilityMeasure (batchLaw ι s) := by
  unfold batchLaw
  infer_instance

def normEstimateSq (H : Matrix ι ι ℝ) (s : ℕ) (θ : ℝ)
    (w : Fin s → SignCube ι) : ℝ :=
  Finset.univ.fold max 0 (fun i => candidateProductSq H (w i)) / θ

def normFailureAllowance (s : ℕ) (θ : ℝ) : ℝ := (1 - (1 - θ)^2/3)^s

def mseDifference (Ha H0 : Matrix ι ι ℝ) (La L0 : ℝ) : ℝ :=
  variance (quadraticForm Ha) (cubeLaw ι) / La -
    variance (quadraticForm H0) (cubeLaw ι) / L0

def endpointSep (Ha H0 : Matrix ι ι ℝ) (La L0 θ δ : ℝ) (s : ℕ)
    (w : Fin s → SignCube ι) : ℝ :=
  2 * normEstimateSq Ha s θ w / La -
    δ * sampleVariance s (fun i => quadraticForm H0 (w i)) / L0

theorem normEstimateSq_nonneg (H : Matrix ι ι ℝ) (s : ℕ) (θ : ℝ)
    (hθ : 0 < θ) (w : Fin s → SignCube ι) : 0 ≤ normEstimateSq H s θ w := by
  unfold normEstimateSq
  apply div_nonneg _ hθ.le
  exact (Finset.le_fold_max (0 : ℝ)).mpr (Or.inl le_rfl)

theorem product_norm_one_miss (H : Matrix ι ι ℝ) (θ : ℝ)
    (hθ : 0 < θ) (hθ1 : θ < 1) :
    (cubeLaw ι).real {g | candidateProductSq H g < θ * frobeniusSq H} ≤
      1 - (1-θ)^2/3 := by
  by_cases hz : frobeniusSq H = 0
  · have he : {g | candidateProductSq H g < θ * frobeniusSq H} = ∅ := by
      ext g
      simp only [hz, mul_zero, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
      exact not_lt_of_ge (candidateProductSq_nonneg H g)
    rw [he]
    simp only [measureReal_empty]
    nlinarith [sq_nonneg θ]
  · have hp : 0 < frobeniusSq H :=
      lt_of_le_of_ne (frobeniusSq_nonneg H) (Ne.symm hz)
    have h := paley_zygmund_three (cubeLaw ι) (candidateProductSq H)
      (frobeniusSq H) θ (candidateProductSq_nonneg H) hp hθ hθ1
      (candidateProductSq_mean H) (candidateProductSq_second_le H)
    have hc := measureReal_add_measureReal_compl (μ := cubeLaw ι)
      (show MeasurableSet {g | θ * frobeniusSq H ≤ candidateProductSq H g} from .of_discrete)
    have he : {g | θ * frobeniusSq H ≤ candidateProductSq H g}ᶜ =
        {g | candidateProductSq H g < θ * frobeniusSq H} := by
      ext g
      simp
    rw [he, probReal_univ] at hc
    linarith

theorem product_norm_batch_miss (H : Matrix ι ι ℝ) (s : ℕ) (θ : ℝ)
    (hθ : 0 < θ) (hθ1 : θ < 1) :
    (batchLaw ι s).real {w | normEstimateSq H s θ w < frobeniusSq H} ≤
      normFailureAllowance s θ := by
  let B := {g : SignCube ι | candidateProductSq H g < θ * frobeniusSq H}
  have hsub : {w | normEstimateSq H s θ w < frobeniusSq H} ⊆
      Set.pi Set.univ (fun _ : Fin s => B) := by
    intro w hw i _
    have hi : candidateProductSq H (w i) ≤
        Finset.univ.fold max 0 (fun j => candidateProductSq H (w j)) :=
      (Finset.le_fold_max (candidateProductSq H (w i))).mpr
        (Or.inr ⟨i, Finset.mem_univ _, le_rfl⟩)
    have hm := (div_lt_iff₀ hθ).mp hw
    dsimp [B]
    linarith
  have hprob : (batchLaw ι s).real (Set.pi Set.univ (fun _ : Fin s => B)) =
      ((cubeLaw ι).real B)^s := by
    simp only [batchLaw, iidLaw, Measure.real, Measure.pi_pi,
      Finset.prod_const, Finset.card_univ, Fintype.card_fin, ENNReal.toReal_pow]
  calc
    _ ≤ (batchLaw ι s).real (Set.pi Set.univ (fun _ : Fin s => B)) := measureReal_mono hsub
    _ = ((cubeLaw ι).real B)^s := hprob
    _ ≤ (1-(1-θ)^2/3)^s :=
      pow_le_pow_left₀ measureReal_nonneg (product_norm_one_miss H θ hθ hθ1) s

theorem endpointSep_dominates_on_good (Ha H0 : Matrix ι ι ℝ)
    (hHa : Ha.transpose = Ha) (La L0 θ δ : ℝ) (s : ℕ)
    (hLa : 0 < La) (hL0 : 0 < L0) (w : Fin s → SignCube ι)
    (hnorm : frobeniusSq Ha ≤ normEstimateSq Ha s θ w)
    (hlower : δ * sampleVariance s (fun i => quadraticForm H0 (w i)) ≤
      variance (quadraticForm H0) (cubeLaw ι)) :
    mseDifference Ha H0 La L0 ≤ endpointSep Ha H0 La L0 θ δ s w := by
  have hva : variance (quadraticForm Ha) (cubeLaw ι) ≤ 2*frobeniusSq Ha := by
    rw [MatrixCertificate.quadratic_variance_eq_offDiagonal Ha hHa]
    exact mul_le_mul_of_nonneg_left (offDiagonalSq_le_frobeniusSq Ha) (by norm_num)
  have ha := div_le_div_of_nonneg_right (hva.trans (by linarith :
    2*frobeniusSq Ha ≤ 2*normEstimateSq Ha s θ w)) hLa.le
  have h0 := div_le_div_of_nonneg_right hlower hL0.le
  unfold mseDifference endpointSep
  linarith

theorem endpointSep_failure (Ha H0 : Matrix ι ι ℝ)
    (hHa : Ha.transpose = Ha) (La L0 θ δ : ℝ) (s : ℕ) (hs : 2 ≤ s)
    (hLa : 0 < La) (hL0 : 0 < L0)
    (hθ : 0 < θ) (hθ1 : θ < 1) (hδ : 0 < δ) :
    (batchLaw ι s).real {w | endpointSep Ha H0 La L0 θ δ s w <
      mseDifference Ha H0 La L0} ≤ δ + normFailureAllowance s θ := by
  let B := {w : Fin s → SignCube ι | variance (quadraticForm H0) (cubeLaw ι) <
    δ * sampleVariance s (fun i => quadraticForm H0 (w i))}
  let N := {w : Fin s → SignCube ι | normEstimateSq Ha s θ w < frobeniusSq Ha}
  have hsub : {w | endpointSep Ha H0 La L0 θ δ s w < mseDifference Ha H0 La L0} ⊆
      B ∪ N := by
    intro w hw
    by_cases hb : w ∈ B
    · exact Or.inl hb
    by_cases hn : w ∈ N
    · exact Or.inr hn
    have hnorm : frobeniusSq Ha ≤ normEstimateSq Ha s θ w := le_of_not_gt hn
    have hlower : δ * sampleVariance s (fun i => quadraticForm H0 (w i)) ≤
        variance (quadraticForm H0) (cubeLaw ι) := le_of_not_gt hb
    have hh := endpointSep_dominates_on_good Ha H0 hHa La L0 θ δ s hLa hL0 w hnorm hlower
    exact (not_lt_of_ge hh hw).elim
  have hb : (batchLaw ι s).real B ≤ δ :=
    sampleVariance_markov_lower (cubeLaw ι) (quadraticForm H0) s hs δ hδ
  have hn : (batchLaw ι s).real N ≤ normFailureAllowance s θ :=
    product_norm_batch_miss Ha s θ hθ hθ1
  calc
    _ ≤ (batchLaw ι s).real (B ∪ N) := measureReal_mono hsub
    _ ≤ (batchLaw ι s).real B + (batchLaw ι s).real N := measureReal_union_le B N
    _ ≤ δ + normFailureAllowance s θ := add_le_add hb hn

theorem endpointSep_coverage (Ha H0 : Matrix ι ι ℝ)
    (hHa : Ha.transpose = Ha) (La L0 θ δ : ℝ) (s : ℕ) (hs : 2 ≤ s)
    (hLa : 0 < La) (hL0 : 0 < L0)
    (hθ : 0 < θ) (hθ1 : θ < 1) (hδ : 0 < δ) :
    1 - δ - normFailureAllowance s θ ≤ (batchLaw ι s).real
      {w | mseDifference Ha H0 La L0 ≤ endpointSep Ha H0 La L0 θ δ s w} := by
  have hf := endpointSep_failure Ha H0 hHa La L0 θ δ s hs hLa hL0 hθ hθ1 hδ
  have hc := measureReal_add_measureReal_compl (μ := batchLaw ι s)
    (show MeasurableSet {w | mseDifference Ha H0 La L0 ≤ endpointSep Ha H0 La L0 θ δ s w} from .of_discrete)
  have he : {w | mseDifference Ha H0 La L0 ≤ endpointSep Ha H0 La L0 θ δ s w}ᶜ =
      {w | endpointSep Ha H0 La L0 θ δ s w < mseDifference Ha H0 La L0} := by
    ext w
    simp
  rw [he, probReal_univ] at hc
  linarith

theorem endpointSep_joint_safety (Ha H0 : Matrix ι ι ℝ)
    (hHa : Ha.transpose = Ha) (La L0 θ δ : ℝ) (s : ℕ) (hs : 2 ≤ s)
    (hLa : 0 < La) (hL0 : 0 < L0)
    (hθ : 0 < θ) (hθ1 : θ < 1) (hδ : 0 < δ) :
    (batchLaw ι s).real {w | endpointSep Ha H0 La L0 θ δ s w < 0 ∧
      0 ≤ mseDifference Ha H0 La L0} ≤ δ + normFailureAllowance s θ := by
  calc
    _ ≤ (batchLaw ι s).real {w | endpointSep Ha H0 La L0 θ δ s w <
        mseDifference Ha H0 La L0} := measureReal_mono (fun w hw => by
          exact lt_of_lt_of_le hw.1 hw.2)
    _ ≤ _ := endpointSep_failure Ha H0 hHa La L0 θ δ s hs hLa hL0 hθ hθ1 hδ

/-- Prior-free structural interface retaining the project's nested actions.
The coverage proof below uses only symmetry of `Ha`; nesting and idempotence
record the intended Hutch++ residual geometry, rather than hidden norm input. -/
structure StructuralModel (ι : Type*) [Fintype ι] [DecidableEq ι] where
  A : Matrix ι ι ℝ
  R0 : Matrix ι ι ℝ
  Ra : Matrix ι ι ℝ
  symmetric : A.transpose = A
  baseline_symmetric : R0.transpose = R0
  candidate_symmetric : Ra.transpose = Ra
  baseline_idempotent : R0 * R0 = R0
  candidate_idempotent : Ra * Ra = Ra
  nested : Ra * R0 = Ra

def StructuralModel.H0 (m : StructuralModel ι) : Matrix ι ι ℝ := m.R0 * m.A * m.R0
def StructuralModel.Ha (m : StructuralModel ι) : Matrix ι ι ℝ := m.Ra * m.A * m.Ra

theorem structural_endpointSep_certificate (m : StructuralModel ι)
    (La L0 θ δ : ℝ) (s : ℕ) (hs : 2 ≤ s)
    (hLa : 0 < La) (hL0 : 0 < L0)
    (hθ : 0 < θ) (hθ1 : θ < 1) (hδ : 0 < δ) :
    (1 - δ - normFailureAllowance s θ ≤ (batchLaw ι s).real
      {w | mseDifference m.Ha m.H0 La L0 ≤ endpointSep m.Ha m.H0 La L0 θ δ s w}) ∧
    ((batchLaw ι s).real {w | endpointSep m.Ha m.H0 La L0 θ δ s w < 0 ∧
      0 ≤ mseDifference m.Ha m.H0 La L0} ≤ δ + normFailureAllowance s θ) := by
  have hHa : m.Ha.transpose = m.Ha := residual_symmetric m.A m.Ra m.symmetric m.candidate_symmetric
  exact ⟨endpointSep_coverage m.Ha m.H0 hHa La L0 θ δ s hs hLa hL0 hθ hθ1 hδ,
    endpointSep_joint_safety m.Ha m.H0 hHa La L0 θ δ s hs hLa hL0 hθ hθ1 hδ⟩

theorem endpointSep_coverage_sixteen (Ha H0 : Matrix ι ι ℝ)
    (hHa : Ha.transpose = Ha) (La L0 : ℝ) (hLa : 0 < La) (hL0 : 0 < L0) :
    1 - (1 : ℝ)/40 - ((59 : ℝ)/75)^16 ≤ (batchLaw ι 16).real
      {w | mseDifference Ha H0 La L0 ≤ endpointSep Ha H0 La L0 (1/5) (1/40) 16 w} := by
  have h := endpointSep_coverage Ha H0 hHa La L0 (1/5) (1/40) 16
    (by norm_num) hLa hL0 (by norm_num) (by norm_num) (by norm_num)
  convert h using 1 <;> norm_num [normFailureAllowance]

end
end RandNLA.NegativeU


/- Exact source copy: lean/RandNLA/NegativeUPolicy.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUInterface.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUExample.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUExampleLaw.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUExampleStatistics.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUExampleEndpoint.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUExampleBridge.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUPower.lean -/
/-! A declared, nonzero-variance structural power class. The diagonal direction
is removed before checking; the candidate removes the first two-coordinate
block while retaining the second block of amplitude t. -/

open MeasureTheory ProbabilityTheory
open scoped BigOperators
namespace RandNLA.NegativeUPower
noncomputable section
open RademacherModel NegativeU

set_option maxRecDepth 2048

@[simp] private theorem fin4_succ_two : (2 : Fin 4).succ = (3 : Fin 5) := by decide
@[simp] private theorem fin3_succ_two : (2 : Fin 3).succ = (3 : Fin 4) := by decide
@[simp] private theorem fin4_succ_three : (3 : Fin 4).succ = (4 : Fin 5) := by decide
@[simp] private theorem fin5_two_ne_three : (2 : Fin 5) ≠ 3 := by decide
@[simp] private theorem fin5_three_ne_two : (3 : Fin 5) ≠ 2 := by decide

def H0 (t : ℝ) : Matrix (Fin 5) (Fin 5) ℝ := fun i j =>
  if i.val < 2 ∧ j.val < 2 then 1/2 else
    if 2 ≤ i.val ∧ i.val < 4 ∧ 2 ≤ j.val ∧ j.val < 4 then t/2 else 0
def Ha (t : ℝ) : Matrix (Fin 5) (Fin 5) ℝ := fun i j =>
  if 2 ≤ i.val ∧ i.val < 4 ∧ 2 ≤ j.val ∧ j.val < 4 then t/2 else 0
def A (t : ℝ) : Matrix (Fin 5) (Fin 5) ℝ := fun i j =>
  H0 t i j + if i.val = 4 ∧ j.val = 4 then 1 else 0
def Q0 : Matrix (Fin 5) (Fin 1) ℝ := fun i _ => if i.val = 4 then 1 else 0
def Qa : Matrix (Fin 5) (Fin 2) ℝ := fun i j =>
  if j.val = 0 then Q0 i 0 else if i.val < 2 then 1/Real.sqrt 2 else 0

private theorem inv_sqrt_two_sq :
    (1 / Real.sqrt 2) * (1 / Real.sqrt 2) = (1:ℝ)/2 := by
  have hz : Real.sqrt 2 ≠ 0 := by positivity
  have h := Real.sq_sqrt (show (0:ℝ) ≤ 2 by norm_num)
  field_simp
  nlinarith

private theorem inv_sqrt_two_sq' :
    (Real.sqrt 2)⁻¹ * (Real.sqrt 2)⁻¹ = (1:ℝ)/2 := by
  simpa only [one_div] using inv_sqrt_two_sq

theorem A_symmetric (t : ℝ) : (A t).transpose = A t := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [A,H0]

theorem baseline_column_in_candidate (i : Fin 5) : Qa i 0 = Q0 i 0 := by
  simp [Qa]

theorem Q0_orthonormal : Q0.transpose * Q0 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [Q0,Matrix.mul_apply,Fin.sum_univ_succ]

theorem Qa_orthonormal : Qa.transpose * Qa = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [Qa,Q0,Matrix.mul_apply,Fin.sum_univ_succ,inv_sqrt_two_sq']

theorem baseline_residual (t : ℝ) :
    (1-Q0*Q0.transpose)*A t*(1-Q0*Q0.transpose) = H0 t := by
  ext i j
  simp only [Matrix.mul_apply,Matrix.sub_apply,Matrix.one_apply,Matrix.transpose_apply]
  simp only [Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;>
    norm_num [A,H0,Q0,Fin.ext_iff]

theorem candidate_residual (t : ℝ) :
    (1-Qa*Qa.transpose)*A t*(1-Qa*Qa.transpose) = Ha t := by
  ext i j
  simp only [Matrix.mul_apply,Matrix.sub_apply,Matrix.one_apply,Matrix.transpose_apply]
  simp only [Fin.sum_univ_succ]
  fin_cases i <;> fin_cases j <;>
    norm_num [A,H0,Ha,Qa,Q0,Fin.ext_iff,inv_sqrt_two_sq']

theorem baseline_variance (t : ℝ) :
    variance (quadraticForm (H0 t)) (cubeLaw (Fin 5)) = 1+t^2 := by
  rw [quadraticForm_variance]
  · norm_num [H0,Fin.sum_univ_succ]
    ring
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [H0]

theorem candidate_variance (t : ℝ) :
    variance (quadraticForm (Ha t)) (cubeLaw (Fin 5)) = t^2 := by
  rw [quadraticForm_variance]
  · norm_num [Ha,Fin.sum_univ_succ]
    ring
  · intro i j
    fin_cases i <;> fin_cases j <;> norm_num [Ha]

theorem baseline_quadratic (t : ℝ) (g : SignCube (Fin 5)) :
    quadraticForm (H0 t) g =
      (if g 0 = g 1 then 2 else 0) + t * (if g 2 = g 3 then 2 else 0) := by
  cases h0 : g 0 <;> cases h1 : g 1 <;>
    cases h2 : g 2 <;> cases h3 : g 3 <;>
    norm_num [quadraticForm,H0,Fin.sum_univ_succ,h0,h1,h2,h3,sign] <;> ring

theorem candidate_quadratic (t : ℝ) (g : SignCube (Fin 5)) :
    quadraticForm (Ha t) g = t * (if g 2 = g 3 then 2 else 0) := by
  cases h2 : g 2 <;> cases h3 : g 3 <;>
    norm_num [quadraticForm,Ha,Fin.sum_univ_succ,h2,h3,sign] <;> ring

theorem candidate_product (t : ℝ) (g : SignCube (Fin 5)) :
    candidateProductSq (Ha t) g = t^2 * (if g 2 = g 3 then 2 else 0) := by
  cases h2 : g 2 <;> cases h3 : g 3 <;>
    norm_num [candidateProductSq,Ha,Fin.sum_univ_succ,h2,h3,sign] <;> ring

theorem candidate_product_le (t : ℝ) (g : SignCube (Fin 5)) :
    candidateProductSq (Ha t) g ≤ 2*t^2 := by
  rw [candidate_product]
  split_ifs <;> nlinarith [sq_nonneg t]

theorem nonzero_candidate_variance (t : ℝ) (ht : 0<t) :
    0 < variance (quadraticForm (Ha t)) (cubeLaw (Fin 5)) := by
  rw [candidate_variance]
  positivity

theorem beneficial_delta (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100) :
    variance (quadraticForm (Ha t)) (cubeLaw (Fin 5)) / 140 -
      variance (quadraticForm (H0 t)) (cubeLaw (Fin 5)) / 158 < 0 := by
  rw [candidate_variance,baseline_variance]
  have hs : t^2≤1/10000 := by nlinarith
  nlinarith

/-- A real scalar sufficient condition used by the transcript theorem. -/
theorem small_residual_margin (t : ℝ) (ht : 0≤t) (ht1 : t≤1/100) :
    t^2/7 - (1-t)^2/25280 < 0 := by
  have hs : t^2 ≤ 1/10000 := by nlinarith
  have hl : (99:ℝ)/100 ≤ 1-t := by linarith
  have hsq : (99:ℝ)^2/10000 ≤ (1-t)^2 := by nlinarith
  nlinarith

end
end RandNLA.NegativeUPower


/- Exact source copy: lean/RandNLA/NegativeUPowerEndpoint.lean -/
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


/- Exact source copy: lean/RandNLA/NegativeUConfidence.lean -/
/-!
Public entry point for the prior-free candidate-sensitive endpoint U_sep.

Coverage and joint safety are fixed frozen-model results. Useful acceptance
and complete paid-policy MSE are separate concrete matrix-class theorems, with
an actual independent fresh-final product law. No new random-history lift,
repeated-check guarantee or floating-point/oracle-program refinement is claimed.
Existing known-prior MatrixConfidence/HistoryConfidence modules are preserved.
-/

