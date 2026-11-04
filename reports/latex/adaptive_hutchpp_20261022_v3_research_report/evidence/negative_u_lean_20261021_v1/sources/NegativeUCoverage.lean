import RandNLA.NegativeUProbability
import Mathlib.Data.Finset.Fold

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
