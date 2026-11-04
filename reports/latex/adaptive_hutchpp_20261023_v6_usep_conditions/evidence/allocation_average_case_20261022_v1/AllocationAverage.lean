import RandNLA.AllocationShape

/-! Finite-population average allocation theory. No individual energy curve
is assumed to have diminishing gains. Probabilistic matrix/rank refinement is
external; the transfer bound also applies to correctly formed rank-aware risks. -/

namespace RandNLA.AllocationAverage
noncomputable section
open Finset

structure Population (ι : Type*) [Fintype ι] where
  weight : ι → ℝ
  nonneg : ∀ i, 0 ≤ weight i
  total : ∑ i, weight i = 1

variable {ι : Type*} [Fintype ι]

def mean (P : Population ι) (f : ι → ℝ) : ℝ := ∑ i, P.weight i * f i

def meanEnergy (P : Population ι) (E : ι → ℕ → ℝ) (q : ℕ) : ℝ :=
  mean P (fun i => E i q)

def meanRisk (P : Population ι) (E : ι → ℕ → ℝ)
    (m : ℝ) (c : ℕ → ℝ) (q : ℕ) : ℝ :=
  mean P (fun i => AllocationShape.risk m (E i) c q)

theorem meanRisk_eq (P : Population ι) (E : ι → ℕ → ℝ)
    (m : ℝ) (c : ℕ → ℝ) (q : ℕ) :
    meanRisk P E m c q = AllocationShape.risk m (meanEnergy P E) c q := by
  unfold meanRisk meanEnergy mean AllocationShape.risk
  rw [Finset.mul_sum, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem mean_gain_eq (P : Population ι) (E : ι → ℕ → ℝ)
    (c : ℕ → ℝ) (q : ℕ) :
    AllocationShape.gain (meanEnergy P E) c q =
      mean P (fun i => AllocationShape.gain (E i) c q) := by
  unfold AllocationShape.gain meanEnergy mean
  rw [← Finset.sum_sub_distrib, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Two local mean-margin signs suffice under diminishing MEAN gains.
Individual curves need not have any shape or sign property. -/
theorem mean_global_of_adjacent_margins
    (P : Population ι) (E : ι → ℕ → ℝ) (m : ℝ) (c : ℕ → ℝ)
    (N k : ℕ) (hk0 : 0 < k) (hkN : k < N)
    (hcost : ∀ j, j < N → c j < c (j + 1))
    (hbudget : ∀ j, j ≤ N → c j < m)
    (hshape : ∀ j, j + 1 < N →
      AllocationShape.gain (meanEnergy P E) c (j + 1) ≤
      AllocationShape.gain (meanEnergy P E) c j)
    (hleft : 0 ≤ AllocationShape.margin m (meanEnergy P E) c (k - 1))
    (hright : AllocationShape.margin m (meanEnergy P E) c k ≤ 0) :
    ∀ j, j ≤ N → meanRisk P E m c k ≤ meanRisk P E m c j := by
  intro j hj
  simp only [meanRisk_eq]
  by_cases hjk : j ≤ k
  · apply AllocationShape.interval_le_of_steps _ j k hjk
    intro t _ htk
    have hm := AllocationShape.margins_antitone m (meanEnergy P E) c N
      hcost hbudget hshape t (k - 1) (by omega) (by omega)
    exact (AllocationShape.risk_step_le_iff m (meanEnergy P E) c t
      (hcost t (by omega)) (hbudget (t + 1) (by omega))).mpr (le_trans hleft hm)
  · apply AllocationShape.interval_ge_of_steps _ k j (by omega)
    intro t hkt htj
    have hm := AllocationShape.margins_antitone m (meanEnergy P E) c N
      hcost hbudget hshape k t hkt (by omega)
    exact (AllocationShape.risk_step_ge_iff m (meanEnergy P E) c t
      (hcost t (by omega)) (hbudget (t + 1) (by omega))).mpr (le_trans hm hright)

/-- For c(q)=2q, the adjacent margin test is an average variance-drop test. -/
theorem two_query_margin_left (V : ℕ → ℝ) (m : ℝ) (k : ℕ) (hk : 0 < k) :
    AllocationShape.margin m (fun q => V q / 2) (fun q => 2 * (q : ℝ)) (k - 1) =
      ((m - 2 * (k : ℝ)) * (V (k - 1) - V k) - 2 * V k) / 4 := by
  have hnat : k - 1 + 1 = k := by omega
  have hcast : ((k - 1 : ℕ) : ℝ) = (k : ℝ) - 1 := by
    rw [Nat.cast_sub (by omega : 1 ≤ k)]
    norm_num
  unfold AllocationShape.margin AllocationShape.remaining AllocationShape.gain
    AllocationShape.charge
  dsimp only
  rw [hnat, hcast]
  ring_nf

theorem two_query_margin_at (V : ℕ → ℝ) (m : ℝ) (k : ℕ) :
    AllocationShape.margin m (fun q => V q / 2) (fun q => 2 * (q : ℝ)) k =
      ((m - 2 * (k : ℝ)) * (V k - V (k + 1)) - 2 * V k) / 4 := by
  unfold AllocationShape.margin AllocationShape.remaining AllocationShape.gain
    AllocationShape.charge
  push_cast
  ring_nf

/-- Uniform error bars turn an observed all-choice near-minimum into a
population all-choice regret bound, without shape or deterministic-rank assumptions. -/
theorem uniform_regret_transfer {α : Type*} (S : Set α) (R observed : α → ℝ)
    (k : α) (eps eta : ℝ)
    (herror : ∀ a ∈ S, |R a - observed a| ≤ eps)
    (hk : k ∈ S)
    (hnear : ∀ a ∈ S, observed k ≤ observed a + eta) :
    ∀ a ∈ S, R k ≤ R a + eta + 2 * eps := by
  intro a ha
  have h1 := (abs_le.mp (herror k hk)).2
  have h2 := (abs_le.mp (herror a ha)).1
  have h3 := hnear a ha
  linarith

/-- Multiplicative envelopes around any reference curve transfer its
approximation factor. No minimizer need exist and zero risks cause no division. -/
theorem relative_near_transfer {α : Type*} (S : Set α) (R ref : α → ℝ)
    (k : α) (eps C : ℝ) (heps0 : 0 ≤ eps) (heps : eps < 1) (hC : 0 ≤ C)
    (hk : k ∈ S)
    (henv : ∀ a ∈ S, (1 - eps) * ref a ≤ R a ∧ R a ≤ (1 + eps) * ref a)
    (href : ∀ a ∈ S, ref k ≤ C * ref a) :
    ∀ a ∈ S, (1 - eps) * R k ≤ C * (1 + eps) * R a := by
  intro a ha
  have hlo : 0 ≤ 1 - eps := by linarith
  have hi := (henv k hk).2
  have hj := (henv a ha).1
  have hplus : 0 ≤ 1 + eps := by linarith
  have h1 := mul_le_mul_of_nonneg_left hi hlo
  have h2 := mul_le_mul_of_nonneg_left (href a ha) (mul_nonneg hlo hplus)
  have h3 := mul_le_mul_of_nonneg_left hj (mul_nonneg hC hplus)
  nlinarith

end
end RandNLA.AllocationAverage
