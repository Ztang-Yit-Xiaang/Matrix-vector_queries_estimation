import RandNLA.NegativeUNorm
import RandNLA.NegativeUSample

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
