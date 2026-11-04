import RandNLA.FrozenEstimator
import RandNLA.ResidualGeometry
import Mathlib.MeasureTheory.Constructions.Pi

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
