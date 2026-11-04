import RandNLA.MatrixCertificate
import RandNLA.FourthAlgebra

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
