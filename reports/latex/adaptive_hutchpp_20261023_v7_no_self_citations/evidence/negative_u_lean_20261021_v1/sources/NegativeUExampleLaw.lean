import RandNLA.RademacherModel
import Mathlib.MeasureTheory.Constructions.Pi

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
