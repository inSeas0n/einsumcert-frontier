/-
EinsumCert v1.0.0 — Module 2: Proof-Carrying E-Graph Rewrite Traces & Cost Soundness
License: CC0-1.0 (proofs & formal definitions)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Formalizes witnessed contraction-tree e-graph rewrite steps, inductive trace
denotational soundness, positive contraction FLOP cost accounting, and
constructive refutations of BUG1 (invalid shared-axis factorization) and
illegal expand-axis collapse.
-/

import EinsumCert.NamedTensorIR

namespace EinsumCert

/-- Witnessed single rewrite rule emitted by the EinsumCert e-graph saturator. -/
inductive RewriteStep where
  | comm : RewriteStep
  | assocL2R : RewriteStep
  | assocR2L : RewriteStep
  | permuteElim : RewriteStep
  | expandContractComm : RewriteStep
  | congContractLeft (inner : RewriteStep) : RewriteStep
  | congContractRight (inner : RewriteStep) : RewriteStep
  | congExpand (inner : RewriteStep) : RewriteStep
  | congPermute (inner : RewriteStep) : RewriteStep
  deriving Repr, DecidableEq

/-- Validity predicate certifying that a single e-graph rewrite step satisfies
    all algebraic and independence side conditions. -/
inductive ValidStep (store : TensorStore) :
    RewriteStep → TensorExpr → TensorExpr → Prop where
  | comm (e1 e2 : TensorExpr) (c : ShapeMap) :
      ValidStep store .comm (.contract e1 e2 c) (.contract e2 e1 c)
  | assocL2R (e1 e2 e3 : TensorExpr) (c1 c2 : ShapeMap)
      (hdisj : AxesDisjoint c2 c1)
      (h1 : IndepOfAxes c2 (evalExpr store e1))
      (h3 : IndepOfAxes c1 (evalExpr store e3)) :
      ValidStep store .assocL2R
        (.contract (.contract e1 e2 c1) e3 c2)
        (.contract e1 (.contract e2 e3 c2) c1)
  | assocR2L (e1 e2 e3 : TensorExpr) (c1 c2 : ShapeMap)
      (hdisj : AxesDisjoint c2 c1)
      (h1 : IndepOfAxes c2 (evalExpr store e1))
      (h3 : IndepOfAxes c1 (evalExpr store e3)) :
      ValidStep store .assocR2L
        (.contract e1 (.contract e2 e3 c2) c1)
        (.contract (.contract e1 e2 c1) e3 c2)
  | permuteElim (e : TensorExpr) (p : List AxisId) :
      ValidStep store .permuteElim (.permute e p) e
  | expandContractComm (e1 e2 : TensorExpr) (ad : AxisDim) (c : ShapeMap) :
      ValidStep store .expandContractComm
        (.contract (.expand e1 ad) e2 c)
        (.expand (.contract e1 e2 c) ad)
  | congContractLeft {step : RewriteStep} {e1 e1' e2 : TensorExpr} {c : ShapeMap}
      (h : ValidStep store step e1 e1') :
      ValidStep store (.congContractLeft step)
        (.contract e1 e2 c) (.contract e1' e2 c)
  | congContractRight {step : RewriteStep} {e1 e2 e2' : TensorExpr} {c : ShapeMap}
      (h : ValidStep store step e2 e2') :
      ValidStep store (.congContractRight step)
        (.contract e1 e2 c) (.contract e1 e2' c)
  | congExpand {step : RewriteStep} {e e' : TensorExpr} {ad : AxisDim}
      (h : ValidStep store step e e') :
      ValidStep store (.congExpand step) (.expand e ad) (.expand e' ad)
  | congPermute {step : RewriteStep} {e e' : TensorExpr} {p : List AxisId}
      (h : ValidStep store step e e') :
      ValidStep store (.congPermute step) (.permute e p) (.permute e' p)

/-- Theorem 7 (Single Witnessed Rewrite Step Soundness). -/
theorem validStep_sound {store : TensorStore} {step : RewriteStep}
    {src dst : TensorExpr} (hv : ValidStep store step src dst) :
    ∀ env, evalExpr store src env = evalExpr store dst env := by
  induction hv with
  | comm e1 e2 c =>
      intro env
      exact contract_comm store e1 e2 c env
  | assocL2R e1 e2 e3 c1 c2 hdisj h1 h3 =>
      intro env
      exact contract_assoc store e1 e2 e3 c1 c2 env hdisj h1 h3
  | assocR2L e1 e2 e3 c1 c2 hdisj h1 h3 =>
      intro env
      exact (contract_assoc store e1 e2 e3 c1 c2 env hdisj h1 h3).symm
  | permuteElim e p =>
      intro env
      exact permute_preserves_eval store e p env
  | expandContractComm e1 e2 ad c =>
      intro env
      exact expand_contract_comm store e1 e2 ad c env
  | congContractLeft _ ih =>
      intro env
      simp only [evalExpr]
      apply sumAxes_congr
      intro e
      rw [ih e]
  | congContractRight _ ih =>
      intro env
      simp only [evalExpr]
      apply sumAxes_congr
      intro e
      rw [ih e]
  | congExpand _ ih =>
      intro env
      simp only [evalExpr]
      exact ih env
  | congPermute _ ih =>
      intro env
      simp only [evalExpr]
      exact ih env

/-- Multi-step witnessed e-graph derivation trace from `src` to `dst`. -/
inductive ValidTrace (store : TensorStore) :
    TensorExpr → TensorExpr → List RewriteStep → Prop where
  | refl (e : TensorExpr) : ValidTrace store e e []
  | cons {e1 e2 e3 : TensorExpr} {s : RewriteStep} {rest : List RewriteStep}
      (hstep : ValidStep store s e1 e2)
      (htail : ValidTrace store e2 e3 rest) :
      ValidTrace store e1 e3 (s :: rest)

/-- Theorem 8 (Inductive E-Graph Rewrite Trace Soundness). -/
theorem trace_preserves_denotation {store : TensorStore}
    {src dst : TensorExpr} {steps : List RewriteStep}
    (ht : ValidTrace store src dst steps) :
    ∀ env, evalExpr store src env = evalExpr store dst env := by
  induction ht with
  | refl _ =>
      intro _
      rfl
  | cons hstep _ ih =>
      intro env
      exact Eq.trans (validStep_sound hstep env) (ih env)

/-- Theorem 9 (Trace Concatenation Preserves Validity). -/
theorem validTrace_trans {store : TensorStore}
    {e1 e2 e3 : TensorExpr} {s1 s2 : List RewriteStep}
    (h1 : ValidTrace store e1 e2 s1) (h2 : ValidTrace store e2 e3 s2) :
    ValidTrace store e1 e3 (s1 ++ s2) := by
  induction h1 with
  | refl _ => exact h2
  | cons hstep _ ih => exact .cons hstep (ih h2)

/-- Merge two shape maps without duplicating axis identifiers. -/
def ShapeMap.union (s1 s2 : ShapeMap) : ShapeMap :=
  s1 ++ s2.filter (fun ad => !s1.hasAxis ad.axis)

/-- Remove contracted axes from a shape map. -/
def ShapeMap.removeAxes (s c : ShapeMap) : ShapeMap :=
  s.filter (fun ad => !c.hasAxis ad.axis)

/-- Syntactic output shape of a `TensorExpr`. -/
def exprShape : TensorExpr → ShapeMap
  | .leaf _ s => s
  | .contract l r c => (ShapeMap.union (exprShape l) (exprShape r)).removeAxes c
  | .expand inner ad => ad :: exprShape inner
  | .permute inner _ => exprShape inner

/-- Exact FLOP cost model for a binary contraction (`2 * |Out| * |Contracted|`). -/
def contractionFlops (outShape cAxes : ShapeMap) : Nat :=
  2 * outShape.numel * cAxes.numel

/-- Recursive contraction-tree FLOP cost. -/
def exprFlopCost : TensorExpr → Nat
  | .leaf _ _ => 0
  | .contract l r c =>
      let outS := (ShapeMap.union (exprShape l) (exprShape r)).removeAxes c
      exprFlopCost l + exprFlopCost r + contractionFlops outS c
  | .expand inner _ => exprFlopCost inner
  | .permute inner _ => exprFlopCost inner

/-- Theorem 10 (Contraction FLOP Cost Strict Positivity). -/
theorem contractionFlops_pos (outShape cAxes : ShapeMap)
    (ho : outShape.PositiveDims) (hc : cAxes.PositiveDims) :
    contractionFlops outShape cAxes > 0 := by
  unfold contractionFlops
  have h1 := ShapeMap.numel_pos outShape ho
  have h2 := ShapeMap.numel_pos cAxes hc
  have h3 : 2 * outShape.numel > 0 := Nat.mul_pos (by decide) h1
  exact Nat.mul_pos h3 h2

theorem ShapeMap.positiveDims_filter :
    ∀ (s : ShapeMap) (p : AxisDim → Bool),
      ShapeMap.PositiveDims s → ShapeMap.PositiveDims (s.filter p)
  | [], _, _ => trivial
  | ad :: rest, p, ⟨hpos, hrest⟩ => by
      simp only [List.filter]
      cases p ad with
      | true => exact ⟨hpos, ShapeMap.positiveDims_filter rest p hrest⟩
      | false => exact ShapeMap.positiveDims_filter rest p hrest

theorem ShapeMap.positiveDims_append :
    ∀ (s1 s2 : ShapeMap),
      ShapeMap.PositiveDims s1 → ShapeMap.PositiveDims s2 → ShapeMap.PositiveDims (s1 ++ s2)
  | [], _, _, h2 => h2
  | _ :: rest, s2, ⟨hpos, hrest⟩, h2 =>
      ⟨hpos, ShapeMap.positiveDims_append rest s2 hrest h2⟩

theorem ShapeMap.positiveDims_union {s1 s2 : ShapeMap}
    (h1 : ShapeMap.PositiveDims s1) (h2 : ShapeMap.PositiveDims s2) :
    ShapeMap.PositiveDims (ShapeMap.union s1 s2) :=
  ShapeMap.positiveDims_append s1 _ h1 (ShapeMap.positiveDims_filter s2 _ h2)

theorem ShapeMap.positiveDims_removeAxes {s c : ShapeMap}
    (hs : ShapeMap.PositiveDims s) : ShapeMap.PositiveDims (s.removeAxes c) :=
  ShapeMap.positiveDims_filter s _ hs

/-- Theorem 11 (Cost-Optimal Extracted Contraction Preserves Exact Denotation). -/
theorem costImprovement_preserves_semantics {store : TensorStore}
    {src dst : TensorExpr} {steps : List RewriteStep}
    (ht : ValidTrace store src dst steps)
    (_hcost : exprFlopCost dst ≤ exprFlopCost src) :
    ∀ env, evalExpr store dst env = evalExpr store src env := by
  intro env
  exact (trace_preserves_denotation ht env).symm

/-- Theorem 12 (BUG1 Constructive Refutation: Invalid Shared-Axis Factorization).
    Factoring a shared live Hadamard axis `i,i->i` as `(Σ x_i) * (Σ y_i)` fails
    at the concrete Z3 BUG1 witness `x = [0, -3], y = [6, 7]` (`-21 ≠ -39`). -/
theorem bug1_hadamard_factorization_unsound :
    ∃ (x y : Nat → Int),
      sumFin 2 (fun i => x i * y i) ≠ sumFin 2 x * sumFin 2 y := by
  refine ⟨fun i => if i == 0 then 0 else -3, fun i => if i == 0 then 6 else 7, ?_⟩
  decide

/-- Theorem 13 (ATK-11 / neg_09 Refutation: Illegal Expand-Axis Collapse).
    Dropping a non-unit broadcasted `expand` axis (`dim ≥ 2`) during contraction
    changes the exact denotation whenever the inner value is non-zero. -/
theorem expand_collapse_unsound (d : Nat) (v : Int) (hd : d ≥ 2) (hv : v ≠ 0) :
    (d : Int) * v ≠ v := by
  intro heq
  have hsub : ((d : Int) - 1) * v = 0 := by
    rw [Int.sub_mul, Int.one_mul, heq, Int.sub_self]
  cases Int.mul_eq_zero.mp hsub with
  | inl hd1 =>
      have hdeq : (d : Int) = 1 := Int.eq_of_sub_eq_zero hd1
      have hdn : d = 1 := Int.ofNat.inj hdeq
      rw [hdn] at hd
      exact absurd hd (by decide)
  | inr hv0 => exact hv hv0

end EinsumCert
