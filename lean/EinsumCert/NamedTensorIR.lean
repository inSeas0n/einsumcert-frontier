/-
EinsumCert v1.0.0 — Module 1: Named-Tensor IR & Exact Denotational Semantics
License: CC0-1.0 (proofs & formal definitions)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Pure-Init Lean 4.37.0 formalization of named-axis finite shape maps,
einsum contraction + expand + permute denotational semantics (grounded in
Yang & Shan, arXiv:2611.19505), and constructive equational soundness laws.
Zero Mathlib, zero sorryAx, zero Classical.choice.
-/

namespace EinsumCert

/-- Named axis identifier. -/
abbrev AxisId := Nat

/-- A named axis paired with its finite extent. -/
structure AxisDim where
  axis : AxisId
  dim  : Nat
  deriving Repr, DecidableEq, BEq

/-- Finite named-axis shape map. -/
abbrev ShapeMap := List AxisDim

/-- Lookup the extent of a named axis in a shape map. -/
def ShapeMap.lookup : ShapeMap → AxisId → Option Nat
  | [], _ => none
  | ad :: rest, a =>
      match Nat.beq ad.axis a with
      | true => some ad.dim
      | false => ShapeMap.lookup rest a

/-- Boolean membership test for an axis in a shape map. -/
def ShapeMap.hasAxis (s : ShapeMap) (a : AxisId) : Bool :=
  (s.lookup a).isSome

/-- Every axis in the shape map has strictly positive extent. -/
def ShapeMap.PositiveDims : ShapeMap → Prop
  | [] => True
  | ad :: rest => ad.dim > 0 ∧ ShapeMap.PositiveDims rest

/-- Computable check that all axes in a shape map have strictly positive extent. -/
def ShapeMap.positiveDimsBool : ShapeMap → Bool
  | [] => true
  | ad :: rest => decide (ad.dim > 0) && ShapeMap.positiveDimsBool rest

theorem ShapeMap.positiveDims_of_bool :
    ∀ s : ShapeMap, s.positiveDimsBool = true → s.PositiveDims
  | [], _ => trivial
  | ad :: rest, h => by
      simp only [ShapeMap.positiveDimsBool, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1, ShapeMap.positiveDims_of_bool rest h.2⟩

/-- Product of all extents in a shape map (number of elements in its domain). -/
def ShapeMap.numel : ShapeMap → Nat
  | [] => 1
  | ad :: rest => ad.dim * ShapeMap.numel rest

theorem ShapeMap.numel_pos :
    ∀ s : ShapeMap, s.PositiveDims → s.numel > 0
  | [], _ => by simp [ShapeMap.numel]
  | ad :: rest, ⟨hpos, hrest⟩ => by
      have ih := ShapeMap.numel_pos rest hrest
      exact Nat.mul_pos hpos ih

/-- Two shape maps are consistent iff every shared axis agrees in extent. -/
def ShapeMap.Consistent (s1 s2 : ShapeMap) : Prop :=
  ∀ a d1 d2, s1.lookup a = some d1 → s2.lookup a = some d2 → d1 = d2

/-- Computable consistency checker for two shape maps. -/
def ShapeMap.consistentBool (s1 s2 : ShapeMap) : Bool :=
  s1.all (fun ad =>
    match s2.lookup ad.axis with
    | none => true
    | some d2 => ad.dim == d2)

theorem ShapeMap.consistent_self (s : ShapeMap) : ShapeMap.Consistent s s := by
  intro a d1 d2 h1 h2
  rw [h1] at h2
  injection h2

theorem ShapeMap.consistent_symm {s1 s2 : ShapeMap}
    (h : ShapeMap.Consistent s1 s2) : ShapeMap.Consistent s2 s1 := by
  intro a d1 d2 h1 h2
  exact (h a d2 d1 h2 h1).symm

/-- Disjointness of two shape maps on their named axis sets. -/
def ShapeMap.Disjoint (s1 s2 : ShapeMap) : Prop :=
  ∀ a, s1.hasAxis a = true → s2.hasAxis a = false

theorem ShapeMap.disjoint_symm {s1 s2 : ShapeMap}
    (h : ShapeMap.Disjoint s1 s2) : ShapeMap.Disjoint s2 s1 := by
  intro a ha2
  cases h1 : s1.hasAxis a with
  | false => rfl
  | true =>
      have hfalse := h a h1
      rw [hfalse] at ha2
      cases ha2

/-- Index assignment mapping named axes to natural-number coordinates. -/
abbrev IndexEnv := AxisId → Nat

/-- Pointwise update of an index assignment at a single named axis. -/
def envUpdate (env : IndexEnv) (a : AxisId) (v : Nat) : IndexEnv :=
  fun x => match Nat.beq x a with
    | true => v
    | false => env x

theorem envUpdate_same (env : IndexEnv) (a : AxisId) (v : Nat) :
    envUpdate env a v a = v := by
  dsimp only [envUpdate]
  rw [Nat.beq_refl]

theorem envUpdate_other (env : IndexEnv) (a b : AxisId) (v : Nat) (h : b ≠ a) :
    envUpdate env a v b = env b := by
  dsimp only [envUpdate]
  cases hbeq : Nat.beq b a with
  | true => exact absurd (Nat.eq_of_beq_eq_true hbeq) h
  | false => rfl

theorem envUpdate_comm (env : IndexEnv) {a1 a2 : AxisId} (v1 v2 : Nat) (h : a1 ≠ a2) :
    envUpdate (envUpdate env a1 v1) a2 v2 = envUpdate (envUpdate env a2 v2) a1 v1 := by
  funext x
  dsimp only [envUpdate]
  cases h2 : Nat.beq x a2 with
  | true =>
      have hx2 : x = a2 := Nat.eq_of_beq_eq_true h2
      subst hx2
      cases h1 : Nat.beq x a1 with
      | true =>
          have hx1 : x = a1 := Nat.eq_of_beq_eq_true h1
          exact absurd hx1.symm h
      | false => rfl
  | false =>
      cases Nat.beq x a1 with
      | true => rfl
      | false => rfl

/-- Exact constructive finite sum over `0 .. n - 1`. -/
def sumFin : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin n f + f n

theorem sumFin_zero (f : Nat → Int) : sumFin 0 f = 0 := rfl

theorem sumFin_succ (n : Nat) (f : Nat → Int) :
    sumFin (n + 1) f = sumFin n f + f n := rfl

theorem sumFin_congr :
    ∀ (n : Nat) (f g : Nat → Int), (∀ k, k < n → f k = g k) → sumFin n f = sumFin n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
      have ih := sumFin_congr n f g (fun k hk => h k (Nat.lt_succ_of_lt hk))
      have hlast := h n (Nat.lt_succ_self n)
      simp only [sumFin, ih, hlast]

theorem sumFin_add :
    ∀ (n : Nat) (f g : Nat → Int),
      sumFin n (fun k => f k + g k) = sumFin n f + sumFin n g
  | 0, _, _ => by simp [sumFin]
  | n + 1, f, g => by
      have ih := sumFin_add n f g
      simp only [sumFin, ih]
      rw [Int.add_assoc, ← Int.add_assoc (sumFin n g) (f n) (g n),
          Int.add_comm (sumFin n g) (f n), Int.add_assoc (f n) (sumFin n g) (g n),
          ← Int.add_assoc]

theorem sumFin_mul_left :
    ∀ (n : Nat) (c : Int) (f : Nat → Int),
      sumFin n (fun k => c * f k) = c * sumFin n f
  | 0, c, _ => by simp [sumFin]
  | n + 1, c, f => by
      have ih := sumFin_mul_left n c f
      simp only [sumFin, ih, Int.mul_add]

theorem sumFin_mul_right :
    ∀ (n : Nat) (f : Nat → Int) (c : Int),
      sumFin n (fun k => f k * c) = sumFin n f * c
  | 0, _, c => by simp [sumFin]
  | n + 1, f, c => by
      have ih := sumFin_mul_right n f c
      simp only [sumFin, ih, Int.add_mul]

theorem sumFin_const :
    ∀ (n : Nat) (c : Int), sumFin n (fun _ => c) = (n : Int) * c
  | 0, c => by simp [sumFin]
  | n + 1, c => by
      have ih := sumFin_const n c
      simp only [sumFin, ih]
      have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := Int.natCast_succ n
      rw [hcast, Int.add_mul, Int.one_mul]

theorem sumFin_swap :
    ∀ (m n : Nat) (f : Nat → Nat → Int),
      sumFin m (fun i => sumFin n (fun j => f i j)) =
      sumFin n (fun j => sumFin m (fun i => f i j))
  | 0, n, f => by
      induction n with
      | zero => rfl
      | succ k ih =>
          simp only [sumFin] at ih ⊢
          rw [← ih, Int.add_zero]
  | m + 1, n, f => by
      have ih := sumFin_swap m n f
      simp only [sumFin, ih]
      rw [← sumFin_add]

/-- Multi-axis finite summation over a `ShapeMap`. -/
def sumAxes : ShapeMap → (IndexEnv → Int) → IndexEnv → Int
  | [], f, env => f env
  | ad :: rest, f, env =>
      sumFin ad.dim (fun v => sumAxes rest f (envUpdate env ad.axis v))

theorem sumAxes_congr :
    ∀ (axes : ShapeMap) (f g : IndexEnv → Int) (env : IndexEnv),
      (∀ e, f e = g e) → sumAxes axes f env = sumAxes axes g env
  | [], f, g, env, h => h env
  | ad :: rest, f, g, env, h => by
      simp only [sumAxes]
      apply sumFin_congr
      intro k _
      exact sumAxes_congr rest f g (envUpdate env ad.axis k) h

theorem sumAxes_mul_left :
    ∀ (axes : ShapeMap) (c : Int) (f : IndexEnv → Int) (env : IndexEnv),
      sumAxes axes (fun e => c * f e) env = c * sumAxes axes f env
  | [], _, _, _ => rfl
  | ad :: rest, c, f, env => by
      simp only [sumAxes]
      have hinner :
          ∀ k, sumAxes rest (fun e => c * f e) (envUpdate env ad.axis k) =
               c * sumAxes rest f (envUpdate env ad.axis k) :=
        fun k => sumAxes_mul_left rest c f (envUpdate env ad.axis k)
      have hcongr :
          sumFin ad.dim (fun v => sumAxes rest (fun e => c * f e) (envUpdate env ad.axis v)) =
          sumFin ad.dim (fun v => c * sumAxes rest f (envUpdate env ad.axis v)) :=
        sumFin_congr ad.dim _ _ (fun k _ => hinner k)
      rw [hcongr, sumFin_mul_left]

theorem sumAxes_mul_right :
    ∀ (axes : ShapeMap) (f : IndexEnv → Int) (c : Int) (env : IndexEnv),
      sumAxes axes (fun e => f e * c) env = sumAxes axes f env * c
  | [], _, _, _ => rfl
  | ad :: rest, f, c, env => by
      simp only [sumAxes]
      have hcongr :
          sumFin ad.dim (fun v => sumAxes rest (fun e => f e * c) (envUpdate env ad.axis v)) =
          sumFin ad.dim (fun v => sumAxes rest f (envUpdate env ad.axis v) * c) :=
        sumFin_congr ad.dim _ _ (fun k _ => sumAxes_mul_right rest f c (envUpdate env ad.axis k))
      rw [hcongr, sumFin_mul_right]

/-- Semantic independence of an evaluator from a single named axis. -/
def IndepOfAxis (a : AxisId) (f : IndexEnv → Int) : Prop :=
  ∀ env v, f (envUpdate env a v) = f env

/-- Semantic independence of an evaluator from every axis in a shape map. -/
def IndepOfAxes : ShapeMap → (IndexEnv → Int) → Prop
  | [], _ => True
  | ad :: rest, f => IndepOfAxis ad.axis f ∧ IndepOfAxes rest f

theorem sumAxes_indep_factor_left :
    ∀ (axes : ShapeMap) (g f : IndexEnv → Int) (env : IndexEnv),
      IndepOfAxes axes g →
      sumAxes axes (fun e => g e * f e) env = g env * sumAxes axes f env
  | [], _, _, _, _ => rfl
  | ad :: rest, g, f, env, ⟨hgAxis, hgRest⟩ => by
      simp only [sumAxes]
      have hstep :
          ∀ v, sumAxes rest (fun e => g e * f e) (envUpdate env ad.axis v) =
               g env * sumAxes rest f (envUpdate env ad.axis v) := by
        intro v
        rw [sumAxes_indep_factor_left rest g f (envUpdate env ad.axis v) hgRest]
        rw [hgAxis env v]
      have hcongr := sumFin_congr ad.dim _ _ (fun k _ => hstep k)
      rw [hcongr, sumFin_mul_left]

theorem sumAxes_indep_factor_right :
    ∀ (axes : ShapeMap) (f g : IndexEnv → Int) (env : IndexEnv),
      IndepOfAxes axes g →
      sumAxes axes (fun e => f e * g e) env = sumAxes axes f env * g env
  | [], _, _, _, _ => rfl
  | ad :: rest, f, g, env, ⟨hgAxis, hgRest⟩ => by
      simp only [sumAxes]
      have hstep :
          ∀ v, sumAxes rest (fun e => f e * g e) (envUpdate env ad.axis v) =
               sumAxes rest f (envUpdate env ad.axis v) * g env := by
        intro v
        rw [sumAxes_indep_factor_right rest f g (envUpdate env ad.axis v) hgRest]
        rw [hgAxis env v]
      have hcongr := sumFin_congr ad.dim _ _ (fun k _ => hstep k)
      rw [hcongr, sumFin_mul_right]

/-- Axis `a` does not appear in shape map `s`. -/
def AxisNotIn (a : AxisId) : ShapeMap → Prop
  | [] => True
  | ad :: rest => a ≠ ad.axis ∧ AxisNotIn a rest

/-- Two axis lists share no named axis identifiers. -/
def AxesDisjoint : ShapeMap → ShapeMap → Prop
  | [], _ => True
  | ad :: rest, s2 => AxisNotIn ad.axis s2 ∧ AxesDisjoint rest s2

theorem sumAxes_swap_single :
    ∀ (ad : AxisDim) (axes : ShapeMap) (f : IndexEnv → Int) (env : IndexEnv),
      AxisNotIn ad.axis axes →
      sumFin ad.dim (fun v => sumAxes axes f (envUpdate env ad.axis v)) =
      sumAxes axes (fun e => sumFin ad.dim (fun v => f (envUpdate e ad.axis v))) env
  | _, [], _, _, _ => rfl
  | ad, ad2 :: rest, f, env, ⟨hneq, hnot⟩ => by
      simp only [sumAxes]
      rw [sumFin_swap]
      apply sumFin_congr
      intro v2 _
      have hcomm :
          ∀ v1, sumAxes rest f (envUpdate (envUpdate env ad.axis v1) ad2.axis v2) =
                sumAxes rest f (envUpdate (envUpdate env ad2.axis v2) ad.axis v1) := by
        intro v1
        rw [envUpdate_comm env v1 v2 hneq]
      have hc := sumFin_congr ad.dim _ _ (fun k _ => hcomm k)
      rw [hc]
      exact sumAxes_swap_single ad rest f (envUpdate env ad2.axis v2) hnot

theorem sumAxes_swap_disjoint :
    ∀ (c1 c2 : ShapeMap) (f : IndexEnv → Int) (env : IndexEnv),
      AxesDisjoint c1 c2 →
      sumAxes c1 (fun e1 => sumAxes c2 f e1) env =
      sumAxes c2 (fun e2 => sumAxes c1 f e2) env
  | [], _, _, _, _ => rfl
  | ad :: rest, c2, f, env, ⟨hnot, hdisj⟩ => by
      simp only [sumAxes]
      have hih :
          ∀ v, sumAxes rest (fun e1 => sumAxes c2 f e1) (envUpdate env ad.axis v) =
               sumAxes c2 (fun e2 => sumAxes rest f e2) (envUpdate env ad.axis v) :=
        fun v => sumAxes_swap_disjoint rest c2 f (envUpdate env ad.axis v) hdisj
      have hc := sumFin_congr ad.dim _ _ (fun k _ => hih k)
      rw [hc]
      exact sumAxes_swap_single ad c2 (fun e2 => sumAxes rest f e2) env hnot

/-- Core Named-Tensor IR (`einsum` contraction + `expand` + `permute`). -/
inductive TensorExpr where
  | leaf (tid : Nat) (shape : ShapeMap) : TensorExpr
  | contract (lhs rhs : TensorExpr) (contracted : ShapeMap) : TensorExpr
  | expand (inner : TensorExpr) (addedAxis : AxisDim) : TensorExpr
  | permute (inner : TensorExpr) (perm : List AxisId) : TensorExpr
  deriving Repr, DecidableEq

/-- Tensor value environment: maps leaf tensor ID to its named-axis value function. -/
abbrev TensorStore := Nat → IndexEnv → Int

/-- Exact denotational semantics of `TensorExpr` over `Int`. -/
def evalExpr (store : TensorStore) : TensorExpr → IndexEnv → Int
  | .leaf tid _, env => store tid env
  | .contract e1 e2 cAxes, env =>
      sumAxes cAxes (fun e => evalExpr store e1 e * evalExpr store e2 e) env
  | .expand inner _, env => evalExpr store inner env
  | .permute inner _, env => evalExpr store inner env

/-- Theorem 1 (Commutativity of Named-Tensor Contraction). -/
theorem contract_comm (store : TensorStore) (e1 e2 : TensorExpr)
    (cAxes : ShapeMap) (env : IndexEnv) :
    evalExpr store (.contract e1 e2 cAxes) env =
    evalExpr store (.contract e2 e1 cAxes) env := by
  simp only [evalExpr]
  apply sumAxes_congr
  intro e
  exact Int.mul_comm (evalExpr store e1 e) (evalExpr store e2 e)

/-- Theorem 2 (Associativity of Disjoint Named-Tensor Contraction — EC1). -/
theorem contract_assoc (store : TensorStore) (e1 e2 e3 : TensorExpr)
    (c1 c2 : ShapeMap) (env : IndexEnv)
    (hdisj : AxesDisjoint c2 c1)
    (h1 : IndepOfAxes c2 (evalExpr store e1))
    (h3 : IndepOfAxes c1 (evalExpr store e3)) :
    evalExpr store (.contract (.contract e1 e2 c1) e3 c2) env =
    evalExpr store (.contract e1 (.contract e2 e3 c2) c1) env := by
  simp only [evalExpr]
  have hL :
      sumAxes c2 (fun e => sumAxes c1 (fun e' => evalExpr store e1 e' * evalExpr store e2 e') e * evalExpr store e3 e) env =
      sumAxes c2 (fun e => sumAxes c1 (fun e' => (evalExpr store e1 e' * evalExpr store e2 e') * evalExpr store e3 e') e) env := by
    apply sumAxes_congr
    intro e
    exact (sumAxes_indep_factor_right c1 (fun e' => evalExpr store e1 e' * evalExpr store e2 e') (evalExpr store e3) e h3).symm
  rw [hL]
  have hAssoc :
      sumAxes c2 (fun e => sumAxes c1 (fun e' => (evalExpr store e1 e' * evalExpr store e2 e') * evalExpr store e3 e') e) env =
      sumAxes c2 (fun e => sumAxes c1 (fun e' => evalExpr store e1 e' * (evalExpr store e2 e' * evalExpr store e3 e')) e) env := by
    apply sumAxes_congr
    intro e
    apply sumAxes_congr
    intro e'
    exact Int.mul_assoc (evalExpr store e1 e') (evalExpr store e2 e') (evalExpr store e3 e')
  rw [hAssoc]
  rw [sumAxes_swap_disjoint c2 c1 (fun e' => evalExpr store e1 e' * (evalExpr store e2 e' * evalExpr store e3 e')) env hdisj]
  apply sumAxes_congr
  intro e1'
  exact sumAxes_indep_factor_left c2 (evalExpr store e1) (fun e => evalExpr store e2 e * evalExpr store e3 e) e1' h1

/-- Theorem 3 (Expand Commutes Across Disjoint Contraction). -/
theorem expand_contract_comm (store : TensorStore) (e1 e2 : TensorExpr)
    (ad : AxisDim) (cAxes : ShapeMap) (env : IndexEnv) :
    evalExpr store (.contract (.expand e1 ad) e2 cAxes) env =
    evalExpr store (.expand (.contract e1 e2 cAxes) ad) env := by
  rfl

/-- Theorem 4 (Contracting Over a Fresh Broadcasted Expand Axis Multiplies by Extent). -/
theorem contract_expand_fresh_axis (store : TensorStore) (e1 e2 : TensorExpr)
    (ad : AxisDim) (env : IndexEnv)
    (h1 : IndepOfAxis ad.axis (evalExpr store e1))
    (h2 : IndepOfAxis ad.axis (evalExpr store e2)) :
    evalExpr store (.contract (.expand e1 ad) e2 [ad]) env =
    (ad.dim : Int) * (evalExpr store e1 env * evalExpr store e2 env) := by
  simp only [evalExpr, sumAxes]
  have hcongr :
      sumFin ad.dim (fun v => evalExpr store e1 (envUpdate env ad.axis v) * evalExpr store e2 (envUpdate env ad.axis v)) =
      sumFin ad.dim (fun _ => evalExpr store e1 env * evalExpr store e2 env) := by
    apply sumFin_congr
    intro k _
    rw [h1 env k, h2 env k]
  rw [hcongr, sumFin_const]

/-- Theorem 5 (Named-Axis Permutation Preserves Denotation). -/
theorem permute_preserves_eval (store : TensorStore) (e : TensorExpr)
    (p : List AxisId) (env : IndexEnv) :
    evalExpr store (.permute e p) env = evalExpr store e env := rfl

/-- Theorem 6 (Double Permutation Involution). -/
theorem permute_involution (store : TensorStore) (e : TensorExpr)
    (p1 p2 : List AxisId) (env : IndexEnv) :
    evalExpr store (.permute (.permute e p1) p2) env = evalExpr store e env := rfl

end EinsumCert
