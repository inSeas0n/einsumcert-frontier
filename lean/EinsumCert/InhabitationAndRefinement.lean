/-
EinsumCert v1.0.0 — Module 5: Constructive Non-Vacuity Inhabitation & Executable Golden-Vector Refinement
License: CC0-1.0 (proofs & formal definitions)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Provides:
1. Constructive non-vacuity inhabitation witnesses for every major predicate
   and theorem in Modules 1-4 (proving no hypothesis is vacuously unsatisfiable).
2. The shared executable evaluator for the 12 canonical Cohort A contractions,
   tiled layout map, 3-bit XOR swizzle table, AVX-512 masked K=120 tail,
   RelTaylor-FP EC2/BUG2 rational envelope, and KernelGuard WF1-WF5 schedule,
   consumed directly by `EmitGoldenVectors.lean` to close the `SCI = ∞` gap.
-/

import EinsumCert.NamedTensorIR
import EinsumCert.EGraphRewriteCert
import EinsumCert.LayoutAlgebra
import EinsumCert.ReassociationErrorAndSchedule

namespace EinsumCert

/-! ### Constructive Non-Vacuity Inhabitation Witnesses (Theorems 39–45) -/

/-- Concrete 3-matrix chain store: A(i:0, j:1), B(j:1, k:2), C(k:2, l:3). -/
def chainWitnessStore : TensorStore
  | 0, env => (env 0 : Int) + 2 * (env 1 : Int) - 1
  | 1, env => 3 * (env 1 : Int) - (env 2 : Int) + 1
  | 2, env => (env 2 : Int) + (env 3 : Int) + 2
  | _, _   => 0

def chainLeafA : TensorExpr := .leaf 0 [⟨0, 4⟩, ⟨1, 6⟩]
def chainLeafB : TensorExpr := .leaf 1 [⟨1, 6⟩, ⟨2, 5⟩]
def chainLeafC : TensorExpr := .leaf 2 [⟨2, 5⟩, ⟨3, 2⟩]

def chainLeft : TensorExpr :=
  .contract (.contract chainLeafA chainLeafB [⟨1, 6⟩]) chainLeafC [⟨2, 5⟩]

def chainRight : TensorExpr :=
  .contract chainLeafA (.contract chainLeafB chainLeafC [⟨2, 5⟩]) [⟨1, 6⟩]

/-- Theorem 39 (Non-Vacuity Inhabitation of `NamedTensorIR.contract_assoc` — EC1). -/
theorem witness_named_ir_assoc :
    ShapeMap.Consistent [⟨0, 4⟩, ⟨1, 6⟩] [⟨1, 6⟩, ⟨2, 5⟩] ∧
    AxesDisjoint [⟨2, 5⟩] [⟨1, 6⟩] ∧
    IndepOfAxes [⟨2, 5⟩] (evalExpr chainWitnessStore chainLeafA) ∧
    IndepOfAxes [⟨1, 6⟩] (evalExpr chainWitnessStore chainLeafC) ∧
    (∀ env, evalExpr chainWitnessStore chainLeft env = evalExpr chainWitnessStore chainRight env) := by
  have hcons : ShapeMap.Consistent [⟨0, 4⟩, ⟨1, 6⟩] [⟨1, 6⟩, ⟨2, 5⟩] := by
    intro a d1 d2 h1 h2
    dsimp only [ShapeMap.lookup] at h1 h2
    cases h0 : Nat.beq 0 a with
    | true =>
        have ha : 0 = a := Nat.eq_of_beq_eq_true h0
        subst ha
        cases h2
    | false =>
        rw [h0] at h1
        cases h1b : Nat.beq 1 a with
        | true =>
            have ha : 1 = a := Nat.eq_of_beq_eq_true h1b
            subst ha
            rw [h1b] at h1 h2
            injection h1 with hd1
            injection h2 with hd2
            exact hd1.symm.trans hd2
        | false =>
            rw [h1b] at h1
            cases h1
  have hdisj : AxesDisjoint [⟨2, 5⟩] [⟨1, 6⟩] := ⟨⟨by decide, trivial⟩, trivial⟩
  have h1 : IndepOfAxes [⟨2, 5⟩] (evalExpr chainWitnessStore chainLeafA) := by
    refine ⟨?_, trivial⟩
    intro env v
    simp [evalExpr, chainLeafA, chainWitnessStore, envUpdate]
  have h3 : IndepOfAxes [⟨1, 6⟩] (evalExpr chainWitnessStore chainLeafC) := by
    refine ⟨?_, trivial⟩
    intro env v
    simp [evalExpr, chainLeafC, chainWitnessStore, envUpdate]
  refine ⟨hcons, hdisj, h1, h3, ?_⟩
  intro env
  exact contract_assoc chainWitnessStore chainLeafA chainLeafB chainLeafC
    [⟨1, 6⟩] [⟨2, 5⟩] env hdisj h1 h3

/-- Theorem 40 (Non-Vacuity Inhabitation of Witnessed E-Graph Trace with Strict FLOP Drop).
    Right-associating `(4×6)·(6×5)·(5×2)` cuts exact FLOPs from `320` to `216`
    while preserving exact denotational semantics via a 1-step `ValidTrace`. -/
theorem witness_egraph_trace_cost_drop :
    ValidTrace chainWitnessStore chainLeft chainRight [.assocL2R] ∧
    exprFlopCost chainRight = 216 ∧
    exprFlopCost chainLeft = 320 ∧
    exprFlopCost chainRight < exprFlopCost chainLeft := by
  have ⟨_, hdisj, h1, h3, _⟩ := witness_named_ir_assoc
  have hstep : ValidStep chainWitnessStore .assocL2R chainLeft chainRight :=
    ValidStep.assocL2R chainLeafA chainLeafB chainLeafC [⟨1, 6⟩] [⟨2, 5⟩] hdisj h1 h3
  have htrace : ValidTrace chainWitnessStore chainLeft chainRight [.assocL2R] :=
    ValidTrace.cons hstep (ValidTrace.refl chainRight)
  exact ⟨htrace, by decide, by decide, by decide⟩

/-- Concrete certified 8×13 tiled layout with 4×4 tiles (non-multiple N=13). -/
def canonicalTiledLayout : TiledLayout :=
  { rows := 8, cols := 13, tileR := 4, tileC := 4,
    strideRow := 64, strideCol := 16, bufLen := 128 }

/-- Theorem 41 (Non-Vacuity Inhabitation of `TiledLayout.Valid` on Non-Multiple `8×13` — EC3a). -/
theorem witness_tiled_layout_valid :
    canonicalTiledLayout.Valid ∧
    canonicalTiledLayout.addr 7 12 < canonicalTiledLayout.bufLen := by
  refine ⟨⟨by decide, by decide, by decide, by decide, Or.inr (Or.inr (by decide))⟩, by decide⟩

/-- Theorem 42 (Non-Vacuity Inhabitation of 3-Bit XOR Bank-Swizzle Bijection — EC3b). -/
theorem witness_xor_swizzle_3bit :
    let r : BitWord 3 := BitWord.ofNat 3 5
    let c : BitWord 3 := BitWord.ofNat 3 3
    let p := xorSwizzle r c
    p.1.toNat = 5 ∧ p.2.toNat = 6 ∧ xorSwizzle p.1 p.2 = (r, c) := by
  exact ⟨by decide, by decide, xorSwizzle_involutive (BitWord.ofNat 3 5) (BitWord.ofNat 3 3)⟩

/-- Theorem 43 (Non-Vacuity Inhabitation of Non-Multiple AVX-512 `K=120, W=16` Tail Exactness — EC4). -/
theorem witness_avx512_k120_tail (a b : Nat → Int) :
    ceilDiv 120 16 = 8 ∧
    sumFin 8 (fun blk => sumFin 16 (fun lane =>
      maskedLane 120 a (blk * 16 + lane) * maskedLane 120 b (blk * 16 + lane))) =
    sumFin 120 (fun k => a k * b k) := by
  refine ⟨by decide, ?_⟩
  have h := avx512_masked_dot_exact 120 16 (by decide) a b
  exact h

/-- Theorem 44 (Non-Vacuity Inhabitation of `RelTaylor-FP` `EC2` Envelope & `BUG2` Detection). -/
theorem witness_reltaylor_ec2 :
    let exactV : ExactRat := ExactRat.ofInt 1
    let eRef   : ExactRat := ExactRat.ofInt 1
    let eOpt   : ExactRat := ExactRat.ofInt 0
    let epsRef : ExactRat := ⟨1, 1000, by decide⟩
    let epsOpt : ExactRat := ⟨1001, 1000, by decide⟩
    ExactRat.le (eRef.sub exactV).abs epsRef ∧
    ExactRat.le (eOpt.sub exactV).abs epsOpt ∧
    ExactRat.le (eOpt.sub eRef).abs (epsRef.add epsOpt) := by
  have href : ExactRat.le ((ExactRat.ofInt 1).sub (ExactRat.ofInt 1)).abs ⟨1, 1000, by decide⟩ := by
    unfold ExactRat.le ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg ExactRat.ofInt
    decide
  have hopt : ExactRat.le ((ExactRat.ofInt 0).sub (ExactRat.ofInt 1)).abs ⟨1001, 1000, by decide⟩ := by
    unfold ExactRat.le ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg ExactRat.ofInt
    decide
  exact ⟨href, hopt, reassociation_triangle_envelope
    (ExactRat.ofInt 1) (ExactRat.ofInt 1) (ExactRat.ofInt 0)
    ⟨1, 1000, by decide⟩ ⟨1001, 1000, by decide⟩ href hopt⟩

/-- Theorem 45 (Non-Vacuity Inhabitation of Static `KernelGuard` `WF1`–`WF5` `sm_89` Schedule — EC5). -/
theorem witness_kernelguard_sm89 :
    let S := canonicalSm89Schedule 4 8192
    S.WellFormed ∧
    S.tLoad 0 < S.tCompute 0 ∧
    S.tCompute 0 < S.tLoad 1 ∧
    S.tLoad 0 < S.tLoad 1 := by
  have hwf := canonicalSm89Schedule_wf 4 8192 (by decide) (by decide)
  have hdrf := wf_implies_full_pipeline_drf (canonicalSm89Schedule 4 8192) hwf 0 (by decide)
  exact ⟨hwf, hdrf.1, hdrf.2.1, hdrf.2.2⟩

/-! ### Executable 12-Case Canonical Golden-Vector Evaluator (Shared with `EmitGoldenVectors.lean`) -/

/-- Row-major flat tensor lookup backed by an `Array Int` and shape dimensions. -/
def flatIndex : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | _ :: ds, idx :: idxs =>
      let stride := ds.foldl (· * ·) 1
      idx * stride + flatIndex ds idxs

/-- Evaluate a `TensorExpr` over all combinations of output axis extents in row-major order. -/
def evalGrid (store : TensorStore) (expr : TensorExpr) :
    ShapeMap → IndexEnv → List Int
  | [], env => [evalExpr store expr env]
  | ad :: rest, env =>
      (List.range ad.dim).flatMap (fun v => evalGrid store expr rest (envUpdate env ad.axis v))

/-- Deterministic signed integer generator in `[-4, 4]` (small enough for exact FP32/Int parity). -/
def detVal (seed idx : Nat) : Int :=
  ((Int.ofNat ((seed * 17 + idx * 7 + 3) % 9)) - 4)

/-- Build a deterministic `Array Int` of length `n` from `detVal seed`. -/
def mkDetArray (seed n : Nat) : Array Int :=
  Array.ofFn (n := n) (fun i => detVal seed i.val)

/-- Lookup a dense row-major array using named axes from an `IndexEnv`. -/
def arrayLookup (arr : Array Int) (axes : ShapeMap) (env : IndexEnv) : Int :=
  let dims := axes.map (·.dim)
  let coords := axes.map (fun ad => env ad.axis)
  let pos := flatIndex dims coords
  arr.getD pos 0

/-- Specification of one canonical Cohort A golden contraction case. -/
structure GoldenCase where
  caseId      : String
  subscripts  : String
  description : String
  operandSpecs : List (String × ShapeMap × Array Int)
  outAxes     : ShapeMap
  expr        : TensorExpr
  altExpr     : Option TensorExpr
  exactFlops  : Nat
  altFlops    : Option Nat

/-- Evaluate a `GoldenCase` directly through the kernel-verified `evalExpr`. -/
def evalGoldenCase (gc : GoldenCase) : List Int × Option (List Int) :=
  let store : TensorStore := fun tid env =>
    match gc.operandSpecs[tid]? with
    | none => 0
    | some (_, axes, arr) => arrayLookup arr axes env
  let primary := evalGrid store gc.expr gc.outAxes (fun _ => 0)
  let alt := gc.altExpr.map (fun e => evalGrid store e gc.outAxes (fun _ => 0))
  (primary, alt)

/-- The 12 canonical Cohort A contractions covering GEMM, 3-chain associativity,
    batched GEMM, MHA, bilinear, Frobenius, outer+contract, tensor-network star,
    non-multiple AVX-512F tails (K=120 and N=13), expand+permute, and BUG2 FP32 cancellation. -/
def canonicalGoldenCases : List GoldenCase :=
  -- Axis legend: 0=i, 1=j, 2=k, 3=l, 4=b, 5=h, 6=q, 7=d, 8=a, 9=c
  let c01 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 4⟩, ⟨1, 5⟩]
    let sB : ShapeMap := [⟨1, 5⟩, ⟨2, 3⟩]
    let e := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sB) [⟨1, 5⟩]
    { caseId := "C01", subscripts := "ij,jk->ik", description := "GEMM 4x5x3",
      operandSpecs := [("A", sA, mkDetArray 1 20), ("B", sB, mkDetArray 2 15)],
      outAxes := [⟨0, 4⟩, ⟨2, 3⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c02 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 4⟩, ⟨1, 6⟩]
    let sB : ShapeMap := [⟨1, 6⟩, ⟨2, 5⟩]
    let sC : ShapeMap := [⟨2, 5⟩, ⟨3, 2⟩]
    let eL := TensorExpr.contract (.contract (.leaf 0 sA) (.leaf 1 sB) [⟨1, 6⟩]) (.leaf 2 sC) [⟨2, 5⟩]
    let eR := TensorExpr.contract (.leaf 0 sA) (.contract (.leaf 1 sB) (.leaf 2 sC) [⟨2, 5⟩]) [⟨1, 6⟩]
    { caseId := "C02", subscripts := "ij,jk,kl->il", description := "3-chain EC1 associativity (320 -> 216 FLOPs)",
      operandSpecs := [("A", sA, mkDetArray 3 24), ("B", sB, mkDetArray 4 30), ("C", sC, mkDetArray 5 10)],
      outAxes := [⟨0, 4⟩, ⟨3, 2⟩], expr := eL, altExpr := some eR,
      exactFlops := exprFlopCost eL, altFlops := some (exprFlopCost eR) }
  let c03 : GoldenCase :=
    let sA : ShapeMap := [⟨4, 2⟩, ⟨0, 3⟩, ⟨1, 4⟩]
    let sB : ShapeMap := [⟨4, 2⟩, ⟨1, 4⟩, ⟨2, 3⟩]
    let e := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sB) [⟨1, 4⟩]
    { caseId := "C03", subscripts := "bij,bjk->bik", description := "Batched GEMM 2x3x4x3",
      operandSpecs := [("A", sA, mkDetArray 6 24), ("B", sB, mkDetArray 7 24)],
      outAxes := [⟨4, 2⟩, ⟨0, 3⟩, ⟨2, 3⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c04 : GoldenCase :=
    let sQ : ShapeMap := [⟨4, 2⟩, ⟨5, 2⟩, ⟨6, 3⟩, ⟨7, 4⟩]
    let sK : ShapeMap := [⟨4, 2⟩, ⟨5, 2⟩, ⟨2, 3⟩, ⟨7, 4⟩]
    let e := TensorExpr.contract (.leaf 0 sQ) (.leaf 1 sK) [⟨7, 4⟩]
    { caseId := "C04", subscripts := "bhqd,bhkd->bhqk", description := "Multi-head attention scores 2x2x3x4",
      operandSpecs := [("Q", sQ, mkDetArray 8 48), ("K", sK, mkDetArray 9 48)],
      outAxes := [⟨4, 2⟩, ⟨5, 2⟩, ⟨6, 3⟩, ⟨2, 3⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c05 : GoldenCase :=
    let sX : ShapeMap := [⟨0, 4⟩]
    let sM : ShapeMap := [⟨0, 4⟩, ⟨1, 5⟩]
    let sY : ShapeMap := [⟨1, 5⟩]
    let eL := TensorExpr.contract (.contract (.leaf 0 sX) (.leaf 1 sM) [⟨0, 4⟩]) (.leaf 2 sY) [⟨1, 5⟩]
    let eR := TensorExpr.contract (.leaf 0 sX) (.contract (.leaf 1 sM) (.leaf 2 sY) [⟨1, 5⟩]) [⟨0, 4⟩]
    { caseId := "C05", subscripts := "i,ij,j->", description := "Bilinear form 4x5",
      operandSpecs := [("x", sX, mkDetArray 10 4), ("M", sM, mkDetArray 11 20), ("y", sY, mkDetArray 12 5)],
      outAxes := [], expr := eL, altExpr := some eR,
      exactFlops := exprFlopCost eL, altFlops := some (exprFlopCost eR) }
  let c06 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 4⟩, ⟨1, 4⟩]
    let sB : ShapeMap := [⟨0, 4⟩, ⟨1, 4⟩]
    let e := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sB) [⟨0, 4⟩, ⟨1, 4⟩]
    { caseId := "C06", subscripts := "ij,ij->", description := "Frobenius inner product 4x4",
      operandSpecs := [("A", sA, mkDetArray 13 16), ("B", sB, mkDetArray 14 16)],
      outAxes := [], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c07 : GoldenCase :=
    let sU : ShapeMap := [⟨0, 3⟩]
    let sV : ShapeMap := [⟨1, 4⟩]
    let sW : ShapeMap := [⟨1, 4⟩, ⟨2, 2⟩]
    let eL := TensorExpr.contract (.contract (.leaf 0 sU) (.leaf 1 sV) []) (.leaf 2 sW) [⟨1, 4⟩]
    let eR := TensorExpr.contract (.leaf 0 sU) (.contract (.leaf 1 sV) (.leaf 2 sW) [⟨1, 4⟩]) []
    { caseId := "C07", subscripts := "i,j,jk->ik", description := "Outer product + contraction 3x4x2",
      operandSpecs := [("u", sU, mkDetArray 15 3), ("v", sV, mkDetArray 16 4), ("W", sW, mkDetArray 17 8)],
      outAxes := [⟨0, 3⟩, ⟨2, 2⟩], expr := eL, altExpr := some eR,
      exactFlops := exprFlopCost eL, altFlops := some (exprFlopCost eR) }
  let c08 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 3⟩, ⟨8, 2⟩]
    let sB : ShapeMap := [⟨0, 3⟩, ⟨4, 2⟩]
    let sC : ShapeMap := [⟨0, 3⟩, ⟨9, 2⟩]
    let e := TensorExpr.contract (.contract (.leaf 0 sA) (.leaf 1 sB) []) (.leaf 2 sC) [⟨0, 3⟩]
    { caseId := "C08", subscripts := "ia,ib,ic->abc", description := "3-way tensor-network star 3x2",
      operandSpecs := [("A", sA, mkDetArray 18 6), ("B", sB, mkDetArray 19 6), ("C", sC, mkDetArray 20 6)],
      outAxes := [⟨8, 2⟩, ⟨4, 2⟩, ⟨9, 2⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c09 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 3⟩, ⟨2, 120⟩]
    let sX : ShapeMap := [⟨2, 120⟩]
    let e := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sX) [⟨2, 120⟩]
    { caseId := "C09", subscripts := "ik,k->i", description := "AVX-512F non-multiple tail K=120 GEMV (7*16+8)",
      operandSpecs := [("A", sA, mkDetArray 21 360), ("x", sX, mkDetArray 22 120)],
      outAxes := [⟨0, 3⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c10 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 4⟩, ⟨2, 17⟩]
    let sB : ShapeMap := [⟨2, 17⟩, ⟨1, 13⟩]
    let e := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sB) [⟨2, 17⟩]
    { caseId := "C10", subscripts := "ik,kj->ij", description := "AVX-512F non-multiple tail K=17, N=13 GEMM",
      operandSpecs := [("A", sA, mkDetArray 23 68), ("B", sB, mkDetArray 24 221)],
      outAxes := [⟨0, 4⟩, ⟨1, 13⟩], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  let c11 : GoldenCase :=
    let sA : ShapeMap := [⟨0, 3⟩, ⟨1, 4⟩]
    let sB : ShapeMap := [⟨1, 4⟩, ⟨2, 3⟩]
    let e := TensorExpr.permute (.contract (.expand (.leaf 0 sA) ⟨2, 3⟩) (.leaf 1 sB) [⟨1, 4⟩]) [2, 0]
    let eSimp := TensorExpr.contract (.leaf 0 sA) (.leaf 1 sB) [⟨1, 4⟩]
    { caseId := "C11", subscripts := "ij,jk->ik", description := "Named expand + permute + contract invariance",
      operandSpecs := [("A", sA, mkDetArray 25 12), ("B", sB, mkDetArray 26 12)],
      outAxes := [⟨0, 3⟩, ⟨2, 3⟩], expr := e, altExpr := some eSimp,
      exactFlops := exprFlopCost e, altFlops := some (exprFlopCost eSimp) }
  let c12 : GoldenCase :=
    let sX : ShapeMap := [⟨0, 3⟩]
    let sY : ShapeMap := [⟨0, 3⟩]
    let arrX : Array Int := #[-16777216, 16777216, 1]
    let arrY : Array Int := #[1, 1, 1]
    let e := TensorExpr.contract (.leaf 0 sX) (.leaf 1 sY) [⟨0, 3⟩]
    { caseId := "C12", subscripts := "i,i->", description := "BUG2 FP32 cancellation (-2^24 + 2^24 + 1) rational envelope",
      operandSpecs := [("x", sX, arrX), ("y", sY, arrY)],
      outAxes := [], expr := e, altExpr := none,
      exactFlops := exprFlopCost e, altFlops := none }
  [c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c11, c12]

end EinsumCert
