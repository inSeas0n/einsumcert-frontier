import EinsumCert

/-!
# The Theorems of EinsumCert-Frontier, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Option`, `Prod`).
- Each theorem `example` restates all 28 audited headline theorems across the five core paper
  theorem families (`T1`–`T5`, covering `EC1`–`EC5`, `BUG1`–`BUG5`, `ATK-05`, `ATK-11`, and
  constructive non-vacuity inhabitation) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Quot.sound}` (`9` zero-axiom, `14` `[propext]`-only,
  `5` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open EinsumCert

namespace EinsumCert.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (a : AxisId) : ShapeMap.lookup [] a = none := rfl
example (ad : AxisDim) (rest : ShapeMap) (a : AxisId) :
    ShapeMap.lookup (ad :: rest) a =
      match Nat.beq ad.axis a with
      | true => some ad.dim
      | false => ShapeMap.lookup rest a := rfl

example (s : ShapeMap) (a : AxisId) : ShapeMap.hasAxis s a = (s.lookup a).isSome := rfl

example : ShapeMap.PositiveDims [] = True := rfl
example (ad : AxisDim) (rest : ShapeMap) :
    ShapeMap.PositiveDims (ad :: rest) = (ad.dim > 0 ∧ ShapeMap.PositiveDims rest) := rfl

example : ShapeMap.numel [] = 1 := rfl
example (ad : AxisDim) (rest : ShapeMap) :
    ShapeMap.numel (ad :: rest) = ad.dim * ShapeMap.numel rest := rfl

example (s1 s2 : ShapeMap) :
    ShapeMap.Consistent s1 s2 =
      (∀ a d1 d2, s1.lookup a = some d1 → s2.lookup a = some d2 → d1 = d2) := rfl

example (env : IndexEnv) (a : AxisId) (v : Nat) :
    envUpdate env a v = fun x =>
      match Nat.beq x a with
      | true => v
      | false => env x := rfl

example (f : Nat → Int) : sumFin 0 f = 0 := rfl
example (n : Nat) (f : Nat → Int) : sumFin (n + 1) f = sumFin n f + f n := rfl

example (f : IndexEnv → Int) (env : IndexEnv) : sumAxes [] f env = f env := rfl
example (ad : AxisDim) (rest : ShapeMap) (f : IndexEnv → Int) (env : IndexEnv) :
    sumAxes (ad :: rest) f env =
      sumFin ad.dim (fun v => sumAxes rest f (envUpdate env ad.axis v)) := rfl

example (a : AxisId) (f : IndexEnv → Int) :
    IndepOfAxis a f = (∀ env v, f (envUpdate env a v) = f env) := rfl

example (f : IndexEnv → Int) : IndepOfAxes [] f = True := rfl
example (ad : AxisDim) (rest : ShapeMap) (f : IndexEnv → Int) :
    IndepOfAxes (ad :: rest) f = (IndepOfAxis ad.axis f ∧ IndepOfAxes rest f) := rfl

example (a : AxisId) : AxisNotIn a [] = True := rfl
example (a : AxisId) (ad : AxisDim) (rest : ShapeMap) :
    AxisNotIn a (ad :: rest) = (a ≠ ad.axis ∧ AxisNotIn a rest) := rfl

example (s2 : ShapeMap) : AxesDisjoint [] s2 = True := rfl
example (ad : AxisDim) (rest s2 : ShapeMap) :
    AxesDisjoint (ad :: rest) s2 = (AxisNotIn ad.axis s2 ∧ AxesDisjoint rest s2) := rfl

example (store : TensorStore) (tid : Nat) (s : ShapeMap) (env : IndexEnv) :
    evalExpr store (.leaf tid s) env = store tid env := rfl
example (store : TensorStore) (e1 e2 : TensorExpr) (cAxes : ShapeMap) (env : IndexEnv) :
    evalExpr store (.contract e1 e2 cAxes) env =
      sumAxes cAxes (fun e => evalExpr store e1 e * evalExpr store e2 e) env := rfl
example (store : TensorStore) (inner : TensorExpr) (ad : AxisDim) (env : IndexEnv) :
    evalExpr store (.expand inner ad) env = evalExpr store inner env := rfl
example (store : TensorStore) (inner : TensorExpr) (p : List AxisId) (env : IndexEnv) :
    evalExpr store (.permute inner p) env = evalExpr store inner env := rfl

example (s1 s2 : ShapeMap) :
    ShapeMap.union s1 s2 = s1 ++ s2.filter (fun ad => !s1.hasAxis ad.axis) := rfl
example (s c : ShapeMap) :
    ShapeMap.removeAxes s c = s.filter (fun ad => !c.hasAxis ad.axis) := rfl
example (outShape cAxes : ShapeMap) :
    contractionFlops outShape cAxes = 2 * outShape.numel * cAxes.numel := rfl
example (tid : Nat) (s : ShapeMap) : exprFlopCost (.leaf tid s) = 0 := rfl
example (l r : TensorExpr) (c : ShapeMap) :
    exprFlopCost (.contract l r c) =
      exprFlopCost l + exprFlopCost r +
        contractionFlops ((ShapeMap.union (exprShape l) (exprShape r)).removeAxes c) c := rfl

example (a b : Nat) : ceilDiv a b = (a + b - 1) / b := rfl

example (L : TiledLayout) (i j : Nat) :
    L.addr i j =
      (i / L.tileR) * L.strideRow +
      (j / L.tileC) * L.strideCol +
      (i % L.tileR) * L.tileC +
      (j % L.tileC) := rfl

example (L : TiledLayout) :
    L.maxAddr =
      ((L.rows - 1) / L.tileR) * L.strideRow +
      ((L.cols - 1) / L.tileC) * L.strideCol +
      (L.tileR - 1) * L.tileC +
      (L.tileC - 1) := rfl

example (L : TiledLayout) :
    L.Valid =
      (L.tileR > 0 ∧
       L.tileC > 0 ∧
       L.strideCol ≥ L.tileR * L.tileC ∧
       L.strideRow ≥ ceilDiv L.cols L.tileC * L.strideCol ∧
       (L.rows = 0 ∨ L.cols = 0 ∨ L.maxAddr < L.bufLen)) := rfl

example : BitWord.bxor .nil .nil = .nil := rfl
example {b : Nat} (x y : Bool) (xs ys : BitWord b) :
    BitWord.bxor (.cons x xs) (.cons y ys) = .cons (xor x y) (BitWord.bxor xs ys) := rfl
example : BitWord.toNat .nil = 0 := rfl
example {b : Nat} (bit : Bool) (rest : BitWord b) :
    BitWord.toNat (.cons bit rest) = (if bit then 1 else 0) + 2 * BitWord.toNat rest := rfl
example (n : Nat) : BitWord.ofNat 0 n = .nil := rfl
example (b n : Nat) :
    BitWord.ofNat (b + 1) n = .cons (n % 2 == 1) (BitWord.ofNat b (n / 2)) := rfl
example {b : Nat} (r c : BitWord b) : xorSwizzle r c = (r, BitWord.bxor c r) := rfl

example (K : Nat) (a : Nat → Int) (idx : Nat) :
    maskedLane K a idx = if idx < K then a idx else 0 := rfl

example : ExactRat.zero = ⟨0, 1, by decide⟩ := rfl
example : ExactRat.one = ⟨1, 1, by decide⟩ := rfl
example (n : Int) : ExactRat.ofInt n = ⟨n, 1, by decide⟩ := rfl
example (a b : ExactRat) :
    ExactRat.le a b = (a.num * (b.den : Int) ≤ b.num * (a.den : Int)) := rfl
example (a b : ExactRat) :
    ExactRat.lt a b = (a.num * (b.den : Int) < b.num * (a.den : Int)) := rfl
example (a b : ExactRat) :
    ExactRat.equiv a b = (a.num * (b.den : Int) = b.num * (a.den : Int)) := rfl
example (a b : ExactRat) :
    a.add b = ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩ := rfl
example (a : ExactRat) : a.neg = ⟨-a.num, a.den, a.den_pos⟩ := rfl
example (a b : ExactRat) : a.sub b = a.add b.neg := rfl
example (a : ExactRat) : a.abs = ⟨Int.ofNat a.num.natAbs, a.den, a.den_pos⟩ := rfl

example (S : TileStageSchedule) :
    S.WF1 = (S.blockThreads > 0 ∧ S.blockThreads ≤ 1024 ∧ S.blockThreads % 32 = 0 ∧ S.numTiles > 0) := rfl
example (S : TileStageSchedule) :
    S.WF2 = (S.sharedBytes ≤ S.maxSharedBytes) := rfl
example (S : TileStageSchedule) :
    S.WF3 = (S.divergentReturnBeforeSync = false) := rfl
example (S : TileStageSchedule) :
    S.WF4 = (∀ k, k < S.numTiles → S.tLoad k < S.tBarrierRAW k ∧ S.tBarrierRAW k < S.tCompute k) := rfl
example (S : TileStageSchedule) :
    S.WF5 = (∀ k, k + 1 < S.numTiles → S.tCompute k < S.tBarrierWAR k ∧ S.tBarrierWAR k < S.tLoad (k + 1)) := rfl
example (S : TileStageSchedule) :
    S.WellFormed = (S.WF1 ∧ S.WF2 ∧ S.WF3 ∧ S.WF4 ∧ S.WF5) := rfl

example (numTiles sharedBytes : Nat) :
    canonicalSm89Schedule numTiles sharedBytes =
      { tLoad := fun k => 4 * k,
        tBarrierRAW := fun k => 4 * k + 1,
        tCompute := fun k => 4 * k + 2,
        tBarrierWAR := fun k => 4 * k + 3,
        numTiles := numTiles,
        sharedBytes := sharedBytes,
        maxSharedBytes := 49152,
        blockThreads := 128,
        divergentReturnBeforeSync := false } := rfl

/-! ## Theorem Family T1: Named-Tensor IR & Exact Multilinear Denotational Semantics (`EC1`) -/

example : ∀ s : ShapeMap, s.PositiveDims → s.numel > 0 :=
  ShapeMap.numel_pos

example (store : TensorStore) (e1 e2 : TensorExpr) (cAxes : ShapeMap) (env : IndexEnv) :
    evalExpr store (.contract e1 e2 cAxes) env =
    evalExpr store (.contract e2 e1 cAxes) env :=
  contract_comm store e1 e2 cAxes env

example (store : TensorStore) (e1 e2 e3 : TensorExpr)
    (c1 c2 : ShapeMap) (env : IndexEnv)
    (hdisj : AxesDisjoint c2 c1)
    (h1 : IndepOfAxes c2 (evalExpr store e1))
    (h3 : IndepOfAxes c1 (evalExpr store e3)) :
    evalExpr store (.contract (.contract e1 e2 c1) e3 c2) env =
    evalExpr store (.contract e1 (.contract e2 e3 c2) c1) env :=
  contract_assoc store e1 e2 e3 c1 c2 env hdisj h1 h3

example (store : TensorStore) (e1 e2 : TensorExpr)
    (ad : AxisDim) (cAxes : ShapeMap) (env : IndexEnv) :
    evalExpr store (.contract (.expand e1 ad) e2 cAxes) env =
    evalExpr store (.expand (.contract e1 e2 cAxes) ad) env :=
  expand_contract_comm store e1 e2 ad cAxes env

example (store : TensorStore) (e : TensorExpr) (p : List AxisId) (env : IndexEnv) :
    evalExpr store (.permute e p) env = evalExpr store e env :=
  permute_preserves_eval store e p env

/-! ## Theorem Family T2: Witnessed E-Graph Rewrite Soundness, Cost Accounting & `BUG1` Refutation -/

example {store : TensorStore} {step : RewriteStep} {src dst : TensorExpr}
    (hv : ValidStep store step src dst) :
    ∀ env, evalExpr store src env = evalExpr store dst env :=
  validStep_sound hv

example {store : TensorStore} {src dst : TensorExpr} {steps : List RewriteStep}
    (ht : ValidTrace store src dst steps) :
    ∀ env, evalExpr store src env = evalExpr store dst env :=
  trace_preserves_denotation ht

example (outShape cAxes : ShapeMap)
    (ho : outShape.PositiveDims) (hc : cAxes.PositiveDims) :
    contractionFlops outShape cAxes > 0 :=
  contractionFlops_pos outShape cAxes ho hc

example {store : TensorStore} {src dst : TensorExpr} {steps : List RewriteStep}
    (ht : ValidTrace store src dst steps)
    (hcost : exprFlopCost dst ≤ exprFlopCost src) :
    ∀ env, evalExpr store dst env = evalExpr store src env :=
  costImprovement_preserves_semantics ht hcost

example :
    ∃ (x y : Nat → Int),
      sumFin 2 (fun i => x i * y i) ≠ sumFin 2 x * sumFin 2 y :=
  bug1_hadamard_factorization_unsound

example (d : Nat) (v : Int) (hd : d ≥ 2) (hv : v ≠ 0) :
    (d : Int) * v ≠ v :=
  expand_collapse_unsound d v hd hv

/-! ## Theorem Family T3: Tiled Layouts, XOR Bank-Swizzle Bijections & Masked AVX-512F Tails (`EC3a`/`EC3b`/`EC4`, `BUG3`/`BUG4`) -/

example (L : TiledLayout) (hv : L.Valid)
    {i1 j1 i2 j2 : Nat}
    (hi1 : i1 < L.rows) (hj1 : j1 < L.cols)
    (hi2 : i2 < L.rows) (hj2 : j2 < L.cols)
    (heq : L.addr i1 j1 = L.addr i2 j2) :
    i1 = i2 ∧ j1 = j2 :=
  tiledLayout_injective L hv hi1 hj1 hi2 hj2 heq

example (L : TiledLayout) (hv : L.Valid)
    {i j : Nat} (hi : i < L.rows) (hj : j < L.cols) :
    L.addr i j < L.bufLen :=
  tiledLayout_inBounds L hv hi hj

example :
    let badL : TiledLayout :=
      { rows := 8, cols := 8, tileR := 4, tileC := 4,
        strideRow := 24, strideCol := 12, bufLen := 64 }
    badL.addr 3 4 = badL.addr 4 0 ∧ (3, 4) ≠ (4, 0) :=
  bug3_stride_overlap_witness

example {b : Nat} (r c : BitWord b) :
    let p := xorSwizzle r c
    xorSwizzle p.1 p.2 = (r, c) :=
  xorSwizzle_involutive r c

example {b : Nat} {c r1 r2 : BitWord b} (hneq : r1 ≠ r2) :
    (xorSwizzle r1 c).2 ≠ (xorSwizzle r2 c).2 :=
  xorSwizzle_bank_distinct hneq

example :
    ((BitWord.bxor (BitWord.ofNat 2 2) (BitWord.ofNat 2 1)).toNat) % 3 =
    ((BitWord.bxor (BitWord.ofNat 2 0) (BitWord.ofNat 2 0)).toNat) % 3 ∧
    2 < 3 ∧ 1 < 3 ∧ (2, 1) ≠ (0, 0) :=
  non_pow2_xor_swizzle_collision

example (K W : Nat) (hw : W > 0) (a b : Nat → Int) :
    sumFin (ceilDiv K W)
      (fun blk => sumFin W (fun lane =>
        maskedLane K a (blk * W + lane) * maskedLane K b (blk * W + lane))) =
    sumFin K (fun k => a k * b k) :=
  avx512_masked_dot_exact K W hw a b

example (K : Nat) (a b : Nat → Int) (hg : a K = 1) (hw : b K = 1) :
    sumFin (K + 1) (fun k => a k * b k) ≠ sumFin K (fun k => a k * b k) :=
  bug4_unmasked_tail_corrupts K a b hg hw

/-! ## Theorem Family T4: `RelTaylor-FP` Reassociation Envelopes & Static `sm_89` `KernelGuard` `WF1`–`WF5` DRF (`EC2`/`EC5`, `BUG2`/`BUG5`) -/

example (v eRef eOpt epsRef epsOpt : ExactRat)
    (href : ExactRat.le (eRef.sub v).abs epsRef)
    (hopt : ExactRat.le (eOpt.sub v).abs epsOpt) :
    ExactRat.le (eOpt.sub eRef).abs (epsRef.add epsOpt) :=
  reassociation_triangle_envelope v eRef eOpt epsRef epsOpt href hopt

example (v eRef eOpt epsRef epsOpt tol : ExactRat)
    (href : ExactRat.le (eRef.sub v).abs epsRef)
    (hopt : ExactRat.le (eOpt.sub v).abs epsOpt)
    (hbadge : ExactRat.le (epsRef.add epsOpt) tol) :
    ExactRat.le (eOpt.sub eRef).abs tol :=
  reltaylor_envelope_badge_sound v eRef eOpt epsRef epsOpt tol href hopt hbadge

example :
    let eRef : ExactRat := ExactRat.ofInt 1
    let eOpt : ExactRat := ExactRat.ofInt 0
    ExactRat.lt ExactRat.zero (eOpt.sub eRef).abs ∧
    ExactRat.equiv (eOpt.sub eRef).abs ExactRat.one :=
  bug2_fp32_cancellation_witness

example (S : TileStageSchedule) (hwf : S.WellFormed) :
    ∀ k, k + 1 < S.numTiles →
      S.tLoad k < S.tCompute k ∧
      S.tCompute k < S.tLoad (k + 1) ∧
      S.tLoad k < S.tLoad (k + 1) :=
  wf_implies_full_pipeline_drf S hwf

example (numTiles sharedBytes : Nat)
    (htiles : numTiles > 0) (hsmem : sharedBytes ≤ 49152) :
    (canonicalSm89Schedule numTiles sharedBytes).WellFormed :=
  canonicalSm89Schedule_wf numTiles sharedBytes htiles hsmem

example :
    let badS : TileStageSchedule :=
      { tLoad := fun k => if k == 0 then 0 else 1,
        tBarrierRAW := fun _ => 1,
        tCompute := fun _ => 1,
        tBarrierWAR := fun _ => 1,
        numTiles := 2,
        sharedBytes := 8192,
        maxSharedBytes := 49152,
        blockThreads := 128,
        divergentReturnBeforeSync := false }
    badS.tLoad 1 ≤ badS.tCompute 0 ∧ ¬ badS.WF5 :=
  bug5_missing_war_barrier_race

/-! ## Theorem Family T5: Constructive Non-Vacuity Inhabitation Witnesses -/

example :
    ValidTrace chainWitnessStore chainLeft chainRight [.assocL2R] ∧
    exprFlopCost chainRight = 216 ∧
    exprFlopCost chainLeft = 320 ∧
    exprFlopCost chainRight < exprFlopCost chainLeft :=
  witness_egraph_trace_cost_drop

example (a b : Nat → Int) :
    ceilDiv 120 16 = 8 ∧
    sumFin 8 (fun blk => sumFin 16 (fun lane =>
      maskedLane 120 a (blk * 16 + lane) * maskedLane 120 b (blk * 16 + lane))) =
    sumFin 120 (fun k => a k * b k) :=
  witness_avx512_k120_tail a b

example :
    let S := canonicalSm89Schedule 4 8192
    S.WellFormed ∧
    S.tLoad 0 < S.tCompute 0 ∧
    S.tCompute 0 < S.tLoad 1 ∧
    S.tLoad 0 < S.tLoad 1 :=
  witness_kernelguard_sm89

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`, `0 sorryAx`) -/

/-- info: 'EinsumCert.ShapeMap.numel_pos' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.ShapeMap.numel_pos

/-- info: 'EinsumCert.contract_comm' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.contract_comm

/-- info: 'EinsumCert.contract_assoc' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.contract_assoc

/-- info: 'EinsumCert.expand_contract_comm' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.expand_contract_comm

/-- info: 'EinsumCert.permute_preserves_eval' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.permute_preserves_eval

/-- info: 'EinsumCert.validStep_sound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.validStep_sound

/-- info: 'EinsumCert.trace_preserves_denotation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.trace_preserves_denotation

/-- info: 'EinsumCert.contractionFlops_pos' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.contractionFlops_pos

/-- info: 'EinsumCert.costImprovement_preserves_semantics' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.costImprovement_preserves_semantics

/-- info: 'EinsumCert.bug1_hadamard_factorization_unsound' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.bug1_hadamard_factorization_unsound

/-- info: 'EinsumCert.expand_collapse_unsound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.expand_collapse_unsound

/-- info: 'EinsumCert.tiledLayout_injective' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.tiledLayout_injective

/-- info: 'EinsumCert.tiledLayout_inBounds' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.tiledLayout_inBounds

/-- info: 'EinsumCert.bug3_stride_overlap_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.bug3_stride_overlap_witness

/-- info: 'EinsumCert.xorSwizzle_involutive' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.xorSwizzle_involutive

/-- info: 'EinsumCert.xorSwizzle_bank_distinct' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.xorSwizzle_bank_distinct

/-- info: 'EinsumCert.non_pow2_xor_swizzle_collision' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.non_pow2_xor_swizzle_collision

/-- info: 'EinsumCert.avx512_masked_dot_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.avx512_masked_dot_exact

/-- info: 'EinsumCert.bug4_unmasked_tail_corrupts' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.bug4_unmasked_tail_corrupts

/-- info: 'EinsumCert.reassociation_triangle_envelope' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.reassociation_triangle_envelope

/-- info: 'EinsumCert.reltaylor_envelope_badge_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.reltaylor_envelope_badge_sound

/-- info: 'EinsumCert.bug2_fp32_cancellation_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.bug2_fp32_cancellation_witness

/-- info: 'EinsumCert.wf_implies_full_pipeline_drf' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.wf_implies_full_pipeline_drf

/-- info: 'EinsumCert.canonicalSm89Schedule_wf' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.canonicalSm89Schedule_wf

/-- info: 'EinsumCert.bug5_missing_war_barrier_race' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.bug5_missing_war_barrier_race

/-- info: 'EinsumCert.witness_egraph_trace_cost_drop' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.witness_egraph_trace_cost_drop

/-- info: 'EinsumCert.witness_avx512_k120_tail' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.witness_avx512_k120_tail

/-- info: 'EinsumCert.witness_kernelguard_sm89' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms EinsumCert.witness_kernelguard_sm89

end EinsumCert.Challenge
