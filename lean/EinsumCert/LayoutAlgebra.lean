/-
EinsumCert v1.0.0 — Module 3: Hierarchical Tiled Layout Algebra, XOR Bank-Swizzle & AVX-512 Masked Tails
License: CC0-1.0 (proofs & formal definitions)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Formalizes constraint-based hierarchical tiled layouts (`Arknife`/`Teal`),
power-of-2 shared-memory XOR bank-swizzle bijections over constructive
fixed-width bit-words (`BitWord b`), BUG3 stride-overlap aliasing witness,
and AVX-512 masked non-multiple tail zero-padding exactness (`EC4` closing `BUG4`).
Pure-Init Lean 4.37.0, 100% constructive, ZERO Classical.choice.
-/

import EinsumCert.NamedTensorIR

namespace EinsumCert

/-- Ceiling integer division `⌈a / b⌉` for `b > 0`. -/
def ceilDiv (a b : Nat) : Nat :=
  (a + b - 1) / b

theorem div_lt_ceilDiv {j cols b : Nat} (hb : b > 0) (hj : j < cols) :
    j / b < ceilDiv cols b := by
  unfold ceilDiv
  have h1 : j + 1 ≤ cols := hj
  have h2 : j + 1 + b ≤ cols + b := Nat.add_le_add_right h1 b
  have h3 : j + b ≤ cols + b - 1 := by
    have hsub := Nat.sub_le_sub_right h2 1
    have hl : j + 1 + b - 1 = j + b := by
      rw [Nat.add_right_comm, Nat.add_sub_cancel]
    rw [hl] at hsub
    exact hsub
  have h4 : (j + b) / b ≤ (cols + b - 1) / b := Nat.div_le_div_right h3
  rw [Nat.add_div_right j hb] at h4
  exact h4

theorem mul_ceilDiv_ge {k w : Nat} (hw : w > 0) :
    k ≤ ceilDiv k w * w := by
  unfold ceilDiv
  have hmod := Nat.div_add_mod (k + w - 1) w
  have hlt : (k + w - 1) % w < w := Nat.mod_lt _ hw
  have hle_mod : (k + w - 1) % w ≤ w - 1 := Nat.le_sub_one_of_lt hlt
  have hsum : w * ((k + w - 1) / w) + (k + w - 1) % w ≤
              w * ((k + w - 1) / w) + (w - 1) :=
    Nat.add_le_add_left hle_mod _
  rw [hmod] at hsum
  have hkw : k + w - 1 = k + (w - 1) := Nat.add_sub_assoc hw k
  rw [hkw] at hsum
  have hcancel : k ≤ w * ((k + (w - 1)) / w) := Nat.le_of_add_le_add_right hsum
  rw [← hkw, Nat.mul_comm] at hcancel
  exact hcancel

/-- Unique Euclidean quotient-remainder decomposition for `Nat` (constructive, 0 Classical.choice). -/
theorem nat_decomp_unique {B q1 r1 q2 r2 : Nat}
    (hr1 : r1 < B) (hr2 : r2 < B)
    (heq : q1 * B + r1 = q2 * B + r2) :
    q1 = q2 ∧ r1 = r2 := by
  if hlt : q1 < q2 then
    have hmul : (q1 + 1) * B ≤ q2 * B := Nat.mul_le_mul_right B hlt
    rw [Nat.add_mul, Nat.one_mul] at hmul
    have h1 : q1 * B + r1 < q1 * B + B := Nat.add_lt_add_left hr1 (q1 * B)
    have h2 : q1 * B + r1 < q2 * B := Nat.lt_of_lt_of_le h1 hmul
    have h3 : q2 * B ≤ q2 * B + r2 := Nat.le_add_right _ _
    have h4 : q1 * B + r1 < q2 * B + r2 := Nat.lt_of_lt_of_le h2 h3
    rw [heq] at h4
    exact absurd h4 (Nat.lt_irrefl _)
  else
    if hgt : q2 < q1 then
      have hmul : (q2 + 1) * B ≤ q1 * B := Nat.mul_le_mul_right B hgt
      rw [Nat.add_mul, Nat.one_mul] at hmul
      have h1 : q2 * B + r2 < q2 * B + B := Nat.add_lt_add_left hr2 (q2 * B)
      have h2 : q2 * B + r2 < q1 * B := Nat.lt_of_lt_of_le h1 hmul
      have h3 : q1 * B ≤ q1 * B + r1 := Nat.le_add_right _ _
      have h4 : q2 * B + r2 < q1 * B + r1 := Nat.lt_of_lt_of_le h2 h3
      rw [heq] at h4
      exact absurd h4 (Nat.lt_irrefl _)
    else
      have hq : q1 = q2 := Nat.le_antisymm (Nat.not_lt.mp hgt) (Nat.not_lt.mp hlt)
      subst hq
      exact ⟨rfl, Nat.add_left_cancel heq⟩

/-- Hierarchical 2D tiled memory layout descriptor. -/
structure TiledLayout where
  rows      : Nat  -- M
  cols      : Nat  -- N
  tileR     : Nat  -- T_i
  tileC     : Nat  -- T_j
  strideRow : Nat  -- S_0
  strideCol : Nat  -- S_1
  bufLen    : Nat
  deriving Repr, DecidableEq

/-- Physical linear address of logical coordinate `(i, j)` under tiled layout `L`. -/
def TiledLayout.addr (L : TiledLayout) (i j : Nat) : Nat :=
  (i / L.tileR) * L.strideRow +
  (j / L.tileC) * L.strideCol +
  (i % L.tileR) * L.tileC +
  (j % L.tileC)

/-- Maximum valid tile address when `rows > 0` and `cols > 0`. -/
def TiledLayout.maxAddr (L : TiledLayout) : Nat :=
  ((L.rows - 1) / L.tileR) * L.strideRow +
  ((L.cols - 1) / L.tileC) * L.strideCol +
  (L.tileR - 1) * L.tileC +
  (L.tileC - 1)

/-- Certified alias-free and in-bounds layout constraints (`Arknife`/`Teal`). -/
def TiledLayout.Valid (L : TiledLayout) : Prop :=
  L.tileR > 0 ∧
  L.tileC > 0 ∧
  L.strideCol ≥ L.tileR * L.tileC ∧
  L.strideRow ≥ ceilDiv L.cols L.tileC * L.strideCol ∧
  (L.rows = 0 ∨ L.cols = 0 ∨ L.maxAddr < L.bufLen)

/-- Theorem 14 (Intra-Tile Coordinate Injectivity). -/
theorem tiledLayout_inner_injective {tileC r1 c1 r2 c2 : Nat}
    (hc1 : c1 < tileC) (hc2 : c2 < tileC)
    (heq : r1 * tileC + c1 = r2 * tileC + c2) :
    r1 = r2 ∧ c1 = c2 :=
  nat_decomp_unique hc1 hc2 heq

theorem tile_inner_lt {tileR tileC r c : Nat}
    (hr : r < tileR) (hc : c < tileC) :
    r * tileC + c < tileR * tileC := by
  have hmul : (r + 1) * tileC ≤ tileR * tileC := Nat.mul_le_mul_right tileC hr
  rw [Nat.add_mul, Nat.one_mul] at hmul
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hc (r * tileC)) hmul

/-- Theorem 15 (Hierarchical Tiled Layout Strict Injectivity — EC3a). -/
theorem tiledLayout_injective (L : TiledLayout) (hv : L.Valid)
    {i1 j1 i2 j2 : Nat}
    (_hi1 : i1 < L.rows) (hj1 : j1 < L.cols)
    (_hi2 : i2 < L.rows) (hj2 : j2 < L.cols)
    (heq : L.addr i1 j1 = L.addr i2 j2) :
    i1 = i2 ∧ j1 = j2 := by
  rcases hv with ⟨htR, htC, hS1, hS0, _⟩
  have hir1 : i1 % L.tileR < L.tileR := Nat.mod_lt i1 htR
  have hic1 : j1 % L.tileC < L.tileC := Nat.mod_lt j1 htC
  have hir2 : i2 % L.tileR < L.tileR := Nat.mod_lt i2 htR
  have hic2 : j2 % L.tileC < L.tileC := Nat.mod_lt j2 htC
  have hinner1 : (i1 % L.tileR) * L.tileC + j1 % L.tileC < L.strideCol :=
    Nat.lt_of_lt_of_le (tile_inner_lt hir1 hic1) hS1
  have hinner2 : (i2 % L.tileR) * L.tileC + j2 % L.tileC < L.strideCol :=
    Nat.lt_of_lt_of_le (tile_inner_lt hir2 hic2) hS1
  have htc1 : j1 / L.tileC < ceilDiv L.cols L.tileC := div_lt_ceilDiv htC hj1
  have htc2 : j2 / L.tileC < ceilDiv L.cols L.tileC := div_lt_ceilDiv htC hj2
  have hcol1 :
      (j1 / L.tileC) * L.strideCol + ((i1 % L.tileR) * L.tileC + j1 % L.tileC) < L.strideRow := by
    have hmul : (j1 / L.tileC + 1) * L.strideCol ≤ ceilDiv L.cols L.tileC * L.strideCol :=
      Nat.mul_le_mul_right L.strideCol htc1
    rw [Nat.add_mul, Nat.one_mul] at hmul
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hinner1 _) (Nat.le_trans hmul hS0)
  have hcol2 :
      (j2 / L.tileC) * L.strideCol + ((i2 % L.tileR) * L.tileC + j2 % L.tileC) < L.strideRow := by
    have hmul : (j2 / L.tileC + 1) * L.strideCol ≤ ceilDiv L.cols L.tileC * L.strideCol :=
      Nat.mul_le_mul_right L.strideCol htc2
    rw [Nat.add_mul, Nat.one_mul] at hmul
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hinner2 _) (Nat.le_trans hmul hS0)
  have heq' :
      (i1 / L.tileR) * L.strideRow +
        ((j1 / L.tileC) * L.strideCol + ((i1 % L.tileR) * L.tileC + j1 % L.tileC)) =
      (i2 / L.tileR) * L.strideRow +
        ((j2 / L.tileC) * L.strideCol + ((i2 % L.tileR) * L.tileC + j2 % L.tileC)) := by
    unfold TiledLayout.addr at heq
    rw [← Nat.add_assoc, ← Nat.add_assoc, ← Nat.add_assoc, ← Nat.add_assoc]
    rw [Nat.add_assoc ((i1 / L.tileR) * L.strideRow + (j1 / L.tileC) * L.strideCol),
        Nat.add_assoc ((i2 / L.tileR) * L.strideRow + (j2 / L.tileC) * L.strideCol)] at heq ⊢
    exact heq
  have ⟨htr, hcolEq⟩ := nat_decomp_unique hcol1 hcol2 heq'
  have ⟨htc, hinnerEq⟩ := nat_decomp_unique hinner1 hinner2 hcolEq
  have ⟨hir, hic⟩ := tiledLayout_inner_injective hic1 hic2 hinnerEq
  have hi : i1 = i2 := by
    have h1 := Nat.div_add_mod i1 L.tileR
    have h2 := Nat.div_add_mod i2 L.tileR
    rw [htr, hir] at h1
    exact h1.symm.trans h2
  have hj : j1 = j2 := by
    have h1 := Nat.div_add_mod j1 L.tileC
    have h2 := Nat.div_add_mod j2 L.tileC
    rw [htc, hic] at h1
    exact h1.symm.trans h2
  exact ⟨hi, hj⟩

/-- Theorem 16 (Hierarchical Tiled Layout In-Bounds Safety). -/
theorem tiledLayout_inBounds (L : TiledLayout) (hv : L.Valid)
    {i j : Nat} (hi : i < L.rows) (hj : j < L.cols) :
    L.addr i j < L.bufLen := by
  rcases hv with ⟨htR, htC, _, _, hbound⟩
  have hmax : L.maxAddr < L.bufLen := by
    rcases hbound with hr0 | hc0 | hlt
    · rw [hr0] at hi; exact absurd hi (Nat.not_lt_zero _)
    · rw [hc0] at hj; exact absurd hj (Nat.not_lt_zero _)
    · exact hlt
  have htr : i / L.tileR ≤ (L.rows - 1) / L.tileR :=
    Nat.div_le_div_right (Nat.le_sub_one_of_lt hi)
  have htc : j / L.tileC ≤ (L.cols - 1) / L.tileC :=
    Nat.div_le_div_right (Nat.le_sub_one_of_lt hj)
  have hir : i % L.tileR ≤ L.tileR - 1 := Nat.le_sub_one_of_lt (Nat.mod_lt i htR)
  have hic : j % L.tileC ≤ L.tileC - 1 := Nat.le_sub_one_of_lt (Nat.mod_lt j htC)
  have hm1 : (i / L.tileR) * L.strideRow ≤ ((L.rows - 1) / L.tileR) * L.strideRow :=
    Nat.mul_le_mul_right L.strideRow htr
  have hm2 : (j / L.tileC) * L.strideCol ≤ ((L.cols - 1) / L.tileC) * L.strideCol :=
    Nat.mul_le_mul_right L.strideCol htc
  have hm3 : (i % L.tileR) * L.tileC ≤ (L.tileR - 1) * L.tileC :=
    Nat.mul_le_mul_right L.tileC hir
  have hle12 := Nat.add_le_add hm1 hm2
  have hle123 := Nat.add_le_add hle12 hm3
  have hleAll : L.addr i j ≤ L.maxAddr := Nat.add_le_add hle123 hic
  exact Nat.lt_of_le_of_lt hleAll hmax

/-- Theorem 17 (BUG3 Constructive Witness: Under-Sized Stride Aliasing).
    With `tileR=4, tileC=4, strideCol=12 < 16, strideRow=24`, distinct coordinates
    `(3, 4)` and `(4, 0)` collide at physical offset `24`. -/
theorem bug3_stride_overlap_witness :
    let badL : TiledLayout :=
      { rows := 8, cols := 8, tileR := 4, tileC := 4,
        strideRow := 24, strideCol := 12, bufLen := 64 }
    badL.addr 3 4 = badL.addr 4 0 ∧ (3, 4) ≠ (4, 0) := by
  decide

/-! ### Constructive Fixed-Width Bit-Word XOR Bank-Swizzle Bijection (`EC3b`) -/

/-- Pure inductive `b`-bit word (LSB-first) for 0-axiom XOR swizzle proofs. -/
inductive BitWord : Nat → Type where
  | nil : BitWord 0
  | cons : Bool → BitWord n → BitWord (n + 1)
  deriving Repr, DecidableEq

/-- Bitwise XOR on `BitWord b`. -/
def BitWord.bxor : {b : Nat} → BitWord b → BitWord b → BitWord b
  | 0, .nil, .nil => .nil
  | _ + 1, .cons x xs, .cons y ys => .cons (xor x y) (BitWord.bxor xs ys)

/-- Convert a `BitWord b` to `Nat` in `[0, 2^b)`. -/
def BitWord.toNat : {b : Nat} → BitWord b → Nat
  | 0, .nil => 0
  | _ + 1, .cons bit rest => (if bit then 1 else 0) + 2 * BitWord.toNat rest

/-- Construct a `BitWord b` from the low `b` bits of a `Nat`. -/
def BitWord.ofNat : (b : Nat) → Nat → BitWord b
  | 0, _ => .nil
  | b + 1, n => .cons (n % 2 == 1) (BitWord.ofNat b (n / 2))

theorem BitWord.bxor_assoc :
    ∀ {b : Nat} (x y z : BitWord b),
      BitWord.bxor (BitWord.bxor x y) z = BitWord.bxor x (BitWord.bxor y z)
  | 0, .nil, .nil, .nil => rfl
  | _ + 1, .cons x xs, .cons y ys, .cons z zs => by
      simp only [BitWord.bxor, Bool.xor_assoc, BitWord.bxor_assoc xs ys zs]

theorem BitWord.bxor_self :
    ∀ {b : Nat} (x : BitWord b),
      BitWord.bxor x x = BitWord.ofNat b 0
  | 0, .nil => rfl
  | _ + 1, .cons x xs => by
      simp only [BitWord.bxor, BitWord.ofNat, Bool.xor_self]
      have h0 : (0 % 2 == 1) = false := rfl
      have hd : 0 / 2 = 0 := rfl
      rw [h0, hd, BitWord.bxor_self xs]

theorem BitWord.bxor_zero_right :
    ∀ {b : Nat} (x : BitWord b),
      BitWord.bxor x (BitWord.ofNat b 0) = x
  | 0, .nil => rfl
  | _ + 1, .cons x xs => by
      simp only [BitWord.bxor, BitWord.ofNat]
      have h0 : (0 % 2 == 1) = false := rfl
      have hd : 0 / 2 = 0 := rfl
      rw [h0, hd, Bool.xor_false, BitWord.bxor_zero_right xs]

theorem BitWord.bxor_zero_left :
    ∀ {b : Nat} (x : BitWord b),
      BitWord.bxor (BitWord.ofNat b 0) x = x
  | 0, .nil => rfl
  | _ + 1, .cons x xs => by
      simp only [BitWord.bxor, BitWord.ofNat]
      have h0 : (0 % 2 == 1) = false := rfl
      have hd : 0 / 2 = 0 := rfl
      rw [h0, hd, Bool.false_xor, BitWord.bxor_zero_left xs]

/-- Power-of-2 shared-memory XOR bank-swizzle `Ψ(r, c) = (r, c ⊕ r)` on `BitWord b`. -/
def xorSwizzle {b : Nat} (r c : BitWord b) : BitWord b × BitWord b :=
  (r, BitWord.bxor c r)

/-- Theorem 18 (XOR Bank-Swizzle Strict Involutivity — EC3b, ZERO axioms). -/
theorem xorSwizzle_involutive {b : Nat} (r c : BitWord b) :
    let p := xorSwizzle r c
    xorSwizzle p.1 p.2 = (r, c) := by
  simp only [xorSwizzle]
  rw [BitWord.bxor_assoc, BitWord.bxor_self, BitWord.bxor_zero_right]

/-- Theorem 19 (XOR Bank-Swizzle Strict Injectivity — EC3b, ZERO axioms). -/
theorem xorSwizzle_injective {b : Nat} {r1 c1 r2 c2 : BitWord b}
    (heq : xorSwizzle r1 c1 = xorSwizzle r2 c2) :
    r1 = r2 ∧ c1 = c2 := by
  have h1 := congrArg (fun p => xorSwizzle p.1 p.2) heq
  rw [xorSwizzle_involutive, xorSwizzle_involutive] at h1
  exact Prod.mk.inj h1

/-- Theorem 20 (XOR Bank-Swizzle Constructive Surjectivity — EC3b, ZERO axioms). -/
theorem xorSwizzle_surjective {b : Nat} (p : BitWord b × BitWord b) :
    ∃ r c : BitWord b, xorSwizzle r c = p := by
  refine ⟨p.1, BitWord.bxor p.2 p.1, ?_⟩
  simp only [xorSwizzle]
  rw [BitWord.bxor_assoc, BitWord.bxor_self, BitWord.bxor_zero_right]

/-- Theorem 21 (XOR Swizzle Eliminates Same-Column Shared-Memory Bank Conflicts). -/
theorem xorSwizzle_bank_distinct {b : Nat} {c r1 r2 : BitWord b}
    (hneq : r1 ≠ r2) :
    (xorSwizzle r1 c).2 ≠ (xorSwizzle r2 c).2 := by
  intro heq
  simp only [xorSwizzle] at heq
  have hcancel : BitWord.bxor c (BitWord.bxor c r1) = BitWord.bxor c (BitWord.bxor c r2) :=
    congrArg (BitWord.bxor c) heq
  rw [← BitWord.bxor_assoc, ← BitWord.bxor_assoc, BitWord.bxor_self,
      BitWord.bxor_zero_left, BitWord.bxor_zero_left] at hcancel
  exact hneq hcancel

/-- Theorem 22 (ATK-05 / neg_05 Witness: Non-Power-of-2 XOR Swizzle Collides Modulo M=3). -/
theorem non_pow2_xor_swizzle_collision :
    ((BitWord.bxor (BitWord.ofNat 2 2) (BitWord.ofNat 2 1)).toNat) % 3 =
    ((BitWord.bxor (BitWord.ofNat 2 0) (BitWord.ofNat 2 0)).toNat) % 3 ∧
    2 < 3 ∧ 1 < 3 ∧ (2, 1) ≠ (0, 0) := by
  decide

/-! ### AVX-512 Masked Non-Multiple Tail Zero-Padding Exactness (`EC4`) -/

/-- Masked AVX-512F lane load (`_mm512_maskz_loadu_ps`): returns `a idx` for
    `idx < K` and exact `0` for masked-off tail lanes `idx ≥ K`. -/
def maskedLane (K : Nat) (a : Nat → Int) (idx : Nat) : Int :=
  if idx < K then a idx else 0

theorem sumFin_zero_tail :
    ∀ (m n : Nat) (f : Nat → Int),
      m ≤ n → (∀ k, m ≤ k → k < n → f k = 0) → sumFin n f = sumFin m f
  | m, 0, _, hle, _ => by
      have hm : m = 0 := Nat.eq_zero_of_le_zero hle
      subst hm
      rfl
  | m, n + 1, f, hle, hzero => by
      if hmn : m = n + 1 then
        subst hmn
        rfl
      else
        have hlt : m < n + 1 := Nat.lt_of_le_of_ne hle hmn
        have hle' : m ≤ n := Nat.le_of_lt_succ hlt
        have ih := sumFin_zero_tail m n f hle'
          (fun k hk1 hk2 => hzero k hk1 (Nat.lt_succ_of_lt hk2))
        have hlast : f n = 0 := hzero n hle' (Nat.lt_succ_self n)
        simp only [sumFin, ih, hlast, Int.add_zero]

theorem sumFin_add_split :
    ∀ (a b : Nat) (f : Nat → Int),
      sumFin (a + b) f = sumFin a f + sumFin b (fun k => f (a + k))
  | a, 0, f => by simp [sumFin]
  | a, b + 1, f => by
      have ih := sumFin_add_split a b f
      have hassoc : a + (b + 1) = (a + b) + 1 := (Nat.add_assoc a b 1).symm
      rw [hassoc, sumFin_succ, ih, sumFin_succ, Int.add_assoc]

theorem sumFin_blocks :
    ∀ (q W : Nat) (f : Nat → Int),
      sumFin (q * W) f = sumFin q (fun blk => sumFin W (fun lane => f (blk * W + lane)))
  | 0, _, _ => by simp [sumFin]
  | q + 1, W, f => by
      have hmul : (q + 1) * W = q * W + W := by
        rw [Nat.add_mul, Nat.one_mul]
      rw [hmul, sumFin_add_split, sumFin_blocks q W f, sumFin_succ]

/-- Theorem 23 (Single Masked AVX-512 Tail Chunk Exactness — EC4). -/
theorem maskedTail_chunk_eq_exact (K W base : Nat) (a b : Nat → Int)
    (hlo : base ≤ K) (hhi : K ≤ base + W) :
    sumFin W (fun lane => maskedLane K a (base + lane) * maskedLane K b (base + lane)) =
    sumFin (K - base) (fun lane => a (base + lane) * b (base + lane)) := by
  have hle : K - base ≤ W := Nat.sub_le_of_le_add (by rw [Nat.add_comm]; exact hhi)
  have hzero : ∀ lane, K - base ≤ lane → lane < W →
      maskedLane K a (base + lane) * maskedLane K b (base + lane) = 0 := by
    intro lane h1 _
    have hadd : K ≤ base + lane := by
      have h2 := Nat.add_le_add_left h1 base
      rw [Nat.add_sub_cancel' hlo] at h2
      exact h2
    have hge : ¬ (base + lane < K) := Nat.not_lt.mpr hadd
    simp [maskedLane, hge]
  rw [sumFin_zero_tail (K - base) W _ hle hzero]
  apply sumFin_congr
  intro lane hlt
  have hltK : base + lane < K := by
    have h2 := Nat.add_lt_add_left hlt base
    rw [Nat.add_sub_cancel' hlo] at h2
    exact h2
  simp [maskedLane, hltK]

/-- Theorem 24 (Full Vectorized AVX-512 Masked Dot-Product Exactness for Arbitrary K — EC4).
    Proves that tiling any width `K` (e.g., `K = 120` or `N = 13`) into `⌈K / W⌉`
    SIMD vectors of width `W > 0` with zero-masked tail loads equals the exact
    scalar dot product over `0 .. K - 1`. -/
theorem avx512_masked_dot_exact (K W : Nat) (hw : W > 0) (a b : Nat → Int) :
    sumFin (ceilDiv K W)
      (fun blk => sumFin W (fun lane =>
        maskedLane K a (blk * W + lane) * maskedLane K b (blk * W + lane))) =
    sumFin K (fun k => a k * b k) := by
  rw [← sumFin_blocks (ceilDiv K W) W (fun k => maskedLane K a k * maskedLane K b k)]
  have hle : K ≤ ceilDiv K W * W := mul_ceilDiv_ge hw
  have hzero : ∀ k, K ≤ k → k < ceilDiv K W * W →
      maskedLane K a k * maskedLane K b k = 0 := by
    intro k hk _
    have hnot : ¬ (k < K) := Nat.not_lt.mpr hk
    simp [maskedLane, hnot]
  rw [sumFin_zero_tail K (ceilDiv K W * W) _ hle hzero]
  apply sumFin_congr
  intro k hk
  simp [maskedLane, hk]

/-- Theorem 25 (BUG4 Constructive Witness: Unmasked Tail Garbage Bleed).
    Reading 1 unmasked garbage lane (`g_tail = 1, w_tail = 1`) past `K`
    corrupts the contraction sum by `+1 ≠ 0`. -/
theorem bug4_unmasked_tail_corrupts (K : Nat) (a b : Nat → Int)
    (hg : a K = 1) (hw : b K = 1) :
    sumFin (K + 1) (fun k => a k * b k) ≠ sumFin K (fun k => a k * b k) := by
  rw [sumFin_succ, hg, hw]
  intro heq
  have h1 : sumFin K (fun k => a k * b k) + 1 = sumFin K (fun k => a k * b k) + 0 := by
    rw [Int.add_zero]
    exact heq
  have h10 : (1 : Int) = 0 := Int.add_left_cancel h1
  exact absurd h10 (by decide)

end EinsumCert
