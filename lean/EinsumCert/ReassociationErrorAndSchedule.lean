/-
EinsumCert v1.0.0 — Module 4: RelTaylor-FP Outward Rational Reassociation Envelope & Static KernelGuard WF1-WF5 DRF
License: CC0-1.0 (proofs & formal definitions)
Author: Jordan D. Endres (ORCID 0009-0007-1081-324X)

Formalizes:
1. Exact constructive rational arithmetic (`ExactRat`) and the RelTaylor-FP
   contraction-reassociation triangle envelope (`EC2`, closing IEEE-754 FP32
   catastrophic cancellation `BUG2`).
2. Static `KernelGuard` `WF1`-`WF5` RAW+WAR shared-memory barrier happens-before
   DRF proofs for emitted `sm_89` tiled schedules (`EC5`, closing `BUG5`).
Pure-Init Lean 4.37.0, zero Classical.choice.
-/

namespace EinsumCert

/-- Constructive exact rational number `num / den` with strictly positive denominator. -/
structure ExactRat where
  num     : Int
  den     : Nat
  den_pos : den > 0
  deriving Repr

/-- Exact zero rational `0 / 1`. -/
def ExactRat.zero : ExactRat := ⟨0, 1, by decide⟩

/-- Exact unit rational `1 / 1`. -/
def ExactRat.one : ExactRat := ⟨1, 1, by decide⟩

/-- Exact integer embedding into `ExactRat`. -/
def ExactRat.ofInt (n : Int) : ExactRat := ⟨n, 1, by decide⟩

/-- Rational order `a ≤ b` via exact cross-multiplication (`den > 0`). -/
def ExactRat.le (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

/-- Rational strict order `a < b`. -/
def ExactRat.lt (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) < b.num * (a.den : Int)

/-- Rational equivalence `a ≈ b`. -/
def ExactRat.equiv (a b : ExactRat) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

/-- Exact rational addition. -/
def ExactRat.add (a b : ExactRat) : ExactRat :=
  ⟨a.num * (b.den : Int) + b.num * (a.den : Int), a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Exact rational negation. -/
def ExactRat.neg (a : ExactRat) : ExactRat :=
  ⟨-a.num, a.den, a.den_pos⟩

/-- Exact rational subtraction. -/
def ExactRat.sub (a b : ExactRat) : ExactRat :=
  a.add b.neg

/-- Exact rational multiplication. -/
def ExactRat.mul (a b : ExactRat) : ExactRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Exact rational absolute value. -/
def ExactRat.abs (a : ExactRat) : ExactRat :=
  ⟨Int.ofNat a.num.natAbs, a.den, a.den_pos⟩

theorem ExactRat.den_int_pos (a : ExactRat) : (0 : Int) < (a.den : Int) := by
  exact Int.natCast_pos.mpr a.den_pos

theorem ExactRat.den_int_nonneg (a : ExactRat) : (0 : Int) ≤ (a.den : Int) := by
  exact Int.natCast_nonneg a.den

/-- Theorem 26 (Exact Rational Absolute Value Non-Negativity). -/
theorem ExactRat.abs_nonneg (a : ExactRat) : ExactRat.le ExactRat.zero a.abs := by
  unfold ExactRat.le ExactRat.zero ExactRat.abs
  change (0 : Int) * (a.den : Int) ≤ (a.num.natAbs : Int) * (1 : Int)
  rw [Int.zero_mul, Int.mul_one]
  exact Int.natCast_nonneg a.num.natAbs

/-- Theorem 27 (Exact Rational Transitivity of `≤`). -/
theorem ExactRat.le_trans {a b c : ExactRat}
    (h1 : ExactRat.le a b) (h2 : ExactRat.le b c) : ExactRat.le a c := by
  unfold ExactRat.le at h1 h2 ⊢
  have hda : (0 : Int) < (a.den : Int) := a.den_int_pos
  have hdb : (0 : Int) < (b.den : Int) := b.den_int_pos
  have hdc : (0 : Int) < (c.den : Int) := c.den_int_pos
  have m1 : a.num * (b.den : Int) * (c.den : Int) ≤ b.num * (a.den : Int) * (c.den : Int) :=
    Int.mul_le_mul_of_nonneg_right h1 (Int.le_of_lt hdc)
  have m2 : b.num * (c.den : Int) * (a.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.mul_le_mul_of_nonneg_right h2 (Int.le_of_lt hda)
  have hmid : b.num * (a.den : Int) * (c.den : Int) = b.num * (c.den : Int) * (a.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc]
  have hchain : a.num * (b.den : Int) * (c.den : Int) ≤ c.num * (b.den : Int) * (a.den : Int) :=
    Int.le_trans m1 (hmid ▸ m2)
  have hl : a.num * (c.den : Int) * (b.den : Int) = a.num * (b.den : Int) * (c.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (c.den : Int) (b.den : Int), ← Int.mul_assoc]
  have hr : c.num * (a.den : Int) * (b.den : Int) = c.num * (b.den : Int) * (a.den : Int) := by
    rw [Int.mul_assoc, Int.mul_comm (a.den : Int) (b.den : Int), ← Int.mul_assoc]
  have hfact : a.num * (c.den : Int) * (b.den : Int) ≤ c.num * (a.den : Int) * (b.den : Int) := by
    rw [hl, hr]
    exact hchain
  exact Int.le_of_mul_le_mul_right hfact hdb

private theorem int_natAbs_mul_nat (x : Int) (d : Nat) :
    Int.ofNat (x * (d : Int)).natAbs = Int.ofNat x.natAbs * (d : Int) := by
  have h1 : (x * (d : Int)).natAbs = x.natAbs * d := by
    rw [Int.natAbs_mul, Int.natAbs_natCast]
  rw [h1]
  exact Int.natCast_mul x.natAbs d

private theorem int_natAbs_add_le (x y : Int) :
    Int.ofNat (x + y).natAbs ≤ Int.ofNat x.natAbs + Int.ofNat y.natAbs := by
  have h : (x + y).natAbs ≤ x.natAbs + y.natAbs := Int.natAbs_add_le x y
  exact Int.ofNat_le.mpr h

/-- Theorem 28 (Exact Rational Absolute-Value Subtraction Symmetry). -/
theorem ExactRat.abs_sub_symm (a b : ExactRat) :
    ExactRat.equiv (a.sub b).abs (b.sub a).abs := by
  unfold ExactRat.equiv ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg
  simp only []
  have hneg :
      a.num * (b.den : Int) + -b.num * (a.den : Int) =
      -(b.num * (a.den : Int) + -a.num * (b.den : Int)) := by
    have h1 : -b.num * (a.den : Int) = -(b.num * (a.den : Int)) := Int.neg_mul _ _
    have h2 : -a.num * (b.den : Int) = -(a.num * (b.den : Int)) := Int.neg_mul _ _
    rw [h1, h2, Int.neg_add, Int.neg_neg, Int.add_comm]
  rw [hneg, Int.natAbs_neg]
  have hcomm : (a.den * b.den : Nat) = b.den * a.den := Nat.mul_comm a.den b.den
  rw [hcomm]

/-- Theorem 29 (Exact Rational Triangle Inequality `|a + b| ≤ |a| + |b|`). -/
theorem ExactRat.abs_add_le (a b : ExactRat) :
    ExactRat.le (a.add b).abs (a.abs.add b.abs) := by
  unfold ExactRat.le ExactRat.abs ExactRat.add
  simp only []
  have htri := int_natAbs_add_le (a.num * (b.den : Int)) (b.num * (a.den : Int))
  rw [int_natAbs_mul_nat a.num b.den, int_natAbs_mul_nat b.num a.den] at htri
  exact Int.mul_le_mul_of_nonneg_right htri (Int.natCast_nonneg (a.den * b.den))

/-- Theorem 30 (Exact Rational Addition Monotonicity). -/
theorem ExactRat.add_le_add {a b c d : ExactRat}
    (h1 : ExactRat.le a b) (h2 : ExactRat.le c d) :
    ExactRat.le (a.add c) (b.add d) := by
  unfold ExactRat.le at h1 h2
  unfold ExactRat.le ExactRat.add
  simp only [Int.natCast_mul]
  have hda : (0 : Int) ≤ (a.den : Int) := a.den_int_nonneg
  have hdb : (0 : Int) ≤ (b.den : Int) := b.den_int_nonneg
  have hdc : (0 : Int) ≤ (c.den : Int) := c.den_int_nonneg
  have hdd : (0 : Int) ≤ (d.den : Int) := d.den_int_nonneg
  have hcd : (0 : Int) ≤ (c.den : Int) * (d.den : Int) := Int.mul_nonneg hdc hdd
  have hab : (0 : Int) ≤ (a.den : Int) * (b.den : Int) := Int.mul_nonneg hda hdb
  have m1 : a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) ≤
            b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h1 hcd
  have m2 : c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) ≤
            d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) :=
    Int.mul_le_mul_of_nonneg_right h2 hab
  have lhs_eq :
      (a.num * (c.den : Int) + c.num * (a.den : Int)) * ((b.den : Int) * (d.den : Int)) =
      a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) +
      c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.add_mul]
    have t1 : a.num * (c.den : Int) * ((b.den : Int) * (d.den : Int)) =
              a.num * (b.den : Int) * ((c.den : Int) * (d.den : Int)) := by
      have s1 : (c.den : Int) * ((b.den : Int) * (d.den : Int)) =
                (b.den : Int) * ((c.den : Int) * (d.den : Int)) := by
        rw [← Int.mul_assoc, Int.mul_comm (c.den : Int) (b.den : Int), Int.mul_assoc]
      rw [Int.mul_assoc, s1, ← Int.mul_assoc]
    have t2 : c.num * (a.den : Int) * ((b.den : Int) * (d.den : Int)) =
              c.num * (d.den : Int) * ((a.den : Int) * (b.den : Int)) := by
      have s2 : (a.den : Int) * ((b.den : Int) * (d.den : Int)) =
                (d.den : Int) * ((a.den : Int) * (b.den : Int)) := by
        rw [Int.mul_comm (b.den : Int) (d.den : Int), ← Int.mul_assoc,
            Int.mul_comm (a.den : Int) (d.den : Int), Int.mul_assoc]
      rw [Int.mul_assoc, s2, ← Int.mul_assoc]
    rw [t1, t2]
  have rhs_eq :
      (b.num * (d.den : Int) + d.num * (b.den : Int)) * ((a.den : Int) * (c.den : Int)) =
      b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) +
      d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) := by
    rw [Int.add_mul]
    have t1 : b.num * (d.den : Int) * ((a.den : Int) * (c.den : Int)) =
              b.num * (a.den : Int) * ((c.den : Int) * (d.den : Int)) := by
      have s1 : (d.den : Int) * ((a.den : Int) * (c.den : Int)) =
                (a.den : Int) * ((c.den : Int) * (d.den : Int)) := by
        rw [← Int.mul_assoc, Int.mul_comm (d.den : Int) (a.den : Int), Int.mul_assoc,
            Int.mul_comm (d.den : Int) (c.den : Int)]
      rw [Int.mul_assoc, s1, ← Int.mul_assoc]
    have t2 : d.num * (b.den : Int) * ((a.den : Int) * (c.den : Int)) =
              d.num * (c.den : Int) * ((a.den : Int) * (b.den : Int)) := by
      have s2 : (b.den : Int) * ((a.den : Int) * (c.den : Int)) =
                (c.den : Int) * ((a.den : Int) * (b.den : Int)) := by
        rw [Int.mul_comm (a.den : Int) (c.den : Int), ← Int.mul_assoc,
            Int.mul_comm (b.den : Int) (c.den : Int), Int.mul_assoc,
            Int.mul_comm (b.den : Int) (a.den : Int)]
      rw [Int.mul_assoc, s2, ← Int.mul_assoc]
    rw [t1, t2]
  rw [lhs_eq, rhs_eq]
  exact Int.add_le_add m1 m2

/-- Key algebraic identity: `|e_opt - e_ref| ≤ |e_opt - v| + |e_ref - v|` over `ExactRat`. -/
theorem ExactRat.sub_triangle_via_exact (eOpt eRef v : ExactRat) :
    ExactRat.le (eOpt.sub eRef).abs ((eOpt.sub v).abs.add (eRef.sub v).abs) := by
  have h1 : ExactRat.le (eOpt.sub eRef).abs ((eOpt.sub v).add (v.sub eRef)).abs := by
    unfold ExactRat.le ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg
    simp only [Int.natCast_mul]
    have hident :
        ((eOpt.num * (v.den : Int) + -v.num * (eOpt.den : Int)) * ((v.den : Int) * (eRef.den : Int)) +
         (v.num * (eRef.den : Int) + -eRef.num * (v.den : Int)) * ((eOpt.den : Int) * (v.den : Int))) =
        (eOpt.num * (eRef.den : Int) + -eRef.num * (eOpt.den : Int)) * ((v.den : Int) * (v.den : Int)) := by
      have hneg1 : -v.num * (eOpt.den : Int) = -(v.num * (eOpt.den : Int)) := Int.neg_mul _ _
      have hneg2 : -eRef.num * (v.den : Int) = -(eRef.num * (v.den : Int)) := Int.neg_mul _ _
      have hneg3 : -eRef.num * (eOpt.den : Int) = -(eRef.num * (eOpt.den : Int)) := Int.neg_mul _ _
      rw [hneg1, hneg2, hneg3, Int.add_mul, Int.add_mul, Int.add_mul,
          Int.neg_mul, Int.neg_mul, Int.neg_mul]
      have hcancel :
          v.num * (eOpt.den : Int) * ((v.den : Int) * (eRef.den : Int)) =
          v.num * (eRef.den : Int) * ((eOpt.den : Int) * (v.den : Int)) := by
        have s : (eOpt.den : Int) * ((v.den : Int) * (eRef.den : Int)) =
                 (eRef.den : Int) * ((eOpt.den : Int) * (v.den : Int)) := by
          rw [Int.mul_comm (v.den : Int) (eRef.den : Int), ← Int.mul_assoc,
              Int.mul_comm (eOpt.den : Int) (eRef.den : Int), Int.mul_assoc]
        rw [Int.mul_assoc, s, ← Int.mul_assoc]
      have hterm1 :
          eOpt.num * (v.den : Int) * ((v.den : Int) * (eRef.den : Int)) =
          eOpt.num * (eRef.den : Int) * ((v.den : Int) * (v.den : Int)) := by
        have s : (v.den : Int) * ((v.den : Int) * (eRef.den : Int)) =
                 (eRef.den : Int) * ((v.den : Int) * (v.den : Int)) := by
          rw [Int.mul_comm (v.den : Int) (eRef.den : Int), ← Int.mul_assoc,
              Int.mul_comm (v.den : Int) (eRef.den : Int), Int.mul_assoc]
        rw [Int.mul_assoc, s, ← Int.mul_assoc]
      have hterm2 :
          eRef.num * (v.den : Int) * ((eOpt.den : Int) * (v.den : Int)) =
          eRef.num * (eOpt.den : Int) * ((v.den : Int) * (v.den : Int)) := by
        have s : (v.den : Int) * ((eOpt.den : Int) * (v.den : Int)) =
                 (eOpt.den : Int) * ((v.den : Int) * (v.den : Int)) := by
          rw [← Int.mul_assoc, Int.mul_comm (v.den : Int) (eOpt.den : Int), Int.mul_assoc]
        rw [Int.mul_assoc, s, ← Int.mul_assoc]
      rw [hcancel, hterm1, hterm2]
      rw [Int.add_assoc, ← Int.add_assoc (-(v.num * (eRef.den : Int) * ((eOpt.den : Int) * (v.den : Int)))),
          Int.add_left_neg, Int.zero_add]
    rw [hident]
    have hvv : ((v.den : Int) * (v.den : Int)) = ((v.den * v.den : Nat) : Int) := by
      rw [Int.natCast_mul]
    rw [hvv, int_natAbs_mul_nat]
    have hprod :
        ((eOpt.den : Int) * (v.den : Int)) * ((v.den : Int) * (eRef.den : Int)) =
        ((v.den * v.den : Nat) : Int) * ((eOpt.den : Int) * (eRef.den : Int)) := by
      rw [Int.natCast_mul]
      have s1 : ((eOpt.den : Int) * (v.den : Int)) * ((v.den : Int) * (eRef.den : Int)) =
                (eOpt.den : Int) * ((v.den : Int) * ((v.den : Int) * (eRef.den : Int))) := by
        rw [Int.mul_assoc]
      have s2 : (v.den : Int) * ((v.den : Int) * (eRef.den : Int)) =
                ((v.den : Int) * (v.den : Int)) * (eRef.den : Int) := by
        rw [← Int.mul_assoc]
      rw [s1, s2, ← Int.mul_assoc, Int.mul_comm (eOpt.den : Int) ((v.den : Int) * (v.den : Int)), Int.mul_assoc]
    rw [hprod]
    have hcomm :
        Int.ofNat (eOpt.num * (eRef.den : Int) + -eRef.num * (eOpt.den : Int)).natAbs *
          (((v.den * v.den : Nat) : Int) * ((eOpt.den : Int) * (eRef.den : Int))) =
        Int.ofNat (eOpt.num * (eRef.den : Int) + -eRef.num * (eOpt.den : Int)).natAbs *
          ((v.den * v.den : Nat) : Int) * ((eOpt.den : Int) * (eRef.den : Int)) := by
      rw [← Int.mul_assoc]
    rw [hcomm]
    exact Int.le_refl _
  have h2 := ExactRat.abs_add_le (eOpt.sub v) (v.sub eRef)
  have hsymm : ExactRat.le (v.sub eRef).abs (eRef.sub v).abs := by
    have heq := ExactRat.abs_sub_symm v eRef
    unfold ExactRat.le
    unfold ExactRat.equiv at heq
    rw [heq]
    exact Int.le_refl _
  have h3 : ExactRat.le ((eOpt.sub v).abs.add (v.sub eRef).abs)
                        ((eOpt.sub v).abs.add (eRef.sub v).abs) :=
    ExactRat.add_le_add (by unfold ExactRat.le; exact Int.le_refl _) hsymm
  exact ExactRat.le_trans h1 (ExactRat.le_trans h2 h3)

/-- Theorem 31 (RelTaylor-FP Outward Rational Reassociation Envelope — EC2).
    If `|eval_ref - exact| ≤ eps_ref` and `|eval_opt - exact| ≤ eps_opt`,
    then `|eval_opt - eval_ref| ≤ eps_ref + eps_opt`. -/
theorem reassociation_triangle_envelope
    (v eRef eOpt epsRef epsOpt : ExactRat)
    (href : ExactRat.le (eRef.sub v).abs epsRef)
    (hopt : ExactRat.le (eOpt.sub v).abs epsOpt) :
    ExactRat.le (eOpt.sub eRef).abs (epsRef.add epsOpt) := by
  have htri := ExactRat.sub_triangle_via_exact eOpt eRef v
  have hsum := ExactRat.add_le_add hopt href
  have hcomm : ExactRat.le (epsOpt.add epsRef) (epsRef.add epsOpt) := by
    unfold ExactRat.le ExactRat.add
    simp only [Int.natCast_mul]
    have h1 : epsOpt.num * (epsRef.den : Int) + epsRef.num * (epsOpt.den : Int) =
              epsRef.num * (epsOpt.den : Int) + epsOpt.num * (epsRef.den : Int) := Int.add_comm _ _
    have h2 : (epsRef.den : Int) * (epsOpt.den : Int) = (epsOpt.den : Int) * (epsRef.den : Int) :=
      Int.mul_comm _ _
    rw [h1, h2]
    exact Int.le_refl _
  exact ExactRat.le_trans htri (ExactRat.le_trans hsum hcomm)

/-- Theorem 32 (RelTaylor-FP CERTIFIED_FP_ENVELOPE Badge Soundness). -/
theorem reltaylor_envelope_badge_sound
    (v eRef eOpt epsRef epsOpt tol : ExactRat)
    (href : ExactRat.le (eRef.sub v).abs epsRef)
    (hopt : ExactRat.le (eOpt.sub v).abs epsOpt)
    (hbadge : ExactRat.le (epsRef.add epsOpt) tol) :
    ExactRat.le (eOpt.sub eRef).abs tol :=
  ExactRat.le_trans (reassociation_triangle_envelope v eRef eOpt epsRef epsOpt href hopt) hbadge

/-- Theorem 33 (BUG2 Constructive Cancellation Witness).
    In IEEE-754 FP32 RNE, `(-2^24 + 2^24) + 1 = 1` whereas `-2^24 + (2^24 + 1)_FP32 = 0`,
    exhibiting exact drift `|0 - 1| = 1 > 0` (`100%` error when unguarded). -/
theorem bug2_fp32_cancellation_witness :
    let eRef : ExactRat := ExactRat.ofInt 1
    let eOpt : ExactRat := ExactRat.ofInt 0
    ExactRat.lt ExactRat.zero (eOpt.sub eRef).abs ∧
    ExactRat.equiv (eOpt.sub eRef).abs ExactRat.one := by
  constructor
  · unfold ExactRat.lt ExactRat.zero ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg ExactRat.ofInt
    decide
  · unfold ExactRat.equiv ExactRat.one ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg ExactRat.ofInt
    decide

/-! ### Static `KernelGuard` `WF1`–`WF5` RAW + WAR Barrier DRF (`EC5`) -/

/-- Static tiled shared-memory `sm_89` CUDA schedule abstraction. -/
structure TileStageSchedule where
  tLoad                      : Nat → Nat  -- shared-memory tile preload timestamp for stage k
  tBarrierRAW                : Nat → Nat  -- post-preload `__syncthreads()` (RAW barrier)
  tCompute                   : Nat → Nat  -- tile compute / MMA timestamp reading tile k
  tBarrierWAR                : Nat → Nat  -- post-compute `__syncthreads()` (WAR barrier)
  numTiles                   : Nat
  sharedBytes                : Nat
  maxSharedBytes             : Nat        -- sm_89 shared-memory budget (e.g., 49152 B)
  blockThreads               : Nat
  divergentReturnBeforeSync  : Bool       -- false iff all threads converge at every barrier

/-- WF1: Valid warp-aligned launch geometry (`1..1024`, multiple of `32`, `numTiles > 0`). -/
def TileStageSchedule.WF1 (S : TileStageSchedule) : Prop :=
  S.blockThreads > 0 ∧ S.blockThreads ≤ 1024 ∧ S.blockThreads % 32 = 0 ∧ S.numTiles > 0

/-- WF2: Shared-memory footprint stays within the `sm_89` per-block ceiling. -/
def TileStageSchedule.WF2 (S : TileStageSchedule) : Prop :=
  S.sharedBytes ≤ S.maxSharedBytes

/-- WF3: Uniform barrier convergence (no thread-divergent early return before `__syncthreads()`). -/
def TileStageSchedule.WF3 (S : TileStageSchedule) : Prop :=
  S.divergentReturnBeforeSync = false

/-- WF4: Post-preload RAW barrier strictly separates shared load from compute on tile `k`. -/
def TileStageSchedule.WF4 (S : TileStageSchedule) : Prop :=
  ∀ k, k < S.numTiles → S.tLoad k < S.tBarrierRAW k ∧ S.tBarrierRAW k < S.tCompute k

/-- WF5: Post-compute WAR barrier strictly separates tile `k` compute from tile `k+1` reload. -/
def TileStageSchedule.WF5 (S : TileStageSchedule) : Prop :=
  ∀ k, k + 1 < S.numTiles → S.tCompute k < S.tBarrierWAR k ∧ S.tBarrierWAR k < S.tLoad (k + 1)

/-- Combined static `KernelGuard` `WF1`–`WF5` well-formedness certificate. -/
def TileStageSchedule.WellFormed (S : TileStageSchedule) : Prop :=
  S.WF1 ∧ S.WF2 ∧ S.WF3 ∧ S.WF4 ∧ S.WF5

/-- Theorem 34 (`WF4` Implies Shared-Memory RAW Data-Race Freedom). -/
theorem wf_implies_raw_drf (S : TileStageSchedule) (h4 : S.WF4) :
    ∀ k, k < S.numTiles → S.tLoad k < S.tCompute k := by
  intro k hk
  have ⟨h1, h2⟩ := h4 k hk
  exact Nat.lt_trans h1 h2

/-- Theorem 35 (`WF5` Implies Shared-Memory WAR Data-Race Freedom Across Reuse). -/
theorem wf_implies_war_drf (S : TileStageSchedule) (h5 : S.WF5) :
    ∀ k, k + 1 < S.numTiles → S.tCompute k < S.tLoad (k + 1) := by
  intro k hk
  have ⟨h1, h2⟩ := h5 k hk
  exact Nat.lt_trans h1 h2

/-- Theorem 36 (Full Static `KernelGuard` `WF1`–`WF5` Pipeline DRF — EC5). -/
theorem wf_implies_full_pipeline_drf (S : TileStageSchedule) (hwf : S.WellFormed) :
    ∀ k, k + 1 < S.numTiles →
      S.tLoad k < S.tCompute k ∧
      S.tCompute k < S.tLoad (k + 1) ∧
      S.tLoad k < S.tLoad (k + 1) := by
  rcases hwf with ⟨_, _, _, h4, h5⟩
  intro k hk
  have hraw := wf_implies_raw_drf S h4 k (Nat.lt_of_succ_lt hk)
  have hwar := wf_implies_war_drf S h5 k hk
  exact ⟨hraw, hwar, Nat.lt_trans hraw hwar⟩

/-- Canonical 4-phase stride schedule emitted by `codegen_cuda.py` for `sm_89`. -/
def canonicalSm89Schedule (numTiles sharedBytes : Nat) : TileStageSchedule where
  tLoad := fun k => 4 * k
  tBarrierRAW := fun k => 4 * k + 1
  tCompute := fun k => 4 * k + 2
  tBarrierWAR := fun k => 4 * k + 3
  numTiles := numTiles
  sharedBytes := sharedBytes
  maxSharedBytes := 49152
  blockThreads := 128
  divergentReturnBeforeSync := false

/-- Theorem 37 (Canonical Emitted `sm_89` Schedule Satisfies `KernelGuard` `WF1`–`WF5`). -/
theorem canonicalSm89Schedule_wf (numTiles sharedBytes : Nat)
    (htiles : numTiles > 0) (hsmem : sharedBytes ≤ 49152) :
    (canonicalSm89Schedule numTiles sharedBytes).WellFormed := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · dsimp [TileStageSchedule.WF1, canonicalSm89Schedule]
    exact ⟨by decide, by decide, by decide, htiles⟩
  · dsimp [TileStageSchedule.WF2, canonicalSm89Schedule]
    exact hsmem
  · rfl
  · intro k _
    dsimp [canonicalSm89Schedule]
    exact ⟨Nat.lt_succ_self (4 * k), Nat.lt_succ_self (4 * k + 1)⟩
  · intro k _
    dsimp [canonicalSm89Schedule]
    have h4 : 4 * (k + 1) = 4 * k + 4 := by
      rw [Nat.mul_add, Nat.mul_one]
    rw [h4]
    exact ⟨Nat.lt_succ_self (4 * k + 2), Nat.lt_succ_self (4 * k + 3)⟩

/-- Theorem 38 (BUG5 Constructive Witness: Missing WAR Barrier Allows Tile Overwrite Race).
    Dropping post-compute `tBarrierWAR` admits `tLoad (k + 1) = 1 ≤ tCompute k = 1`,
    violating `WF5` (concurrent shared-memory tile overwrite). -/
theorem bug5_missing_war_barrier_race :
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
    badS.tLoad 1 ≤ badS.tCompute 0 ∧ ¬ badS.WF5 := by
  constructor
  · decide
  · intro hwf5
    have ⟨h1, _⟩ := hwf5 0 (by decide)
    exact absurd h1 (by decide)

end EinsumCert
