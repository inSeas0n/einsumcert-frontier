import EinsumCert

open EinsumCert

-- NEG-05: Must fail kernel elaboration (rc = 1).
-- Non-power-of-2 bank count M = 3 causes XOR swizzle collision (2 ^ 1) % 3 = 0 = (0 ^ 0) % 3.
theorem neg_05_non_pow2_xor_swizzle_collision :
    ((BitWord.bxor (BitWord.ofNat 2 2) (BitWord.ofNat 2 1)).toNat) % 3 ≠
    ((BitWord.bxor (BitWord.ofNat 2 0) (BitWord.ofNat 2 0)).toNat) % 3 := by
  decide
