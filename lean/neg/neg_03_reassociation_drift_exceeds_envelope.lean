import EinsumCert

open EinsumCert

-- NEG-03 (BUG2): Must fail kernel elaboration (rc = 1).
-- FP32 cancellation drift |0 - 1| = 1 exceeds falsely tight envelope 1/100 + 1/100.
theorem neg_03_reassociation_drift_exceeds_envelope :
    ExactRat.le ((ExactRat.ofInt 0).sub (ExactRat.ofInt 1)).abs
      (ExactRat.add ⟨1, 100, by decide⟩ ⟨1, 100, by decide⟩) := by
  unfold ExactRat.le ExactRat.abs ExactRat.sub ExactRat.add ExactRat.neg ExactRat.ofInt
  decide
