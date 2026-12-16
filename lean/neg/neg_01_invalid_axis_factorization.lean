import EinsumCert

open EinsumCert

-- NEG-01 (BUG1): Must fail kernel elaboration (rc = 1).
-- Factoring a shared live Hadamard axis i,i->i fails at x=[0,-3], y=[6,7] (-21 != -39).
theorem neg_01_invalid_axis_factorization :
    sumFin 2 (fun i => (if i == 0 then (0 : Int) else -3) * (if i == 0 then 6 else 7)) =
    sumFin 2 (fun i => if i == 0 then (0 : Int) else -3) *
    sumFin 2 (fun i => if i == 0 then (6 : Int) else 7) := by
  decide
