import EinsumCert

open EinsumCert

-- NEG-07 (BUG4): Must fail kernel elaboration (rc = 1).
-- Unmasked tail lane (a 4 = 1, b 4 = 1) corrupts the K=4 dot product.
theorem neg_07_unmasked_avx512_tail_garbage :
    sumFin 5 (fun k => (if k < 4 then (2 : Int) else 1) * (if k < 4 then 3 else 1)) =
    sumFin 4 (fun k => (if k < 4 then (2 : Int) else 1) * (if k < 4 then 3 else 1)) := by
  decide
