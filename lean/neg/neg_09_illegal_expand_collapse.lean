import EinsumCert

open EinsumCert

-- NEG-09 (ATK-11): Must fail kernel elaboration (rc = 1).
-- Collapsing an expand axis of extent 3 on non-zero tensor value 7 violates exact denotation.
theorem neg_09_illegal_expand_collapse :
    evalExpr (fun _ _ => 7)
      (.contract (.expand (.leaf 0 []) ⟨0, 3⟩) (.leaf 1 []) [⟨0, 3⟩]) (fun _ => 0) =
    evalExpr (fun _ _ => 7) (.contract (.leaf 0 []) (.leaf 1 []) []) (fun _ => 0) := by
  decide
