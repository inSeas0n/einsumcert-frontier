import EinsumCert

open EinsumCert

-- NEG-10 (ATK-10): Must fail kernel elaboration (rc = 1).
-- Forged rewrite step claiming `comm` rewrites `contract A B c` directly into `A`.
theorem neg_10_corrupted_egraph_rewrite_step :
    ValidStep chainWitnessStore .comm
      (.contract chainLeafA chainLeafB [⟨1, 6⟩])
      chainLeafA :=
  ValidStep.comm chainLeafA chainLeafB [⟨1, 6⟩]
