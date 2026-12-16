import EinsumCert

open EinsumCert

-- NEG-02: Must fail kernel elaboration (rc = 1).
-- Shared axis 1 has extent 5 in s1 and extent 6 in s2.
theorem neg_02_shape_mismatch_shared_axis :
    ShapeMap.consistentBool [⟨0, 4⟩, ⟨1, 5⟩] [⟨1, 6⟩, ⟨2, 3⟩] = true := by
  rfl
