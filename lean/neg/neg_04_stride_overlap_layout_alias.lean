import EinsumCert

open EinsumCert

-- NEG-04 (BUG3): Must fail kernel elaboration (rc = 1).
-- Under-sized strideCol = 12 < 16 causes (3,4) and (4,0) to alias at offset 24.
theorem neg_04_stride_overlap_layout_alias :
    let badL : TiledLayout :=
      { rows := 8, cols := 8, tileR := 4, tileC := 4,
        strideRow := 24, strideCol := 12, bufLen := 64 }
    badL.strideCol ≥ badL.tileR * badL.tileC := by
  decide
