import EinsumCert

open EinsumCert

-- NEG-06: Must fail kernel elaboration (rc = 1).
-- Buffer length 64 is strictly smaller than maxAddr 127 on 8x13 tiled layout.
theorem neg_06_tiled_layout_out_of_bounds :
    let oobL : TiledLayout :=
      { rows := 8, cols := 13, tileR := 4, tileC := 4,
        strideRow := 64, strideCol := 16, bufLen := 64 }
    oobL.maxAddr < oobL.bufLen := by
  decide
