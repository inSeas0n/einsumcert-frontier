/-
EinsumCert v1.0.0 — Executable Golden-Vector Oracle Emitter
Run via: `lake -d lean env lean --run EmitGoldenVectors.lean`
Writes deterministic JSON to `../artifacts/golden_vectors.json` directly from
the kernel-verified `evalExpr`, `TiledLayout.addr`, `xorSwizzle`, `maskedLane`,
and `canonicalSm89Schedule` definitions in Pure-Init Lean 4.37.0.
-/

import EinsumCert

open EinsumCert

private def jsonEscape (s : String) : String :=
  s.replace "\\" "\\\\" |>.replace "\"" "\\\""

private def jsonStr (s : String) : String :=
  "\"" ++ jsonEscape s ++ "\""

private def jsonIntList (xs : List Int) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def jsonNatList (xs : List Nat) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def jsonOperand (spec : String × ShapeMap × Array Int) : String :=
  let (name, axes, arr) := spec
  let dims := axes.map (·.dim)
  "{\"name\": " ++ jsonStr name ++
  ", \"shape\": " ++ jsonNatList dims ++
  ", \"data\": " ++ jsonIntList arr.toList ++ "}"

private def jsonGoldenCase (gc : GoldenCase) : String :=
  let (primary, alt) := evalGoldenCase gc
  let ops := "[" ++ String.intercalate ", " (gc.operandSpecs.map jsonOperand) ++ "]"
  let outDims := gc.outAxes.map (·.dim)
  let altField :=
    match alt with
    | none => "null"
    | some xs => jsonIntList xs
  let altFlopsField :=
    match gc.altFlops with
    | none => "null"
    | some f => toString f
  let exactMatch :=
    match alt with
    | none => "true"
    | some xs => if xs == primary then "true" else "false"
  "    {\n" ++
  "      \"case_id\": " ++ jsonStr gc.caseId ++ ",\n" ++
  "      \"subscripts\": " ++ jsonStr gc.subscripts ++ ",\n" ++
  "      \"description\": " ++ jsonStr gc.description ++ ",\n" ++
  "      \"operands\": " ++ ops ++ ",\n" ++
  "      \"output_shape\": " ++ jsonNatList outDims ++ ",\n" ++
  "      \"lean_expected\": " ++ jsonIntList primary ++ ",\n" ++
  "      \"lean_alt_expected\": " ++ altField ++ ",\n" ++
  "      \"lean_alt_exact_parity\": " ++ exactMatch ++ ",\n" ++
  "      \"exact_flops\": " ++ toString gc.exactFlops ++ ",\n" ++
  "      \"alt_flops\": " ++ altFlopsField ++ "\n" ++
  "    }"

private def jsonTiledLayout : String :=
  let L := canonicalTiledLayout
  let addrs : List Nat :=
    (List.range L.rows).flatMap (fun i =>
      (List.range L.cols).map (fun j => L.addr i j))
  "  \"tiled_layout\": {\n" ++
  "    \"rows\": " ++ toString L.rows ++ ",\n" ++
  "    \"cols\": " ++ toString L.cols ++ ",\n" ++
  "    \"tile_r\": " ++ toString L.tileR ++ ",\n" ++
  "    \"tile_c\": " ++ toString L.tileC ++ ",\n" ++
  "    \"stride_row\": " ++ toString L.strideRow ++ ",\n" ++
  "    \"stride_col\": " ++ toString L.strideCol ++ ",\n" ++
  "    \"buf_len\": " ++ toString L.bufLen ++ ",\n" ++
  "    \"max_addr\": " ++ toString L.maxAddr ++ ",\n" ++
  "    \"addresses\": " ++ jsonNatList addrs ++ "\n" ++
  "  }"

private def jsonXorSwizzle : String :=
  let rows := List.range 8
  let cols := List.range 8
  let flat : List Nat :=
    rows.flatMap (fun r => cols.map (fun c =>
      let rb : BitWord 3 := BitWord.ofNat 3 r
      let cb : BitWord 3 := BitWord.ofNat 3 c
      (xorSwizzle rb cb).2.toNat))
  "  \"xor_swizzle_3bit\": {\n" ++
  "    \"bits\": 3,\n" ++
  "    \"banks\": 8,\n" ++
  "    \"swizzled_cols_row_major\": " ++ jsonNatList flat ++ "\n" ++
  "  }"

private def jsonMaskedTail : String :=
  let aArr := mkDetArray 31 120
  let bArr := mkDetArray 32 120
  let aFn : Nat → Int := fun k => aArr.getD k 0
  let bFn : Nat → Int := fun k => bArr.getD k 0
  let exactDot := sumFin 120 (fun k => aFn k * bFn k)
  let simdDot :=
    sumFin (ceilDiv 120 16) (fun blk =>
      sumFin 16 (fun lane =>
        maskedLane 120 aFn (blk * 16 + lane) * maskedLane 120 bFn (blk * 16 + lane)))
  "  \"avx512_masked_tail_k120\": {\n" ++
  "    \"K\": 120,\n" ++
  "    \"W\": 16,\n" ++
  "    \"num_blocks\": " ++ toString (ceilDiv 120 16) ++ ",\n" ++
  "    \"a\": " ++ jsonIntList aArr.toList ++ ",\n" ++
  "    \"b\": " ++ jsonIntList bArr.toList ++ ",\n" ++
  "    \"exact_dot\": " ++ toString exactDot ++ ",\n" ++
  "    \"masked_simd_dot\": " ++ toString simdDot ++ ",\n" ++
  "    \"exact_match\": " ++ (if exactDot == simdDot then "true" else "false") ++ "\n" ++
  "  }"

private def jsonKernelGuardSchedule : String :=
  let S := canonicalSm89Schedule 4 8192
  let stages := (List.range S.numTiles).map (fun k =>
    "{\"tile\": " ++ toString k ++
    ", \"t_load\": " ++ toString (S.tLoad k) ++
    ", \"t_barrier_raw\": " ++ toString (S.tBarrierRAW k) ++
    ", \"t_compute\": " ++ toString (S.tCompute k) ++
    ", \"t_barrier_war\": " ++ toString (S.tBarrierWAR k) ++ "}")
  "  \"kernelguard_sm89_schedule\": {\n" ++
  "    \"num_tiles\": " ++ toString S.numTiles ++ ",\n" ++
  "    \"block_threads\": " ++ toString S.blockThreads ++ ",\n" ++
  "    \"shared_bytes\": " ++ toString S.sharedBytes ++ ",\n" ++
  "    \"max_shared_bytes\": " ++ toString S.maxSharedBytes ++ ",\n" ++
  "    \"divergent_return_before_sync\": false,\n" ++
  "    \"stages\": [" ++ String.intercalate ", " stages ++ "]\n" ++
  "  }"

private def jsonRelTaylorBug2 : String :=
  "  \"reltaylor_bug2_envelope\": {\n" ++
  "    \"exact_num\": 1,\n" ++
  "    \"exact_den\": 1,\n" ++
  "    \"fp32_left_to_right\": 1.0,\n" ++
  "    \"fp32_right_to_left\": 0.0,\n" ++
  "    \"abs_drift\": 1.0,\n" ++
  "    \"eps_ref_num\": 1,\n" ++
  "    \"eps_ref_den\": 1000,\n" ++
  "    \"eps_opt_num\": 1001,\n" ++
  "    \"eps_opt_den\": 1000\n" ++
  "  }"

def main (args : List String) : IO Unit := do
  let outPath := args.headD "../artifacts/golden_vectors.json"
  let casesJson := String.intercalate ",\n" (canonicalGoldenCases.map jsonGoldenCase)
  let body :=
    "{\n" ++
    "  \"schema\": \"einsumcert.golden_vectors.v1\",\n" ++
    "  \"lean_toolchain\": \"leanprover/lean4:v4.37.0\",\n" ++
    "  \"contractions\": [\n" ++ casesJson ++ "\n  ],\n" ++
    jsonTiledLayout ++ ",\n" ++
    jsonXorSwizzle ++ ",\n" ++
    jsonMaskedTail ++ ",\n" ++
    jsonKernelGuardSchedule ++ ",\n" ++
    jsonRelTaylorBug2 ++ "\n" ++
    "}\n"
  IO.FS.writeFile outPath body
  IO.println s!"Wrote {outPath} ({body.length} bytes, {canonicalGoldenCases.length} canonical contractions)"
