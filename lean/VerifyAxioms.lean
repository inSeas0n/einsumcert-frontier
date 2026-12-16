/-
EinsumCert v1.0.0 — Complete Public Axiom Audit (`#print axioms`)
Audits every public theorem across all 5 Pure-Init modules.
Expected axioms: strictly subset of `{propext, Quot.sound}` (ZERO `sorryAx`,
ZERO `Lean.ofReduceBool`, ZERO `Lean.trustCompiler`, ZERO `Classical.choice`).
-/

import EinsumCert

-- Module 1: NamedTensorIR
#print axioms EinsumCert.ShapeMap.positiveDims_of_bool
#print axioms EinsumCert.ShapeMap.numel_pos
#print axioms EinsumCert.ShapeMap.consistent_self
#print axioms EinsumCert.ShapeMap.consistent_symm
#print axioms EinsumCert.ShapeMap.disjoint_symm
#print axioms EinsumCert.envUpdate_comm
#print axioms EinsumCert.sumFin_swap
#print axioms EinsumCert.sumAxes_indep_factor_left
#print axioms EinsumCert.sumAxes_indep_factor_right
#print axioms EinsumCert.sumAxes_swap_disjoint
#print axioms EinsumCert.contract_comm
#print axioms EinsumCert.contract_assoc
#print axioms EinsumCert.expand_contract_comm
#print axioms EinsumCert.contract_expand_fresh_axis
#print axioms EinsumCert.permute_preserves_eval
#print axioms EinsumCert.permute_involution

-- Module 2: EGraphRewriteCert
#print axioms EinsumCert.validStep_sound
#print axioms EinsumCert.trace_preserves_denotation
#print axioms EinsumCert.validTrace_trans
#print axioms EinsumCert.contractionFlops_pos
#print axioms EinsumCert.costImprovement_preserves_semantics
#print axioms EinsumCert.bug1_hadamard_factorization_unsound
#print axioms EinsumCert.expand_collapse_unsound

-- Module 3: LayoutAlgebra
#print axioms EinsumCert.tiledLayout_inner_injective
#print axioms EinsumCert.tiledLayout_injective
#print axioms EinsumCert.tiledLayout_inBounds
#print axioms EinsumCert.bug3_stride_overlap_witness
#print axioms EinsumCert.xorSwizzle_involutive
#print axioms EinsumCert.xorSwizzle_injective
#print axioms EinsumCert.xorSwizzle_surjective
#print axioms EinsumCert.xorSwizzle_bank_distinct
#print axioms EinsumCert.non_pow2_xor_swizzle_collision
#print axioms EinsumCert.maskedTail_chunk_eq_exact
#print axioms EinsumCert.avx512_masked_dot_exact
#print axioms EinsumCert.bug4_unmasked_tail_corrupts

-- Module 4: ReassociationErrorAndSchedule
#print axioms EinsumCert.ExactRat.abs_nonneg
#print axioms EinsumCert.ExactRat.le_trans
#print axioms EinsumCert.ExactRat.abs_sub_symm
#print axioms EinsumCert.ExactRat.abs_add_le
#print axioms EinsumCert.ExactRat.add_le_add
#print axioms EinsumCert.reassociation_triangle_envelope
#print axioms EinsumCert.reltaylor_envelope_badge_sound
#print axioms EinsumCert.bug2_fp32_cancellation_witness
#print axioms EinsumCert.wf_implies_raw_drf
#print axioms EinsumCert.wf_implies_war_drf
#print axioms EinsumCert.wf_implies_full_pipeline_drf
#print axioms EinsumCert.canonicalSm89Schedule_wf
#print axioms EinsumCert.bug5_missing_war_barrier_race

-- Module 5: InhabitationAndRefinement
#print axioms EinsumCert.witness_named_ir_assoc
#print axioms EinsumCert.witness_egraph_trace_cost_drop
#print axioms EinsumCert.witness_tiled_layout_valid
#print axioms EinsumCert.witness_xor_swizzle_3bit
#print axioms EinsumCert.witness_avx512_k120_tail
#print axioms EinsumCert.witness_reltaylor_ec2
#print axioms EinsumCert.witness_kernelguard_sm89
