import EinsumCert

open EinsumCert

-- NEG-08 (BUG5): Must fail kernel elaboration (rc = 1).
-- Missing post-compute WAR barrier admits tLoad 1 = 1 <= tCompute 0 = 1.
theorem neg_08_missing_war_barrier_race :
    let badS : TileStageSchedule :=
      { tLoad := fun k => if k == 0 then 0 else 1,
        tBarrierRAW := fun _ => 1,
        tCompute := fun _ => 1,
        tBarrierWAR := fun _ => 1,
        numTiles := 2,
        sharedBytes := 8192,
        maxSharedBytes := 49152,
        blockThreads := 128,
        divergentReturnBeforeSync := false }
    badS.tCompute 0 < badS.tLoad 1 := by
  decide
