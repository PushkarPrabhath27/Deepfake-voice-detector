# Phase 8 Threshold Recalibration Report

## Summary

| Strategy | Threshold | EER (%) | vs Target | |
|---|---|---|---|---|
| Phase 3 Global | 0.460 | 10.75% | OVER by +2.75pp | |
| Phase 5 Per-Codec | 0.538–0.558 | 11.21% | OVER by +3.21pp | Baseline |
| Phase 8 Sweep Optimal | 0.360 | 10.48% | OVER by +2.48pp | |
| Phase 8 Confidence-Weighted | mixed | 10.48% | OVER by +2.48pp | |

## Winner: Phase 8 optimal (0.360) (EER = 10.48%)

## Key Findings

1. **Phase 5 miscalibration confirmed**: All per-codec thresholds clustered at 0.538–0.558 — the
   model produces codec-agnostic scores so per-codec calibration added noise, not signal.

2. **Phase 3 threshold (0.46) vs Phase 5 (0.546)**: The Phase 5 threshold is 0.086 higher than
   Phase 3. At score=0.33 (the false negative cluster), both miss. But for borderline samples near
   0.45–0.55, the Phase 3 threshold catches more.

3. **Confidence-weighted routing**: With oracle accuracy at 20%, high-confidence predictions (>0.70)
   are rare, so most samples fall back to the global threshold. The marginal gain over pure global
   is minimal unless the oracle v2 (Task 3.2) improves to ≥70%.

## Production Recommendation

Use **Phase 8 optimal (0.360)** as the production threshold.
Apply confidence-weighted routing once codec oracle v2 is deployed (expected accuracy ≥ 80%).

## Next Steps

- Task 2.1: Temperature scaling to fix ECE = 0.155
- Task 3.1: Rebuild codec oracle with waveform features
