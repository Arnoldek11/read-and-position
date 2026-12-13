# Roadmap (solo)

Deadline per participant repos: **18 Dec 2026**. Verify on the submission page.
Rule: get a working end-to-end slice on **one match (1925299)** before scaling.

| # | Milestone | Target | Status |
|---|---|---|---|
| M0 | Scaffold, data layer, sync, orientation, reach model, tests | 29 Nov | ✅ done |
| M1 | Schema audit notebook (`00_schema_audit`), `docs/data_notes.md` complete | 30 Nov | ✅ done (29 Nov) |
| M2 | Feature table + tracking-only next-action model + baselines, LOMO over 20 matches | 3 Dec | ✅ done (29 Nov): top-1 0.453, see results_predict.md |
| M3 | Pose features + lead-time analysis + calibration (2 pose matches) | 6 Dec | ✅ done (30 Nov): +11 pts top-1 at 0.4 s, see results_pose.md |
| M4 | ETC: value(action) + completion that depends on defender positions | 8 Dec | ✅ done (30 Nov): pass AUC 0.86, xG AUC 0.74 (D-007) |
| M5 | Ghost defender, PVL, unseen/misplaced split, sensitivity grid | 12 Dec | ✅ done (30 Nov): see results_pvl.md |
| M6 | Hero figure, accuracy-vs-lead-time figure, README (≤ 1000 words), clean-clone test | 16 Dec | ✅ done (30 Nov): fresh clone → 50 tests pass, quick mode 2 min (data caches warm; threat fit 8 s uncached) |
| M6b | SkillCorner-style figures (2-panel hero, results + team panel, gallery), team view, coach paragraph | 13 Dec | ✅ done |
| M7 | Buffer + submit | 18 Dec | ⏳ |

Cut list if late (in order): HTML replay → simulated annealing → GNN → per-team zone tables.

## To verify on the submission page
- [ ] Deadline and submission format.
- [ ] Whether `opendata/aggregates/` (season physical) may be used as player priors.
