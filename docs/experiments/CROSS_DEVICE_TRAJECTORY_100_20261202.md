# Cross-device trajectory grounding set (2026-12-02)

This experiment replaces page-only retrieval as the primary supplementary
evidence for OmniTransfer. It evaluates a recorded action on a source device
against the corresponding target UI state on a different device profile. The
unit is a source-state, target-state, and action triple, so a successful row
requires node-level localization rather than page identity alone.

## Provenance and protocol

The dataset reuses successful source and target RunLogs already present in the
canonical checkout. Source traces are from `OmniFlowSourceSmall` with seed 111.
Target traces are successful OmniFlow runs on the three current target roles.
The source and target traces are joined only when they have the same task name.
Action sequences are aligned in order with a deterministic dynamic-programming
alignment over action type. `click`, `long_press`, and `input_text` rows are
retained when both sides have a point action and a valid UI node under that
point. The target node hit by the recorded target point is the silver label.

The resulting candidate pool contains 312 rows from 45 tasks. The fixed primary
set contains 100 rows from 39 tasks, with role quotas of 34 Standard, 33 Fold,
and 33 Tablet. Selection is performed before matcher scoring by role and task
round-robin, then filled with a maximum of five rows per task where available.
The set contains 96 click and 4 long-press rows. It covers 11 package-level app
identities, including system settings, calendar, contacts, camera, Markor,
OpenTracks, clock, and expense applications.

Labels are currently `silver_raw_step_aligned` rather than human-reviewed gold.
The source and target XML are retained for every row. Screenshots are optional
inputs to the runtime because many historical RunLogs retain object crops and
XML after full screenshots were cleaned. Six of the 100 primary rows have both
full screenshots available, so the reported run is explicitly an XML-only
grounding evaluation and does not claim a multimodal re-measurement.

The manifest and row-level provenance are stored in
`data/runtime/validation/20261202-cross-device-100/`:

- `manifest.json` records the selection and label contract.
- `pairs.jsonl` is the fixed 100-row primary set.
- `candidate_pairs.jsonl` is the complete 312-row audit pool.
- Each row records source/target RunLog hashes, source/target XML hashes,
  action indices, and the source of the silver correspondence.

## Offline results

All methods use the same parsed target candidate set and the same silver target
node. OmniTransfer uses the canonical V10 runtime and checkpoint
`3b783ed113fc37397e2f092d133e970ec36bdbf0d26e262d9273389e4729d16f`.

| Set / method | Top-1 | Top-3 | Top-5 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| 100 rows, OmniTransfer V10 | 63.0% | 76.0% | 80.0% | 100.0% |
| 100 rows, layout scaling | 58.0% | 74.0% | 76.0% | 100.0% |
| 100 rows, resource-id equality | 55.0% | 55.0% | 55.0% | 60.0% |
| 100 rows, text/content-desc equality | 23.0% | 23.0% | 23.0% | 26.0% |
| 312-row pool, OmniTransfer V10 | 67.95% | 77.88% | 82.69% | 100.0% |
| 312-row pool, layout scaling | 50.64% | 70.83% | 78.85% | 100.0% |
| 312-row pool, resource-id equality | 43.91% | 43.91% | 43.91% | 53.21% |
| 312-row pool, text/content-desc equality | 33.01% | 33.01% | 33.01% | 39.10% |

On the fixed 100-row set, the learned matcher improves Top-1 by 5.0 points
over normalized layout scaling and by 8.0 points over resource-id equality.
The complete candidate pool gives a larger 17.31-point Top-1 margin over
layout scaling. Mean canonical matcher call time is 47.0 ms on the local CPU
for the 100-row set and 46.3 ms for the 312-row pool. These are offline graph
inference times and exclude device observation, action dispatch, Planner calls,
and official validation.

## Interpretation and limits

This set is stronger evidence for action grounding than PAPT page retrieval
because every row has an action-level target and the device roles are balanced.
It remains a derived benchmark, however. The source and target traces were
previously collected for AndroidWorld success runs, and the labels are not yet
manually reviewed. It must therefore be described as a reusable cross-device
trajectory audit, not as a new independent AndroidWorld success-rate result.

The archived `get_x` fixture is kept as a separate stress test. It contains
212 silver rows from Gmail, Google Dialer, Microsoft To-Do, Telegram,
TripAdvisor, Twitter, Uber Eats, and YT Music. A fresh XML-only V10 pass on
that fixture obtains 44.34% Top-1 node match and 54.25% target-bounds hit,
below the archived fixed-coordinate node match of 64.15%. This negative result
is not promoted to the headline table. It exposes a real transfer limitation
under a different XML schema and application distribution and should guide the
next OmniTransfer iteration rather than be hidden by the easier 100-row set.

## Paper-ready insertion

We add a cross-device trajectory-grounding evaluation that complements page
retrieval. The benchmark contains 100 fixed source--target action pairs from
39 tasks and three target device profiles, balanced across Standard, Fold, and
Tablet. Labels are obtained from the target action point in the successful
target trace and are retained as silver labels pending manual review. On this
set, OmniTransfer reaches 63.0/76.0/80.0% Top-1/3/5, compared with
58.0/74.0/76.0% for normalized layout scaling and 55.0/55.0/55.0% for
resource-id equality. On the full 312-row candidate pool, OmniTransfer reaches
67.95% Top-1 versus 50.64% for layout scaling. The canonical V10 matcher takes
46--47 ms per XML-only query on a local CPU. These results measure action
localization, while AndroidWorld official validation remains the separate
task-level measure.

