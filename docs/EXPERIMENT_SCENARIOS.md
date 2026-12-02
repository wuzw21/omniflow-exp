# Adaptive experiment scenarios

This is the maintained coverage contract for supplementary experiments. It is
not a scheduler, source selector, result registry, or replacement for the
116-task × 15-cell formal table. All AndroidWorld execution uses the existing
`scripts/exp/run_androidworld.sh run` entry and explicit Memory/Source paths.
Software regressions use pytest under `tests/`; simulated Host/Transfer inputs
prove control flow only, never device success or learned mapping accuracy.

## Coverage and executable owners

| Scenario | Existing executable regression/evaluation | Required live evidence |
|---|---|---|
| Stable reuse | `tests/test_completion_verification.py` | Real Function actions and official success |
| Changed task values | `tests/test_function_render_binding.py` | Explicit source/target parameters, bound actions and validator |
| Phone/Fold/Tablet layout changes | canonical OmniTransfer ASE/PAPT evaluators; `tests/test_transfer_candidate_admission.py` | Correct target selection, per-attempt rejection/acceptance and task outcome |
| Multiple local Functions | `test_incomplete_local_function_can_route_to_second_local_function` | Actual independent selections in one task, not a prescribed Function sequence |
| Failure → Planner → same Function | `test_recovery_preserves_prefix_and_records_actual_reuse[resume_failed_step]` | Failed step, recovery actions, resume index, no repeated prefix |
| Failure → Planner → another Function | `test_recovery_preserves_prefix_and_records_actual_reuse[select_other_function]` | Different Function selected after failure and remaining goal completed |
| Failure persists after recovery | `test_failed_resume_stays_failed_and_never_dispatches_source_point` | Explicit rejection and zero source-coordinate dispatch |
| Resume arguments changed | `test_resume_argument_change_cannot_repeat_prefix_or_change_remaining_effect` | Rejection before dispatch and preserved existing effects |
| Online observation / content decisions | `test_online_observation_hides_complete_replay_and_keeps_safe_local` | Fresh content read by Planner; hidden full evidence not executed as a static script |
| Repeated operations | `test_authoring_harness_registers_one_repeated_function_with_three_calls` | Runtime-selected invocations and task-specific count, not source_calls replay |
| Pop-up/package recovery | `tests/test_checker_restore.py`, `tests/test_checker_lifecycle.py` | Actual interruption, Checker action, resumed flow; record not_triggered if absent |
| Function success / task failure | `test_successful_resume_does_not_override_official_rejection` | Separate execution and official completion facts |
| Memory OFF | `test_memory_off_uses_same_kernel_but_never_recalls_or_exposes_functions` | Same Store/model/Host/configuration, zero Function invocation |
| Reentry OFF | `test_reentry_ablation_keeps_same_planner_actions_and_completion_gate` | First Function failure followed by Planner-only execution |
| New task after recovery | `test_reentry_ablation_and_recovery_counters_reset_for_new_task` | New task state/counters without replaying old effects |
| Cancellation, retry, reconnect, unknown effect | `tests/test_invocation_protocol.py` | Physical-device action sequence, stale-session rejection and zero duplicate effects |
| Paired latency and recovery costs | `tests/test_wall_accounting.py` | Complete paired episodes, usage and reconciled exclusive time |

Executable regression entry (repository Python):

```bash
.venv/bin/python -m pytest -q tests
```

## Frozen supplementary workload

The initial workload is selected by task semantics, before inspecting the new
results: CameraTakePhoto (stable control), RecipeAddSingleRecipe (parameter
binding), SimpleSmsSendClipboardContent (online observation),
RecipeAddMultipleRecipes (repeated operations), and RecipeDeleteDuplicateRecipes
(content-dependent selection). They are scenario probes, not a replacement for
all 116 tasks or evidence that every interruption/branch actually occurred.

Targets remain Standard, Fold, and Tablet. Every task uses the explicit paths:

```text
data/androidworld/<TASK>/source/OmniFlowSourceSmall_seed111/runlog/current/run_log.json
data/androidworld/<TASK>/omniflow/OmniFlowSourceSmall_seed111/memory/current/store.json
```

Do not replace a failed task or choose a different historical Memory after
seeing its outcome. Verify task parameters from actual evidence: equal seeds
alone do not certify equality. The source-only small phone is never a target.

Asset qualification precedes mechanism claims. The initial legacy multi-recipe
Store contains a monolithic three-recipe Function, and the duplicate-deletion
Store exposes an observation-dependent workflow as static replay. Neither is
evidence of the current local-composition/online-observation contract. Preserve
the initial batch as historical evidence, re-author through `convert-memory`
into a new explicit immutable bundle, and freeze a new
batch identity before evaluating those mechanisms. Do not patch old Stores or
mix their results with the new authoring condition.

The first re-authoring attempt exposed an invalid semantic classification of
live-discovered record titles as task parameters; the prompt now distinguishes
predicate-based discovery from goal-supplied values. The duplicate-record
regression exercises the boundary: live inspection/comparison remains with the
Planner and only the selected-record deletion suffix is executable. The compiler
reports the exact occurrence, source step, and missing Agent-declared parameter
when a binding is incomplete; it still does not infer or fill bindings.

For SMS and duplicate deletion, `memory/adaptive_authoring_002/` is the reviewed
new bundle used by `adaptive-v3-20260913`. SMS exposes paste/send; duplicate
deletion exposes menu/delete/confirm. Both full workflows are hidden evidence.
The multi-recipe conversion timed out twice. A third attempt through the same
compiler wrapper with a 300-second offline authoring timeout completed all
three proposal attempts, but each omitted required source classifications.
`memory/adaptive_authoring_003/` therefore contains hidden evidence only, not
an accepted reusable inventory. No live repeated-composition result is claimed
for that task. Increasing offline waiting did not solve the long-source
authoring failure; online task and Planner deadlines were not increased.

## Experimental conditions

For each task, run the same three targets and explicit assets in this order:

| Condition | Memory | Reentry | Checker | Target seed |
|---|---|---|---|---|
| memory_off_1 | off | on | on | 113 |
| full_1 | on | on | on | 113 |
| full_2 | on | on | on | 113 |
| memory_off_2 | off | on | on | 113 |
| no_reentry | on | off | on | 113 |
| no_checker | on | on | off | 113 |
| no_reentry_no_checker | on | off | off | 113 |
| source_parameter_seed | on | on | on | 111 |

The first four runs use OFF/ON/ON/OFF ordering. Pair OFF1 with ON1 and OFF2
with ON2, preserving both replicates and clustering inference by task. The
seed-111 condition isolates target parameter generation relative to seed 113;
it still changes device/layout relative to the source and must not be labelled
same-device exact replay. Checker and reentry conditions only demonstrate the
mechanism if the relevant trigger actually occurred.

One concrete command, using the existing entry:

```bash
bash scripts/exp/run_androidworld.sh run \
  --task CameraTakePhoto --method omniflow --device all \
  --source-run-log data/androidworld/CameraTakePhoto/source/OmniFlowSourceSmall_seed111/runlog/current/run_log.json \
  --memory data/androidworld/CameraTakePhoto/omniflow/OmniFlowSourceSmall_seed111/memory/current/store.json \
  --function-memory off --function-reentry on --checker on --evaluation-seed 113 \
  --output data/androidworld/.archive/adaptive-supplement/memory_off_1
```

Change only the task's explicit paths and the condition's listed switches.
Keep supplementary output in its explicitly supplied archive subtree; it must
not replace the frozen paper's visible results. No separate launcher or
task-specific action script is used. Baseline without `--memory` is a distinct
configuration and is not this matched Memory ablation.

## Action-adaptation evidence

Explicit failure-input manifests can be replayed offline without starting a
device or dispatching an action. The batch helper preserves the caller's
manifest order and reports only observed mapping outcomes:

```python
import asyncio
from omniflow.transfer.failure_inputs import (
    replay_failure_inputs_batch,
    summarize_admission_operating_points,
    summarize_replay_results,
)

rows = asyncio.run(replay_failure_inputs_batch(
    ["/absolute/path/to/first.json.gz", "/absolute/path/to/second.json.gz"],
))
summary = summarize_replay_results(rows)
operating_points = summarize_admission_operating_points(
    rows, score_thresholds=[0.80, 0.90, 0.95], margin_thresholds=[0.0, 0.05]
)
```

The input list is explicit. The helper does not scan error pools, result
directories, or archives. A mapped result records the canonical Transfer
outcome, not a reviewed correctness label. Labels for false-accept and
false-reject analysis must come from reviewed correspondences or separate
evidence.
Operating-point coverage is a policy simulation over recorded scores. It does
not establish false-accept or false-reject rates until each accepted row has a
reviewed correspondence label.

Reuse the canonical OmniTransfer evaluation and its reviewed ASE/PAPT inputs.
`scripts/evaluate_association_depth.py` takes an explicit checkpoint, dataset,
split, device, and output; it performs inference evaluation, not training.
`scripts/evaluate_local_context_algorithm.py` evaluates explicit prepared
inputs/predictions. Do not introduce a second mapper or fall back to source
coordinates. Fixed-checkpoint inference ablation and retrained architecture
ablation are different experiments.

The current OmniFlow launcher does not expose alternate OmniTransfer
checkpoints/architectures for an end-to-end ablation. This remains **not
implemented at the E2E boundary**; existing canonical micro-benchmarks do not
close that gap. A new checkpoint condition must preserve the canonical matcher
interface, identify its own protocol and hash, and be validated before use.

## Evidence and analysis

## Limitation-to-evidence matrix

The following matrix turns the current method limits into executable evidence
without rerunning the full AndroidWorld suite for every change:

| Limitation | Offline evidence | Device evidence required | Acceptance output |
|---|---|---|---|
| Transfer rejection and score instability | Explicit `failure-inputs.v1` batch replay with V10 checkpoint; score/margin operating-point sweep | One paired task on each target profile | coverage, rejection reason, reviewed false-accept/false-reject |
| Structural replay does not imply semantic completion | Replay trace with an explicit completion result kept separate from mapping result | Official validator after Function completion | function success, official success, semantic gap |
| Stale or non-executable targets | Snapshot-bound candidate admission tests and recorded candidate evidence | Repeated UI transition and popup task | stale rejection, duplicate-dispatch count, fallback result |
| App/page workflow interruption | Deterministic recovery and resume regressions | Popup, login, loading, and repeated interruption tasks | fallback rate, resume index, recovered success |
| Cold-start and partial Memory coverage | Explicit source-coverage subsets and existing RunLogs | Target runs only for the frozen subset | success, reuse, model calls as coverage grows |
| App-version drift | Reviewed source/target page pairs with changed package/version metadata | Same task before and after app update | safe rejection, fallback success, re-authoring required |
| Full-task cost and latency | Existing paired metrics and offline trace accounting | OFF/ON paired episodes on the same device | execution time, model calls, tokens, recovery cost |
| Physical-device reliability | No offline substitute for device I/O | Real phone with installed OOB and app receipt | device identity, APK/version hash, operation/result evidence |

Offline rows must retain `label_status=reviewed|unknown`. A rejected mapping
is evidence of a rejection path, not proof that the target was absent or that
the top candidate was wrong. The device rows remain `pending_physical_device`
until the required real-phone operation has been observed.

## 2026-12-02 executed supplementary artifacts

The first action-level replacement for page-only PAPT evidence is documented in
`docs/experiments/CROSS_DEVICE_TRAJECTORY_100_20261202.md`. Its fixed 100-row
cross-device trajectory set is balanced over Standard/Fold/Tablet and is scored
with the canonical V10 matcher plus layout, resource-id, and text baselines.
The complete 312-row candidate pool is retained as an audit so the fixed set is
not the only reported result. Labels are silver raw-step alignments pending
manual review, and the run is XML-only when full screenshots are unavailable.

Function and cloud-device evidence is documented in
`docs/experiments/FUNCTION_AND_CLOUD_EVIDENCE_20261202.md`. The cached Function
audit separates successful fast-path replays from fallback-recovered episodes.
The 4090 ten-task smoke currently contains fixed-replay evidence only because
the configured model endpoint rejected the OmniFlow requests. No cloud
OmniFlow-versus-1:1 speedup is admitted until the paired model-backed runs
complete.

### 2026-11-07 emulator supplemental validation

The same `SystemBluetoothTurnOn` source Memory was exercised on the 4090
Standard AVD (`emulator-45562`, Android 13, 1440×3120) with OOB 0.6.1
(versionCode 7). The first fixed replay reached three successful OOB actions,
then failed before dispatch with `host_action_state_stale`; the official
validator result was 0/1. After the bounded resynchronization fix, all five
OOB actions returned success and the stale-state error disappeared, while the
official validator remained 0/1 because the replay did not turn Bluetooth on.
This separates physical dispatch reliability from task-semantic success.

The same target with the `mobimem_style` same-harness path then completed
Function recall despite a missing source Observation; it stopped before any
physical action because the configured Qwen3.6-Plus endpoint returned team
access denied (403). That row is an environment failure, not a method result.

The raw RunLogs and hashes are preserved under
`data/runtime/validation/20261107-oob-state-stale-4090/` and
`data/runtime/validation/20261107-recall-missing-source-4090/`. These are
emulator supplements, not formal paper cells; physical-phone acceptance stays
`pending_physical_device`.

The 4090 copy of the `SystemBluetoothTurnOn` Memory was also checked against
the canonical local bundle. Its `store.json` references five source states,
while the 4090 `transfer_states.json` contained only four. The canonical local
bundle contains all five states. The two `store.json` files had the same SHA256
(`89f5098d...d587a48`), while the state catalogs differed
(`b4f9d2f5...c6c92e2` locally and `3af9d2eb...14e04ea` on 4090). This is a
deployment-asset integrity failure and is kept out of method and Transfer
metrics. The remote checkout had unrelated dirty changes, so it was not
overwritten during validation. A formal rerun requires the canonical checkout
and its sibling state catalog to be synchronized as one explicit Memory
bundle.

### 2026-11-08 canonical Memory synchronization and rerun

The canonical `SystemBluetoothTurnOn` bundle was synchronized to the 4090
workspace before rerunning the task. The post-sync `store.json` SHA-256 is
`89f5091756068e1591e908c8d15994b42e78ac6681ce9231fbd6f7530d587a48` and the
`transfer_states.json` SHA-256 is
`b4f9d2f53b3589b106164016471a265e705bb31cf5e142d9d19fde5f7c6c92e2`. All
five Function references now resolve to five catalog states.

The first fixed-replay attempt timed out during the initial OOB observation
because the emulator Accessibility service was unbound after a process stop.
After rebinding the service, the repeat dispatched all five OOB actions and
reported no stale-state error. The official validator remained 0/1 and the
final observation contained a checked Bluetooth switch. A post-run device
query reported `settings get global bluetooth_on = 1`, so the validator sampled
before the setting settled. This is physical dispatch evidence with a
validator timing gap that requires a lifecycle stabilization fix before it can
count as official task success.

The OmniFlow rerun loaded the synchronized Store, recalled
`turn_bluetooth_on`, and recorded no missing-source-state exception. It issued
two Qwen3.6-Plus calls, then stopped with `team_model_access_denied` (HTTP
403) before any physical action. This remains an environment failure rather
than a method success or failure result.

The synchronized Memory, both rerun RunLogs, hashes, and offline snapshots are
stored under
`data/runtime/validation/20261108-systembluetooth-memory-sync-4090/`. The
offline snapshots reproduce 155 traces and 1004 steps, 29 V10 failure inputs,
137 stores with 1648 source-state references, and the same failure-side
coverage result. Physical-phone acceptance remains
`pending_physical_device`.

`diagnostics.function_resume.events` records actual fresh/resumed Function
invocations and whether a previous invocation failed. Event success means
execution completion, not semantic correctness. An event's trace interval
locates its action evidence. Unknown/missing historical counts remain null.

Use `src.experiment.performance_metrics.summarize_paired_experiments` with an
explicit frozen expected pair list and evidence-derived samples. Required
shared identities are task, real device, parameters, seed, model/endpoint,
source, code, Transfer, protocol, Store and transfer-state catalog. Strict
Memory ON/OFF must share both artifact hashes as well as the model. Preserve
condition-specific policy hashes with each source receipt. RunLog paths/hashes are analysis
inputs, not runtime selection indexes.

Report all planned/completed/failed/unreached/missing counts. Success latency
uses `execution_duration_ms`, never `duration_ms`. Report own success sets,
paired full system, paired fast path, and paired recovered successes separately.
Missing timing is not zero. Never classify an episode as fast path from only
its last Function's success when an earlier invocation failed.

The time ledger's exclusive components must reconcile to its owner. OOB RPC
includes transport/device work; it is not pure network or stabilization time.
Missing component/usage fields stay unknown. Root causes requiring a target
label or task-state oracle remain unverified until reviewed against evidence.

## Acceptance status

Software, canonical mapping evaluation, AndroidWorld emulator execution, and
physical-device acceptance are separate levels. Record every scenario as
passed / failed / not_run / not_triggered / pending_physical_device, with the
actual test or RunLog reference. Do not fill a live scenario with simulated
success. A successful camera run with no failure does not validate reentry.
Physical acceptance records device identity, installed APK version, code and
asset hashes, operations, results, and applicable restart/repeat boundaries.

The final 2026-09-13 implementation regression run passed 267 tests under
`tests/`. Stopped-invocation regressions ensure cancellation, deadline and
`effect_unknown` retain completed model usage and Function failure evidence,
while clearing the task-local diagnostic snapshot on exit. This does not infer
missing historical counters or change terminal control. Device acceptance of
the diagnostic fix remains pending physical-device validation.
Unrestricted pytest discovery also collected untracked vendor AutoDroid tests
and stopped on their unavailable `gym` dependency; that is not a passing run.
The checked 4090 targets are emulators with OOB 0.6.1 (versionCode 7), not
physical-device acceptance. Environment receipts and live results are kept
under `data/runtime/validation/adaptive-v2-20260913/` and the explicit batch
archive. SSH failure is transport evidence, not an AndroidWorld task outcome;
check the atomic RunLog and process completion before proceeding or retrying.

Four scenario tasks completed all eight conditions on all three targets: 96
episodes. The remaining 24 multi-recipe episodes are blocked on an accepted
authoring inventory. Nine runs using its legacy monolithic Store are retained
separately and do not validate current adaptive composition. The reviewed
duplicate-deletion Store produced an actual twice-invoked local Function with
official success on Standard; SMS on Fold produced mapping rejection followed
by Planner recovery and official success. No resumed or post-failure Function
invocation was observed in these batches: that live branch is `not_triggered`,
even though its deterministic regressions pass. The consolidated audit is
`data/runtime/validation/ADAPTIVE_SCENARIOS_20260913.md`.
