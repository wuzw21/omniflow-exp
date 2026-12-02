# Function and cloud-device evidence (2026-12-02)

## Function evidence from existing successful episodes

The local checkout contains 126 successful OmniFlow target episodes on the
current Standard, Fold, and Tablet roles with explicit Function execution
evidence. This is a cached audit of existing RunLogs, not a new formal matrix
rerun. All 126 rows passed the AndroidWorld official validator; the physical
phone condition remains unverified.

| Condition inside the successful episodes | Rows | Mean model calls | Mean tokens | Mean fallback steps | Mean execution ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Function replay actions succeeded | 80 | 4.76 | 19,440 | 0.18 | 51,079 |
| Function replay failed, Planner fallback recovered | 46 | 5.78 | 25,814 | 3.78 | 78,324 |
| All rows | 126 | 5.13 | 21,767 | 1.49 | 61,025 |

The Function fast path is therefore present in 80/126 successful episodes
(63.5%). The 46 recovery rows are important. They show that a successful task
does not imply successful replay, and their additional fallback work increases
model calls, tokens, and execution time. This is the mechanism-level result to
report alongside the overall task success rate. It must not be converted into a
claim that OmniFlow is faster on every successful task.

The detailed rows and hashes are in
`data/runtime/validation/20261202-function-audit/e2e_function_audit.jsonl` and
`e2e_function_audit_summary.json`.

## Function store cost

The current source-memory inventory contains 104 accepted Stores, 104
agent-visible Functions, and 1,023 Function steps. A fresh local benchmark of
the maintained `FunctionStore` implementation gives a 2.48 ms median and
10.10 ms P95 to load one Store, and a 0.00050 ms median and 0.00054 ms P95 for
`list_functions` after warm-up. This benchmark excludes page encoding, transfer,
Planner inference, device I/O, and validation. It is a lookup/storage result,
not an end-to-end Function latency claim.

## Cloud-device 1:1 comparison status

The 4090 cloud emulator infrastructure is operational with Standard, Fold, and
Tablet AVDs and the canonical OOB APK. A ten-task fixed-replay smoke was
executed through the official AndroidWorld lifecycle. It produced 0/10
official successes, with mean execution time 7.44 s and mean lifecycle time
10.47 s. This is direct-replay brittleness evidence, not an OmniFlow speedup
result.

The corresponding OmniFlow runs did not reach a valid model-backed episode.
The configured OpenAI-compatible endpoint returned `team_model_access_denied`
(401/403), before a usable Planner action sequence was produced. Therefore no
OmniFlow-versus-1:1 cloud timing or token-saving claim is promoted. The raw
smoke archive is `data/runtime/validation/20261202-cloud-e2e-10/`, whose README
records devices, tasks, excluded initialization cases, and the authentication
blocker.

## Next executable experiment

Once model access is restored, use the same task, parameters, target role,
evaluation seed, Store, and endpoint for paired `memory_off` and `memory_on`
runs. Alternate OFF/ON order per task to control warm-up. Record exclusive
`planner`, Function recall, page encoding, transfer mapping, OOB observe, OOB
act, UI stabilization, fallback, and validator wall time. Report both the full
official-success intersection and the successful Function-fast-path subset.
The latter is a mechanism analysis and cannot replace the full-system latency
comparison.

