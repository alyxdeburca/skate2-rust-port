# Automated & Agent Testing Guide

This guide documents the layered test harness (`tools/agent_test_suite.py`, `--test-script`,
`SKATE2_TEST_INVARIANTS`, and `SKATE2_TEST_EVENTS`) for validating `skate2-rust-port`
locally and on Google Cloud Run.

## Quick start

Zero-asset gate (lint, unit tests including Lavapipe GPU PostFX on headless Linux, and live
`skate2-server` E2E checks):

```sh
python3 tools/agent_test_suite.py --suite l0,server --report-dir .scratch/report
```

Full run with local retail/debug game data (`SKATE2_GAME_ROOT`) and an optional copied career
profile (`--source-save`):

```sh
python3 tools/agent_test_suite.py \
  --suite all \
  --game-root "$SKATE2_GAME_ROOT" \
  --source-save /path/to/SKATER.P \
  --skate2-pc dist/linux/skate2-pc \
  --skate2-server dist/linux/skate2-server \
  --report-dir .scratch/report
```

Every test that can write saves creates a fresh temporary `SKATE2_SAVE_ROOT` and verifies
that any source profile passed via `--source-save` has an identical SHA-256 before and after.

## Suites

| Suite | Requires `SKATE2_GAME_ROOT` | What it verifies |
| --- | --- | --- |
| `l0` | No | `unsafe_code = "forbid"` check, `cargo clippy -p skate2-pc --no-deps`, crate unit tests (`skate2-formats`, `skate2-xma`, `skate2-audio`, `skate2-net`, `skate2-symbols`, `skate2-update`, `skate2-server`, `skate2-pc` with Vulkan/Lavapipe, `skate2-core`). |
| `server` | No | Spawns real `skate2-server`: bind validation, `--item-cache-mb 0`/invalid handling, `badwords.txt` load & hot-reload, malformed UDP datagram resilience, and `--update` dev-build safety. |
| `l1` | Yes | Built-in real-data probes (`--check-data`, `--probe-archives`, `--probe-world-stream`, `--probe-robs-park-resident`, `--inventory-*`, `--material-census`). |
| `l2` | Yes | All `tools/test_scenarios/*.scenario` runs with `SKATE2_TEST_INVARIANTS=1`, `SKATE2_TEST_EVENTS` JSONL verification, and PNG non-blank capture checks. |
| `l3` | Yes | End-to-end feature journeys: main menu roundtrip, display settings, Edit Skater, map teleport, Ollie/Push/OffBoard demos, Party Play setup, and Career Replay MP4/photo export. |
| `l4` | Yes | Multi-client online lockstep check (`skate2-pc --server` + 2 clients + `SKATE2_DIAGNOSTIC_NET` impairment + `tools/online_diverge.py`). |
| `l5` | Yes | Seeded pad fuzzing (`SKATE2_DIAGNOSTIC_FUZZ`) and Linux stale-`WAYLAND_DISPLAY` X11 fallback check. |

## Runtime harness (`apps/skate2-pc/src/test_harness.rs`)

- `--test-script <path>` (or `SKATE2_TEST_SCRIPT=<path>`): runs a deterministic plain-text
  scenario with `--live-skating`.
- `SKATE2_TEST_INVARIANTS=1`: fails fast if gameplay position becomes `NaN`/`Inf`, falls
  below `min_y`, or stalls while focused.
- `SKATE2_TEST_EVENTS=<path.jsonl>`: writes per-tick JSONL state/position records plus a
  final `summary` or `violation` record.

Supported scenario directives:

```text
start gameplay | main-menu
max_ticks <u64>
invariants [finite_position=true|false] [min_y=<f32>|none] [max_stall_ms=<u64>|none]
pad <start>..<end> [buttons=0x1000] [lt=0] [rt=0] [lx=0] [ly=0] [rx=0] [ry=0]
capture <tick>
fullscreen <tick>
main_menu <tick>
travel <tick> <x> <y> <z> <yaw>
teleport <tick> <x> <y> <z> <on_board:0|1> <yaw>
assert_min_ticks <u64>
assert_action_seen <u32>
assert_physical_seen <u32>
assert_position_moved <f32>
```

## Parallel sharding on Google Cloud Run

`tools/agent_test_suite.py` reads `CLOUD_RUN_TASK_INDEX` and `CLOUD_RUN_TASK_COUNT`
automatically (or `--shard-index` / `--shard-count`), writing `report.json` and `junit.xml`
per shard. Execute a Cloud Run Job with `--tasks=N` to fan out suites or fuzz seeds in
parallel.
