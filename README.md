# PvZRL

PvZRL is a local Windows reinforcement-learning and automation system for `PlantsVsZombiesRH`. A MelonLoader C# bridge exposes structured Unity state on localhost; Python builds a Gymnasium environment and trains/evaluates a MaskablePPO Adventure policy.

Adventure Generalist is the sole maintained training and evaluation path. Legacy fixed/specialist mode was removed during the repository refactor.

## Maintained contract

| Item | Value |
| --- | --- |
| Model family | `ppo_adventure_generalist_14slot_identity_full_v2` |
| Run modes | `adventure_generalist_14slot_train`, `adventure_generalist_14slot_eval` |
| Action mode | `adventure_14slot_identity_full_v2` |
| Actions | 841: wait `0`, placement/fusion `1..840` |
| Decoder | `seedslot14x60_padded6x10_plus_wait_v2` |
| Observation | `adventure_14slot_identity_full_v2`, shape `(4364,)` |
| Board/capacity | fixed 6x10 model board, 14 identity slots; five-lane boards are padded |
| Initial loadout | `SunFlower,SunFlower,Peashooter,Peashooter` |
| Full Adventure | levels 1 through 50; fresh v2 training is required |

The action and observation spaces never resize with the current seed bank or live board height. Inactive slot blocks and the padded sixth row on five-lane boards remain encoded and masked. The historic v1 701-action/4,297-observation checkpoint is intentionally incompatible with this v2 contract, so it cannot be resumed or evaluated here.

## Features

- Adventure Generalist fresh training, compatible resume, and evaluation
- strict startup identity validation across wrapper, bridge, profile, UI, and gameplay
- unlock-aware seed curriculum and pure frontier/replay progression reducer
- one cached legality pipeline shared by policy, coaches, diagnostics, and execution
- tile-scoped known and runtime-probed fusion with recursive identity/reward tracking
- additive reward components, episode metrics, TensorBoard, live status, and watchdog bundles
- Twitch EventSub / YouTube Live Chat Streamer Mode V1 with strict FIFO commands, intervention-aware PPO, masked behavior cloning, autonomous evaluations, and protected BASELINE/CURRENT/BEST checkpoints
- a Tk control center for Generalist train/resume/eval, first-class Streamer V1, runs/models, diagnostics, settings, and explicitly separate local coach tools
- localhost-only Unity bridge with bounded request ownership/deadlines and reset/UI operations
- bridge-free Python tests, deterministic C# lifecycle harness, and synthetic benchmarks

Streamer Mode is a read-only Twitch/YouTube input integration, not a hosted service or public game endpoint. The game bridge still binds to `127.0.0.1` by default.

## Requirements

- Windows
- a prepared Python environment with packages from `requirements-ppo.txt`
- the bundled `PlantsVsZombiesRH`/MelonLoader assemblies for bridge builds and live use
- workstation Visual Studio/.NET paths expected by the bridge scripts

Check the active Python environment:

```powershell
python .\python\train_ppo.py --check-deps
```

## Bridge-free verification

```powershell
python -m compileall -q python
python -m pytest -q
```

Validate the v2 contract before starting a fresh run:

```powershell
python .\python\train_ppo.py `
  --config configs\ppo_adventure_generalist_full_v2.json `
  --metadata-dry-run
```

Expected model contract: 841 actions and observation `(4364,)`. A CPU model-load check becomes available after the first v2 checkpoint is trained.

## Bridge build

```powershell
.\scripts\build_bridge.ps1
.\scripts\test_bridge_lifecycle.ps1
```

The build regenerates `src/PvZRLBridge/GeneratedPlantRegistry.cs` from `configs/plant_registry.json` and writes `src/PvZRLBridge/bin/Release/net6.0/PvZRLBridge.dll`.

`build_bridge.ps1 -CopyToMods` changes the installed game. Record the installed DLL hash first and restore or explicitly accept the result after protected live testing.

## Fresh training

Live commands are stateful. Select the intended profile and place the game at a clean Adventure boundary first.

```powershell
python .\python\train_ppo.py `
  --config configs\ppo_adventure_generalist_full_v2.json `
  --adventure-generalist-train `
  --run-dir runs\manual_generalist\fresh `
  --quick-wait --wait-gameplay-ready
```

## Resume

Resume loads a compatible Generalist model and must write to a different destination:

```powershell
python .\python\train_ppo.py `
  --config configs\ppo_adventure_generalist_full_v2.json `
  --adventure-generalist-train `
  --resume-model-path runs\manual_generalist\fresh\model.zip `
  --run-dir runs\manual_generalist\resume `
  --quick-wait --wait-gameplay-ready
```

## Evaluation

```powershell
python .\python\train_ppo.py `
  --config configs\ppo_adventure_generalist_full_v2.json `
  --adventure-generalist-eval `
  --model-path runs\manual_generalist\fresh\model.zip `
  --run-dir runs\manual_generalist\eval `
  --quick-wait --wait-gameplay-ready
```

Evaluation performs masked inference and Adventure progression orchestration; it does not update or overwrite the source model.

Every evaluation also writes a collision-free `evaluations/<evaluation-id>/` directory with append-only episode JSONL, a versioned aggregate summary, exact checkpoint identity, and policy-versus-infrastructure termination labels. See [Adventure evaluation and runtime observability](docs/EVALUATION_AND_OBSERVABILITY.md) for single-level/sweep setup, metric definitions, checkpoint comparison, and live-status schema v2.

## Streamer Mode V1

Streamer Mode layers viewer-controlled interventions and behavior cloning onto the same Adventure Generalist trainer and evaluator. A single source-neutral runtime accepts Twitch EventSub, YouTube Live Chat, or deterministic local input, then uses the same bounded FIFO, two-second opportunity cadence, and canonical action/mask/fusion path. Viewer transitions change the game and enter the bounded demonstration dataset, but never masquerade as policy actions in the PPO rollout.

After training a v2 baseline, copy/edit the full-Adventure environment-variable-name example and set the real Twitch values only in the process environment:

```powershell
python .\python\train_ppo.py `
  --config .\configs\streamer_full_v2.example.json `
  --streamer-v1 `
  --run-dir .\runs\streamer_v1\live `
  --live-status-path .\runs\streamer_v1\live\live_status.json `
  --quick-wait --wait-gameplay-ready
```

The default loop evaluates the newly trained configured v2 baseline, trains for exactly 25,000 policy-generated steps with Twitch + BC, evaluates 50 autonomous episodes, compares against baseline/previous/BEST, then continues from CURRENT. Adventure levels are handed forward sequentially and validated against live profile/UI/bridge identity. OBS and all process/game startup remain manual.

Read [Streamer Mode V1](docs/STREAMER_MODE.md) for authentication, commands, privacy, PPO/GAE semantics, artifacts, recovery, known evaluation limitations, and six-hour endurance instructions.

## Dashboard

```powershell
python .\python\pvzrl_gui.py --live-status-path runs\live_status.json
```

The Tk control center has persistent pages for Dashboard, Training, Evaluation, Streamer, Runs & Models, Diagnostics, Local Coach, and Settings. Training, evaluation, and Streamer V1 forms validate before launch and show the exact backend command. Runs & Models indexes metadata and artifact provenance for an explicit operator selection; it never silently chooses a "latest" model. Streamer selects Twitch, YouTube, or mock input and shows phase, queue/outcome counters, PPO/BC state, model roles, Adventure state, redacted platform health, and privacy-safe event history.

The GUI is generalized around the fixed 6-row x 10-column, 14-slot Full-Adventure contract. It launches `train_ppo.py` child processes and reads canonical status/artifacts; it does not call the bridge directly or create another gameplay truth. Twitch and YouTube fields store environment-variable names and readiness only. Credential values are never displayed or saved. The local assisted/crowd-coach page is a separate legacy-compatible local input surface, not Streamer V1.

See [GUI control center](docs/GUI.md) for page ownership, launch workflows, compatibility checks, artifact provenance, lifecycle behavior, and status-source details.

## Architecture

```mermaid
flowchart LR
    CLI["Generalist CLI / JSON"] --> Resolver["ConfigResolver"]
    Resolver --> Runner["train_ppo"]
    Sources["Twitch / YouTube / mock source"] --> FIFO["strict parser + bounded FIFO"]
    FIFO --> Runner
    Runner --> PPO["AdventureGeneralistTrainingEnv / evaluation"]
    PPO --> Env["PvZMaskedPPOEnv + PvZGymEnv"]
    Env --> Demo["bounded demonstrations + masked BC"]
    Env --> Bridge["localhost C# bridge"]
    Bridge --> Game["Unity game"]
    Env --> Artifacts["metrics / status / diagnostics / checkpoints"]
    Artifacts --> GUI["Tk dashboard"]
    Coach["local coach files"] --> PPO
```

## Repository map

| Path | Purpose |
| --- | --- |
| `python/train_ppo.py`, `python/pvzrl_env.py`, `python/pvzrl_gui.py` | Stable command launchers for training, bridge utilities, and the dashboard |
| `python/pvzrl/core/` | Action/observation contracts, registry, lifecycle, fusion, rewards, and shared facts |
| `python/pvzrl/runtime/` | Bridge environment, Gymnasium/MaskablePPO adapter, and telemetry |
| `python/pvzrl/adventure/` | Generalist training wrapper, pure progression, evaluation transitions, and artifacts |
| `python/pvzrl/coach/` | Assisted, human, and local stream-coach integrations |
| `python/pvzrl/streamer/` | Stream sources, FIFO commands, interventions, demonstrations, PPO/BC, and cycle orchestration |
| `python/pvzrl/gui/` | Tk control center, validated commands, process/status handling, views, and artifact indexing |
| `python/pvzrl/cli/` | Canonical training/resume/evaluation CLI implementation |
| `python/tests/` | Bridge-free pytest suite and contract fixtures |
| `python/tools/` | Synthetic benchmarks and operator utilities |
| `src/PvZRLBridge/` | MelonLoader bridge and Unity operations |
| `configs/ppo_adventure_generalist_full_v2.json` | Canonical full-Adventure run configuration |
| `configs/streamer_full_v2.example.json` | Safe Full-Adventure Streamer example with environment-variable names only |
| `scripts/` | Bridge generation/build/harness/benchmark scripts |
| `docs/` | Architecture, configuration, operations, learning, and refactor evidence |

## Benchmarks

```powershell
python .\python\benchmark_hotpaths.py --samples 50 --rounds 5 --json-out runs\benchmarks\manual_python.json
.\scripts\benchmark_bridge_observation.ps1 -OutputPath runs\benchmarks\manual_bridge.json
python .\python\pvzrl_streamer_soak.py --duration-hours 6 --report-path runs\streamer_soak\six_hour.json
```

The Python benchmark and Streamer soak are synthetic. They do not measure Unity, Twitch/YouTube delivery, network latency, live rollout SPS, or complete Tk rendering.

## Documentation

- [Agent operating guide](AGENTS.md)
- [GUI control center](docs/GUI.md)
- [Configuration](docs/CONFIGURATION.md)
- [Adventure evaluation and runtime observability](docs/EVALUATION_AND_OBSERVABILITY.md)
- [Evaluation and observability engineering report](docs/EVALUATION_OBSERVABILITY_REPORT.md)
- [Full-Adventure v2 migration and live evidence](docs/FULL_ADVENTURE_V2.md)
- [Streamer Mode V1](docs/STREAMER_MODE.md)
- [Removal inventory](docs/FIXED_MODE_REMOVAL_INVENTORY.md)
- [Refactor plan](docs/REFACTOR_PLAN.md)
- [Refactor report](docs/REFACTOR_REPORT.md)

## Safety and evidence

- Treat models, profiles, installed DLLs, and ignored run artifacts as user data.
- Never overwrite a resume/evaluation source checkpoint.
- Do not force Adventure progression when identity evidence disagrees.
- Do not put Twitch tokens, viewer-hash secrets, raw viewer identities, or raw chat in repository artifacts.
- Streamer evaluation is autonomous and sequential across live Adventure progression; it is not a same-level controlled comparison.
- The bridge/game is final placement/fusion authority.
- A metadata load is not a live-game test; a process start is not a rollout; a synthetic benchmark is not live performance.
- Preserve inspectable `blocked_reason`, rejection, timeout, reset, fusion, and reward evidence instead of summarizing failures away.
