# Python layout

PvZRL's Python code is organized by responsibility:

| Path | Responsibility |
| --- | --- |
| `pvzrl/core/` | action/observation contracts, registry, lifecycle, fusion, rewards, and shared facts |
| `pvzrl/runtime/` | localhost bridge environment, SB3 adapter, and telemetry |
| `pvzrl/adventure/` | Adventure Generalist runner, curriculum/progression, and evaluation artifacts |
| `pvzrl/coach/` | assisted, human, and local stream-coach paths |
| `pvzrl/streamer/` | source adapters, commands, demonstrations, PPO/BC, cycles, and soak support |
| `pvzrl/gui/` | Tk control-center application and focused view/process/config helpers |
| `pvzrl/cli/` | training/evaluation CLI implementation |
| `pvzrl/testing/` | bridge-free synthetic support shared by tests and benchmarks |
| `tests/` | pytest suite and immutable fixtures |
| `tools/` | standalone synthetic benchmarks and operator utilities |

The small scripts directly under `python/` are compatibility launchers. Existing
commands such as `python .\python\train_ppo.py` and
`python .\python\pvzrl_gui.py` remain valid; new code should import from the
`pvzrl` package instead of the launchers.

Run bridge-free verification from the repository root:

```powershell
python -m compileall -q python
python -m pytest -q
```

