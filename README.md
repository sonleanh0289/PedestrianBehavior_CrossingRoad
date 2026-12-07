# Human Crossing: Risk115 Baseline and V1

This source-only repository contains the two reference pedestrian policies'
training recipes and the Unity source for their crossing scenarios.

| Reference | Recipe | Simulation |
| --- | --- | --- |
| Baseline | GAIL from scratch (1M steps), then Targeted GAIL (100k), then Targeted GAIL with paired wait-to-start BC (100k) | Rear2 motor |
| V1 | Sidewalk BC (200k) initialized from the frozen Baseline actor; no PPO or GAIL updates in this phase | Rear2 for training, Facing Recovery for V1 evaluation |

Both use the ML-Agents behavior **PedestrianMultiVehicle115RiskV7**:
115 observations and eight continuous actions. The geometric forecast-risk
feature is part of that observation contract. The separate learned
Perception reward layer is not distributed.

- [Training and Common100 evaluation](docs/TRAINING.md)
- [Unity source overlay and required assets](unity/README.md)

## What is not included

Participant recordings, demonstrations, derived datasets, reset catalogs
derived from demonstrations, model weights/checkpoints, results, build
binaries, VR recording/replay scenes, third-party art, and SDKs are not
included. A fresh clone is not a standalone Unity project. You can inspect
the source and run the asset-independent Python tests without private inputs.

## Quick verification

Use Python 3.10 in an isolated environment:

~~~powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tools -p "test_*.py"
~~~

Tests that require the original private dataset skip when it is absent.
Do not add missing data, weights, credentials, or builds to Git.
