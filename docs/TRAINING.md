# Training and evaluation

The historical runs used Python 3.10.12, ML-Agents 1.1.0, PyTorch
2.1.1 with CUDA 12.1, Unity 6000.4.1f1, and ML-Agents for Unity 4.0.3.
The Windows launchers use the active Python environment and request CUDA.

## Baseline: Targeted GAIL plus wait-to-start BC

Run from the repository root in Windows CMD after activating the Python
environment:

~~~bat
scripts\train_vr_v7_risk115_rear2_gail_then_ppo.cmd gail
scripts\train_vr_v7_risk115_rear2_gail_sampling100k.cmd targeted
scripts\train_vr_v7_risk115_rear2_gail_wait_bc100k.cmd
~~~

Each continuation checks the previous phase's receipt, actor export and
checkpoint. Start with no prior runs in the local `results/` directory and
run the phases in order.
The optional `ppo` phase from the first launcher is a separate experiment,
not a Baseline phase. Append `--check-only` for preflight without starting
Unity or training; later checks still require the preceding phase's artifacts.

The launchers expect these local inputs, none of which belong in Git:

- `TrainingData/ImitationVRV7Risk115_51_20261115/`: the verified 41/5/5
  train/validation/test split, its manifest, samples, and associated
  source material used by the sampling code.
- `Builds/CrossingVRV7Risk115Rear2/`: the complete Windows Mono player,
  including its executable and matching runtime files.

## V1: Sidewalk BC plus Facing Recovery

The historical V1 trainer verifies the exact frozen Baseline checkpoint,
its ONNX export, and `phase_pipeline.json` under
`Baselines/Risk115_GAIL_WaitBC100k/`. It also verifies that the Rear2 build
and dataset match that receipt. A new run or rebuilt Windows binary is not
guaranteed to have those hashes. Use the original authorized copies if you
are reproducing the frozen V1; do not disable those checks.

~~~bat
scripts\train_vr_v7_risk115_sidewalk_bc200k.cmd --check-only
scripts\train_vr_v7_risk115_sidewalk_bc200k.cmd
~~~

The config says `ppo` because ML-Agents' PPO class advances the rollout
and checkpoint clock. The launcher replaces the update path with
demonstration-only BC and rejects PPO gradient updates. The V1 evaluator
uses measured movement for normal turning, maintains facing on backsteps,
and enables Facing Recovery with a zero minimum move distance.

## Common100

Supply a compatible ONNX model and the matching Windows players. Each
player directory must also contain its `_Data` folder. The Baseline uses
`CrossingVRV7Risk115Rear2` for normal traffic and
`CrossingVRV7Risk115NearTrafficEval` for near traffic. `--facing-recovery`
uses `CrossingVRV7Risk115FacingRecoveryEval` for both.

~~~bat
scripts\test_vr_v7_risk115_benchmark100.cmd "C:\path\to\baseline.onnx" --check-only
scripts\test_vr_v7_risk115_benchmark100.cmd "C:\path\to\baseline.onnx"
scripts\test_vr_v7_risk115_benchmark100.cmd "C:\path\to\v1.onnx" --facing-recovery
~~~

Common100 includes 60 ordinary and 40 near-traffic cases. Reports count
success, collision, out of bounds, timeout and fall separately. A comparison
on different evaluator builds measures the **policy and motor together**.
For a policy-only comparison, pass both models through the same evaluator.
