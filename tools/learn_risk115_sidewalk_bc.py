"""Actor-only wait/short-retreat BC continuation from the frozen Risk115 baseline."""
import json
from pathlib import Path
import sys

import numpy as np

from imitation_pipeline import load_dataset, load_warm_start, make_policy, sha256, verify_export, imitation_loss
from learn_bc_unity_steps import install_bc_only
from multivehicle_v7 import RISK_BEHAVIOR, RISK_MODE
from v7_sidewalk_bc import QUOTAS, MINIBATCHES, metrics, plan

BASELINE = Path("Baselines/Risk115_GAIL_WaitBC100k")
DATA = Path("TrainingData/ImitationVRV7Risk115_51_20261115")
EXE = Path("Builds/CrossingVRV7Risk115Rear2/CrossingVRV7Risk115Rear2.exe")
BASE_CHECKPOINT_SHA = "f8b86d2eb85c003cff128107bc0124a6a5f3569ef327cbbd1378afa8bd5e9e43"
BASE_ONNX_SHA = "7fbd5ef9e5d8211e5442562262c006e13129a40456a429b99fd6f1ab76e01bdb"
FULL_STEPS = 200_000
SMOKE_STEPS = 384


def demo_batch_sampler(groups, file_ids, seed):
    """Choose a trial uniformly within each group before sampling its rows."""
    rng = np.random.default_rng(seed)
    by_demo = {k: [rows[file_ids[rows] == i] for i in np.unique(file_ids[rows])] for k, rows in groups.items()}

    def draw():
        return np.asarray([rng.choice(by_demo[key][i]) for key, quota in QUOTAS.items()
                           for i in rng.integers(len(by_demo[key]), size=quota)], dtype=np.int64)
    return draw


def selection(validation):
    base = np.mean([group["movement_rmse_mps"] for group in validation.values()])
    false_stop = validation["ordinary"]["false_stop_fraction_on_moving_expert"]
    return float(base + .5 * (false_stop or 0.))


def main():
    from mlagents.trainers import learn
    from mlagents.trainers.model_saver.torch_model_saver import TorchModelSaver
    from mlagents.trainers.optimizer import torch_optimizer
    from mlagents.torch_utils import torch

    check, smoke = "--check-only" in sys.argv, "--smoke-test" in sys.argv
    sys.argv = [a for a in sys.argv if a not in ("--check-only", "--smoke-test")]
    options = learn.parse_command_line()
    env, ckpt = options.env_settings, options.checkpoint_settings
    root = Path(ckpt.write_path)
    expected = "risk115_sidewalk_bc_smoke_01" if smoke else "vr_v7_risk115_sidewalk_bc200k_01"
    results_root = Path("TestResults/Risk115SidewalkBC" if smoke else "results").resolve()
    if (ckpt.resume or ckpt.force or ckpt.initialize_from or ckpt.inference or ckpt.run_id != expected or
            root.exists() or root.resolve().parent != results_root or not env.env_path or
            Path(env.env_path).resolve() != EXE.resolve() or not EXE.is_file() or env.env_args or
            env.num_envs != 1 or env.num_areas != 1 or options.environment_parameters or set(options.behaviors) != {RISK_BEHAVIOR}):
        raise ValueError("Expected the new-run Risk115 Sidewalk BC launcher and the original Rear2 trainer")
    settings = options.behaviors[RISK_BEHAVIOR]
    n, bc = settings.network_settings, settings.behavioral_cloning
    if (settings.trainer_type != "ppo" or settings.hyperparameters.shared_critic or
            {k.value for k in settings.reward_signals} != {"extrinsic"} or settings.init_path is not None or
            (n.hidden_units, n.num_layers, n.normalize, n.memory) != (128, 2, False, None) or
            settings.max_steps != FULL_STEPS or bc is None or bc.steps != FULL_STEPS or bc.strength != .5 or
            Path(bc.demo_path).resolve() != (DATA/"train").resolve()):
        raise ValueError("Unexpected BC-only experiment settings")
    dataset_path = DATA
    data, arrays = load_dataset(dataset_path)
    groups, sampling = plan(dataset_path, data, arrays)
    source, model = BASELINE/"checkpoint.pt", BASELINE/(RISK_BEHAVIOR+".onnx")
    receipt = json.loads((BASELINE/"phase_pipeline.json").read_text(encoding="utf-8"))
    content = EXE.parent/(EXE.stem+"_Data")
    build = {p.name: sha256(p) for p in (EXE, content/"level0", content/"resources.assets",
                                        content/"Managed/HumanCrossing.Runtime.dll")}
    if (sha256(source) != BASE_CHECKPOINT_SHA or sha256(model) != BASE_ONNX_SHA or
            receipt["checkpoint_sha256"] != BASE_CHECKPOINT_SHA or receipt["export"]["sha256"] != BASE_ONNX_SHA or
            receipt["dataset_fingerprint"] != data["fingerprint"] or receipt["unity_build_sha256"] != build or
            receipt["environment_steps"] != 100014):
        raise ValueError("Frozen GAIL + Wait BC baseline lineage differs")
    probe = make_policy(dataset_path, env.seed, "cpu", RISK_MODE)
    load_warm_start(probe, source)
    verify_export(probe, model, arrays["validation_obs"][:32])
    initial = metrics(probe, arrays, groups["validation"], "validation")
    if smoke:
        settings.max_steps = settings.checkpoint_interval = bc.steps = SMOKE_STEPS
        settings.hyperparameters.buffer_size = 128
        settings.hyperparameters.batch_size = 32
        settings.summary_freq = 128
    metadata = {
        "mode": "BC-only (demo optimizer); environment reward logged, no PPO or GAIL updates",
        "initial_actor": str(source), "source_checkpoint_sha256": BASE_CHECKPOINT_SHA,
        "source_onnx_sha256": BASE_ONNX_SHA, "network": "115D, 128x2, 8 continuous actions",
        "max_environment_steps": settings.max_steps, "training_reward": None,
        "BC_base_learning_rate": settings.hyperparameters.learning_rate * bc.strength,
        "dataset_fingerprint": data["fingerprint"], "base_build_sha256": build,
        "expert_sampling": sampling, "initial_validation": initial, "smoke": smoke,
        "validation_selection": "mean of per-group movement RMSE plus 0.5 * false-stop fraction on moving-expert ordinary rows",
    }
    print(json.dumps(metadata, indent=2), flush=True)
    if check:
        print("PREFLIGHT_OK: no Unity launch or training performed.")
        return

    env.env_args = [f"--seed={env.seed}", f"--dataRoot={root.resolve()/'raw'}"]
    draw = demo_batch_sampler(groups["train"], arrays["train_file_ids"], env.seed + 104729)
    updates = {"minibatch_updates": 0}

    class ExactSidewalkBC:
        def __init__(self, policy, config, policy_learning_rate, default_batch_size, default_num_epoch):
            self.policy = policy
            self.lr = policy_learning_rate * config.strength
            self.optimizer = torch.optim.Adam(policy.actor.parameters(), lr=self.lr)
            self.steps = config.steps

        def update(self):
            device = next(self.policy.actor.parameters()).device
            fraction = np.clip(self.policy.get_current_step() / self.steps, 0., 1.)
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr * (1. - .8 * fraction)
            losses = []
            for _ in range(MINIBATCHES):
                i = draw()
                x = torch.as_tensor(arrays["train_obs"][i], device=device)
                y = torch.as_tensor(arrays["train_actions"][i], device=device)
                self.optimizer.zero_grad()
                loss, mse = imitation_loss(self.policy.actor, x, y, torch.ones(len(x), device=device), hand_loss_weight=0.)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite sidewalk BC loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), 1.)
                self.optimizer.step()
                losses.append(float(mse.detach().cpu()))
                updates["minibatch_updates"] += 1
            return {"Sidewalk BC/Movement MSE": float(np.mean(losses)),
                    "Sidewalk BC/Minibatch Updates": updates["minibatch_updates"]}

    counters, restore = install_bc_only(RISK_MODE, hand_loss_weight=0., initializer=source)
    torch_optimizer.BCModule = ExactSidewalkBC
    original_save = TorchModelSaver.save_checkpoint
    best = np.inf

    def save(saver, name, step):
        nonlocal best
        exported, auxiliary = original_save(saver, name, step)
        if name != RISK_BEHAVIOR:
            return exported, auxiliary
        if counters["ppo_updates"]:
            raise RuntimeError("Pure BC must never update PPO")
        val = metrics(saver.policy, arrays, groups["validation"], "validation")
        test = metrics(saver.policy, arrays, groups["test"], "test")
        score = selection(val)
        audit = {**metadata, "environment_steps": step, **counters, **updates,
                 "gail_updates": 0, "validation": val, "diagnostic_test": test, "selection_score": score,
                 "export": verify_export(saver.policy, exported, arrays["validation_obs"][:32]),
                 "checkpoint_sha256": sha256(root / name / "checkpoint.pt")}
        (root/"sidewalk_bc_pipeline.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        snapshot = {"step": step, "validation": val, "score": score, "onnx": str(exported)}
        with (root/"sidewalk_bc_validation.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot)+"\n")
        if score < best:
            best = score
            (root/"best_validation.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        print(f"SIDEWALK_BC env_steps={step} minbatches={updates['minibatch_updates']} ppo_updates=0 gail_updates=0 val_score={score:.4f}", flush=True)
        return exported, auxiliary

    TorchModelSaver.save_checkpoint = save
    try:
        torch.set_default_device(options.torch_settings.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        learn.run_cli(options)
    finally:
        TorchModelSaver.save_checkpoint = original_save
        restore()


if __name__ == "__main__":
    main()
