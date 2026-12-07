"""Verified, trial-local expert supervision for wait/retreat/resume.

Recorded action labels are always used intact; lookahead picks offline BC
windows only and never enters the 115D policy input.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from imitation_pipeline import sha256, predict
from v7_gail_sampling import classify_trial, runs
from v7_short_yield import short_yield_masks

QUOTAS = {"wait": 36, "retreat": 32, "resume": 32, "ordinary": 28}
MINIBATCHES = 12


def _stable(mask, times, seconds):
    out = np.zeros(len(mask), dtype=bool)
    for a, b in runs(mask, times):
        if times[b-1] - times[a] + .02 >= seconds - 1e-6:
            out[a:b] = True
    return out


def trial_masks(times, position_x, velocity, obs, actions, speed_scale, *, targeted=True):
    before = ~np.maximum.accumulate(position_x >= -4.)
    curb = before & (position_x <= -4.34)
    speed = np.linalg.norm(velocity, axis=1)
    target = actions[:, :2] * speed_scale
    if not targeted:
        # Held-out diagnostics: strictly physical behavior, without requiring a
        # nearby tracked vehicle or a paired transition. Keep these rows out of BC.
        wait = _stable(curb & (speed <= .05) & (np.linalg.norm(target, axis=1) <= .05), times, .25)
        retreat = _stable(curb & (velocity[:, 0] <= -.1) & (target[:, 0] <= -.1) & (obs[:, 109] > .7), times, .15)
        resume = np.zeros(len(times), dtype=bool)
        for a, b in runs(wait | retreat, times):
            end = np.searchsorted(times, times[b-1] + 1., "right")
            gaps = np.flatnonzero(np.diff(times[b-1:end]) > .060001)
            if len(gaps):
                end = b + int(gaps[0])
            candidates = np.flatnonzero(before[b:end] & (velocity[b:end, 0] >= .1) & (target[b:end, 0] >= .15)) + b
            if len(candidates):
                resume[candidates[times[candidates] <= times[candidates[0]] + .5]] = True
        resume &= ~(wait | retreat)
        return {"wait": wait, "retreat": retreat, "resume": resume, "ordinary": ~(wait | retreat | resume)}
    paired = classify_trial(times, position_x, actions, obs, speed_scale, paired_wait=True)
    short = short_yield_masks(times, position_x, actions, obs, speed_scale)
    wait = paired["wait"] & curb & (speed <= .05)
    retreat = _stable(short["reverse"] & curb & (velocity[:, 0] <= -.1) & (obs[:, 109] > .7), times, .15)
    # Keep a retreat only if an applied-forward target actually follows on the
    # same sidewalk; resume after the true step is paired, not synthesized.
    return_rows = short["return"] & before & (velocity[:, 0] >= .10) & (actions[:, 0] * speed_scale >= .15)
    reverse_runs = runs(retreat, times)
    linked = np.zeros(len(times), dtype=bool)
    keep = np.zeros(len(times), dtype=bool)
    for a, b in reverse_runs:
        # Search the short post-bout window without crossing a missing-data gap.
        end = int(np.searchsorted(times, times[b-1] + 2., "right"))
        gaps = np.flatnonzero(np.diff(times[b-1:end]) > .060001)
        if len(gaps):
            end = b + int(gaps[0])
        paired_rows = np.flatnonzero(return_rows[b:end]) + b
        if len(paired_rows):
            keep[a:b] = True
            linked[paired_rows] = True
    retreat = keep
    resume = (linked | (paired["start"] & before & (velocity[:, 0] >= .10))) & ~(wait | retreat)
    return {"wait": wait, "retreat": retreat, "resume": resume, "ordinary": ~(wait | retreat | resume)}


def plan(dataset, manifest, arrays):
    source = (Path(manifest["source"]) / "raw").resolve()
    ref = {d["name"]: d for d in json.loads((dataset/"synchronization.json").read_text(encoding="utf-8"))["files"]}
    masks, summary = {}, {}
    scale = manifest["speed_mapping"]["forward_mps"]
    for split in ("train", "validation", "test"):
        ids = arrays[split+"_file_ids"]
        buckets = {k: np.zeros(len(ids), dtype=bool) for k in QUOTAS}
        for file_id, f in enumerate(manifest["splits"][split]):
            d = ref[f["name"]]
            raw = (source/d["raw_trial"]/"training_samples.csv").resolve()
            if not raw.is_relative_to(source) or d["split"] != split or sha256(raw) != d["raw_files_sha256"][raw.name]:
                raise ValueError("Unverified sidewalk demo lineage")
            with raw.open(encoding="utf-8-sig", newline="") as h:
                rows = list(csv.DictReader(h))
            select = [rows[i] for i in d["selected_rows"]]
            n = np.flatnonzero(ids == file_id)
            def field(key):
                return np.asarray([float(entry[key]) for entry in select])
            t = field("timestamp")
            actions = arrays[split+"_actions"][n]
            if len(n) != len(t) or np.any(np.diff(t) <= 0):
                raise ValueError("Unaligned sidewalk demo")
            np.testing.assert_array_equal(actions[:, :2], np.column_stack((field("action_velocity_x"),
                                         field("action_velocity_z"))).astype(np.float32))
            out = trial_masks(t, field("position_x"), np.column_stack((field("actual_velocity_x"), field("actual_velocity_z"))),
                              arrays[split+"_obs"][n], actions, scale, targeted=split == "train")
            for key in buckets:
                buckets[key][n] = out[key]
        masks[split] = {k: np.flatnonzero(v) for k, v in buckets.items()}
        summary[split] = {k: {"rows": int(len(v)), "demos": len(np.unique(ids[v]))} for k,v in masks[split].items()}
        if not np.all(np.sum(list(buckets.values()), axis=0) == 1):
            raise ValueError("Expert BC groups must be exclusive and exhaustive")
    if any(v["rows"] < 24 or v["demos"] < 3 for v in summary["train"].values()):
        raise ValueError("Weak or single-trial support for sidewalk BC: " + str(summary["train"]))
    if any(not v["rows"] for v in summary["validation"].values()):
        raise ValueError("No validation support for a requested action group: " + str(summary["validation"]))
    fingerprint = hashlib.sha256(b"".join(np.r_[i, -1].astype("<i8").tobytes() for i in masks["train"].values())).hexdigest()
    return masks, {"profile": "risk115_sidewalk_wait_retreat_resume_v1", "groups": summary, "quotas": QUOTAS,
                   "heldout_groups": "physical behavior without traffic pairing; for reporting only",
                   "minibatches_per_update": MINIBATCHES, "indices_sha256": fingerprint}


def metrics(policy, arrays, groups, split):
    motion = predict(policy, arrays[split+"_obs"])[:, :2] * 4.5
    target = arrays[split+"_actions"][:, :2] * 4.5
    speed = np.linalg.norm(motion, axis=1)
    result = {}
    for name, ids in groups.items():
        if not len(ids):
            result[name] = {"rows": 0}
            continue
        m, y = motion[ids], target[ids]
        v = speed[ids]
        hit = v <= .05 if name == "wait" else m[:, 0] <= -.1 if name == "retreat" else m[:, 0] >= .15 if name == "resume" else v <= .05
        result[name] = {"rows": len(ids), "median_speed_mps": float(np.median(v)),
                        "median_vx_mps": float(np.median(m[:, 0])), "match_fraction" if name != "ordinary" else "stop_fraction":
                        float(hit.mean()), "movement_rmse_mps": float(np.sqrt(np.mean(np.sum((m-y)**2, axis=1))))}
        if name == "ordinary":
            moving = np.linalg.norm(y, axis=1) > .15
            result[name]["false_stop_fraction_on_moving_expert"] = float(hit[moving].mean()) if moving.any() else None
    return result
