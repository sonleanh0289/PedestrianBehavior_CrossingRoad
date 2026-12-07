"""NumPy mirror of the Unity Risk115 transform, from pre-decision Facing127 only."""
import numpy as np

from multivehicle_v7 import EGO_SIZE, MAX_VEHICLES, VEHICLE_SIZE, SIZE, FACING_SIZE
from multivehicle_v7 import RISK_SIZE, RISK_FACING_INDEX, RISK_INDEX, RISK_VEHICLE_SIZE

CONTRACT = 'same_snapshot_w1p4_wait0p75_h8_b1_r0p34_v1'


def _squared_distance_to_box(a, b, half):
    def point(p):
        return np.sum(np.maximum(0, np.abs(p) - half)**2, axis=-1)

    v = b - a
    parallel = np.abs(v) <= 1e-8
    denominator = np.where(parallel, 1, v)
    enter, exit = (-half - a) / denominator, (half - a) / denominator
    lo = np.maximum(0, np.max(np.where(parallel, -np.inf, np.minimum(enter, exit)), axis=-1))
    hi = np.minimum(1, np.min(np.where(parallel, np.inf, np.maximum(enter, exit)), axis=-1))
    contact = (lo <= hi) & ~np.any(parallel & (np.abs(a) > half), axis=-1)
    best = np.minimum(point(a), point(b))
    length2 = np.sum(v*v, axis=-1)
    for signs in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        offset = half * np.asarray(signs, dtype=np.float32) - a
        t = np.clip(np.sum(offset*v, axis=-1) / np.where(length2 <= 1e-12, 1, length2), 0, 1)
        sq = np.sum((offset - v*t[..., None])**2, axis=-1)
        best = np.where(length2 <= 1e-12, best, np.minimum(best, sq))
    return np.where(contact, 0, best)


def encode(facing_snapshots):
    x = np.asarray(facing_snapshots, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != FACING_SIZE or not np.isfinite(x).all():
        raise ValueError('Risk115 needs finite pre-decision Facing127 snapshots')
    n = len(x)
    src = x[:, EGO_SIZE:SIZE].reshape(n, MAX_VEHICLES, VEHICLE_SIZE)
    active = src[..., 0] > .5
    heading = src[..., 7:9]
    h2 = np.sum(heading*heading, axis=-1)
    valid = (active & (np.max(np.abs(src[..., 1:3]), axis=-1) < .999999) &
             (np.max(np.abs(src[..., 4:6]), axis=-1) < .999999) &
             (src[..., 9] > .5) & (h2 > 1e-8) & (src[..., 11] > 0) & (src[..., 12] > 0))
    center, velocity = 100 * src[..., 1:3], 30 * src[..., 4:6]
    forward = heading / np.sqrt(np.where(h2 > 1e-8, h2, 1))[..., None]
    right = np.stack((forward[..., 1], -forward[..., 0]), axis=-1)
    half = src[..., 11:13] * np.asarray([1.25, 6], dtype=np.float32)
    goal = x[:, :2] * (x[:, 2:3] * 20)
    length = np.linalg.norm(goal, axis=-1)

    def local(v):
        return np.stack((np.sum(v*right, axis=-1), np.sum(v*forward, axis=-1)), axis=-1)

    out = np.empty((n, RISK_SIZE), dtype=np.float32)
    out[:, :EGO_SIZE] = x[:, :EGO_SIZE]
    out[:, EGO_SIZE:RISK_FACING_INDEX] = src[..., :RISK_VEHICLE_SIZE].reshape(n, -1)
    out[:, RISK_FACING_INDEX:RISK_INDEX] = x[:, SIZE:FACING_SIZE]
    for col, delay in ((RISK_INDEX, 0.), (RISK_INDEX+2, .75)):
        time_to_goal = delay + length / 1.4
        end = np.minimum(time_to_goal, 8.)
        wait_end = np.minimum(delay, end)
        amount = np.clip((end - delay) * 1.4 / np.where(length <= 1e-6, 1, length), 0, 1)
        destination = np.where((length <= 1e-6)[:, None], goal, goal * amount[:, None])
        a = local(-center)
        b = local(-center - velocity * wait_end[:, None, None])
        c = local(destination[:, None, :] - center - velocity * end[:, None, None])
        sq = np.minimum(_squared_distance_to_box(a, b, half), _squared_distance_to_box(b, c, half))
        clearance = np.maximum(0., np.sqrt(np.min(np.where(valid, sq, np.inf), axis=1)) - .34)
        out[:, col] = np.clip(1. - clearance, 0., 1.)
        out[:, col+1] = (time_to_goal <= 8.) & (x[:, 2] < .999999) & ~np.any(active & ~valid, axis=1)
    return out


def expand_retained_fields(packed):
    """Parity check helper: the dropped TTC fields are deliberately left zero."""
    packed = np.asarray(packed, dtype=np.float32)
    n = len(packed)
    x = np.zeros((n, FACING_SIZE), dtype=np.float32)
    x[:, :EGO_SIZE] = packed[:, :EGO_SIZE]
    x[:, EGO_SIZE:SIZE].reshape(n, MAX_VEHICLES, VEHICLE_SIZE)[..., :RISK_VEHICLE_SIZE] = (
        packed[:, EGO_SIZE:RISK_FACING_INDEX].reshape(n, MAX_VEHICLES, RISK_VEHICLE_SIZE)
    )
    x[:, SIZE:FACING_SIZE] = packed[:, RISK_FACING_INDEX:RISK_INDEX]
    return x
