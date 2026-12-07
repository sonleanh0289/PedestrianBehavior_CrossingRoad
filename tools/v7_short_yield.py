"""Select supported, short expert retreat-and-return events from Risk115 rows."""
import numpy as np

from multivehicle_v7 import EGO_SIZE, MAX_VEHICLES, RISK_INDEX, RISK_VEHICLE_SIZE
from v7_recovery_sampling import recovery_windows

MAX_RETREAT_M = 1.3
MIN_RETREAT_M = .10
CURB_NEAR_X = -5.6
CURB_OUTER_X = -3.65
TRUCK_LENGTH_M = 7.
TRAFFIC_RANGE_M = 35.


def short_yield_masks(times, pos_x, actions, obs, scale):
    slots = obs[:, EGO_SIZE:RISK_INDEX-2].reshape(-1, MAX_VEHICLES, RISK_VEHICLE_SIZE)
    r = slots[:, :, 1:3] * 100.
    v = slots[:, :, 4:6] * 30.
    distance = np.linalg.norm(r, axis=2)
    # Positive closing speed excludes distant or departing vehicles; this is
    # a context selector, not proof that a given truck caused the expert action.
    approaching = ((slots[:, :, 0] > .5) & (distance <= TRAFFIC_RANGE_M)
                   & (np.sum(r * v, axis=2) < -.5 * distance))
    any_traffic = approaching.any(axis=1)
    truck = (approaching & (slots[:, :, 12] * 12. >= TRUCK_LENGTH_M)).any(axis=1)
    movement = actions[:, 0]
    _, events = recovery_windows(times, movement * (scale / 4.5))
    masks = {k:np.zeros(len(times), dtype=bool) for k in ('reverse', 'return', 'truck_reverse', 'truck_return')}
    curb = (pos_x >= CURB_NEAR_X) & (pos_x <= CURB_OUTER_X)
    for e in events:
        a, b, c = (int(np.searchsorted(times, e[k])) for k in ('negative_start', 'negative_end', 'positive_start'))
        reverse_clock = np.arange(a, b+1)
        retreat = pos_x[a] - pos_x[a:c+1].min()
        behind_spawn = pos_x[0] - pos_x[a:c+1].min()
        if (not MIN_RETREAT_M <= retreat <= MAX_RETREAT_M or behind_spawn > MAX_RETREAT_M
                or not curb[a] or not curb[c] or not any_traffic[a:b+1].any()):
            continue
        reverse = reverse_clock[(times[reverse_clock] - times[a] <= 1.) & curb[reverse_clock] &
                                any_traffic[reverse_clock] & (movement[reverse_clock] * scale < -.1)]
        forward = np.arange(c, int(np.searchsorted(times, times[c]+.5, 'right')))
        # Do not treat a second reversal as belonging to the return.
        if len(forward):
            cut = np.flatnonzero((movement[forward] * scale <= .1) | (np.diff(times[forward], prepend=times[c]) > .060001))
            forward = forward[:cut[0]] if len(cut) else forward
        if not len(reverse) or not len(forward):
            continue
        masks['reverse'][reverse] = True
        masks['return'][forward] = True
        if truck[reverse].any():
            masks['truck_reverse'][reverse[truck[reverse]]] = True
            masks['truck_return'][forward] = True
    return masks
