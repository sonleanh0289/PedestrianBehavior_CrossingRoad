"""Stateless Python mirror of the opt-in Unity MultiVehicle125V7 contract.

Does not read current target actions. TTC takes measured pre-action ego velocity,
not an imitation target. Rebuilding old demos requires explicit timing/heading
validation; this module never silently upgrades a 42D dataset.
"""
import math
import numpy as np

SIZE, EGO_SIZE, VEHICLE_SIZE, MAX_VEHICLES = 125, 5, 15, 8
BEHAVIOR = 'PedestrianMultiVehicle125V7'
SCHEMA = 'multivehicle125_no_history_v7'
FACING_SIZE = SIZE + 2
FACING_BEHAVIOR = 'PedestrianMultiVehicle127FacingV7'
FACING_SCHEMA = 'multivehicle127_current_facing_v7'
MODE = 'multivehicle125_v7'
FACING_MODE = 'multivehicle127_facing_v7'
RISK_VEHICLE_SIZE = 13
RISK_FACING_INDEX = EGO_SIZE + MAX_VEHICLES * RISK_VEHICLE_SIZE
RISK_INDEX = RISK_FACING_INDEX + 2
RISK_SIZE = RISK_INDEX + 4
RISK_BEHAVIOR = 'PedestrianMultiVehicle115RiskV7'
RISK_SCHEMA = 'multivehicle115_forecast_risk_v7'
RISK_MODE = 'multivehicle115_risk_v7'
CONTRACTS = {
    BEHAVIOR: (SIZE, SCHEMA, MODE),
    FACING_BEHAVIOR: (FACING_SIZE, FACING_SCHEMA, FACING_MODE),
    RISK_BEHAVIOR: (RISK_SIZE, RISK_SCHEMA, RISK_MODE),
}


def vehicle_presence_slice(behavior):
    packed = behavior == RISK_BEHAVIOR
    return slice(EGO_SIZE, RISK_FACING_INDEX if packed else SIZE, RISK_VEHICLE_SIZE if packed else VEHICLE_SIZE)


def flat(v): return np.array([v['x'], v['z']], dtype=np.float32)
def norm(v): return float(np.sqrt(np.dot(v,v)))
def normalized(v):
    n = norm(v)
    return v/n if n > 1e-5 else np.zeros(2,np.float32)


def ttc(relative_position, relative_velocity, heading, width, length, radius=.34, horizon=10.):
    h = normalized(np.asarray(heading, np.float32))
    if norm(h) < .5 or width <= 0 or length <= 0 or radius < 0: return math.inf
    right = np.array([h[1], -h[0]], np.float32)
    p, v = -np.asarray(relative_position,np.float32), -np.asarray(relative_velocity,np.float32)
    px,pz,vx,vz = (float(np.dot(p,right)),float(np.dot(p,h)),float(np.dot(v,right)),float(np.dot(v,h)))
    hx,hz,r = float(np.float32(width))*.5,float(np.float32(length))*.5,float(np.float32(radius))
    dx,dz = max(0,abs(px)-hx),max(0,abs(pz)-hz)
    if dx*dx+dz*dz <= r*r+1e-10: return 0.
    best = math.inf
    if abs(vx) > 1e-12:
        for sign in (-1,1):
            t = (sign*(hx+r)-px)/vx
            if 0 <= t <= horizon and abs(pz+vz*t) <= hz+1e-8: best = min(best,t)
    if abs(vz) > 1e-12:
        for sign in (-1,1):
            t = (sign*(hz+r)-pz)/vz
            if 0 <= t <= horizon and abs(px+vx*t) <= hx+1e-8: best = min(best,t)
    a = vx*vx+vz*vz
    if a > 1e-12:
        for sx in (-1,1):
            for sz in (-1,1):
                x,z = px-sx*hx,pz-sz*hz
                b,c = 2*(x*vx+z*vz),x*x+z*z-r*r
                d = b*b-4*a*c
                if d < -1e-8: continue
                t = (-b-math.sqrt(max(0,d)))/(2*a)
                if 0 <= t <= horizon: best = min(best,t)
    return best


def build(position, measured_velocity, goal, vehicles, radius=.34):
    pos,ego = flat(position),flat(measured_velocity)
    delta = flat(goal)-pos; distance = norm(delta); direction = delta/distance if distance>1e-6 else delta*0
    signed = lambda a: float(np.clip(a,-1,1))
    unit = lambda a: float(np.clip(a,0,1))
    x = np.zeros(SIZE,np.float32)
    x[:5] = [*direction, unit(distance/20), signed(pos[0]/12),signed((pos[1]-goal['z'])/10)]
    cars = sorted(vehicles,key=lambda car:(float(np.dot(flat(car['position'])-pos,flat(car['position'])-pos)),car['id']))
    for i,car in enumerate(cars[:MAX_VEHICLES]):
        k = EGO_SIZE+i*VEHICLE_SIZE
        rel = flat(car['position'])-pos; velocity = flat(car['velocity']); relative = velocity-ego
        h = normalized(flat(car['heading'])); valid = car['headingValid'] and float(np.dot(h,h))>.5
        d = norm(rel)
        x[k:k+7] = [1,signed(rel[0]/100),signed(rel[1]/100),unit(d/150),
                    signed(velocity[0]/30),signed(velocity[1]/30),unit(norm(velocity)/30)]
        if valid: x[k+7:k+10] = [*h,1]
        x[k+10] = signed((-float(np.dot(rel/d,relative)) if d>1e-6 else 0)/30)
        x[k+11:k+13] = [unit(car['width']/2.5),unit(car['length']/12)]
        contact = ttc(rel,relative,h,car['width'],car['length'],radius) if valid else math.inf
        x[k+13:k+15] = [1 if math.isinf(contact) else unit(contact/10),0 if math.isinf(contact) else 1]
    if not np.isfinite(x).all(): raise ValueError('Nonfinite V7 observations')
    return x
