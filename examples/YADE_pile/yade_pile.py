"""
YADE example for Pysammos: a granular pile poured on a rough base, left to come to rest, and then fed from
below through a central conduit (a small "volcano"). The script writes LAMMPS-style dump files of the particles
and of the contacts, which Pysammos reads with its LAMMPS reader (see config.ini).

Run it with YADE (tested with YADE 2023.02a):

    yade -n -x -j 8 yade_pile.py 2 0        # 2D, no cohesion (about 1 hour on 8 threads)
    yade -n -x -j 8 yade_pile.py 2 5        # 2D, cohesive grains with a Bond number Bo = 5
    yade -n -x -j 16 yade_pile.py 3 0       # 3D (several hours on 16 threads)

The arguments are the dimension (2 or 3) and the Bond number Bo = F_c / (m g) of a mean grain (0 = no cohesion).
The dumps go to ./YADE_data/pile<DIM>d_bo<Bo>/, or to the folder given as a third argument.

Phases:
    1. pour: grains rain from a source that follows the apex of the pile;
    2. settle: until the pile is static, i.e. 99 % of the grains are slower than 0.1 mm/s and the fixed
       particles carry the weight of the grains to 0.5 % (at least 1 s, at most 30 s);
    3. inject: a piston of fixed particles rises at 10 mm/s through the conduit and pushes the conduit grains
       into the pile, with one dump every 0.1 s (dump 0 is the static pile);
    4. relax: 0.5 s with the piston at rest, then a last dump.

Dump files (one pair per dump, NNNN = dump number):
    particles.NNNN.dump    id x y z vx vy vz diameter radius mass v_pvol v_pdens c_Z v_fixed v_inj y0
    contacts.NNNN.dump     id1 id2 fx fy fz cx cy cz fn bond mx my mz
v_fixed = 1 marks the fixed particles (base, conduit wall, piston), which Pysammos treats as a boundary.
fx, fy, fz is the force on particle id1 from particle id2 and cx, cy, cz the contact point; fn is the signed
normal force (> 0 in compression), bond = 1 for an intact cohesive bond, mx, my, mz the contact moment on id1.
The positions are written at the time of the forces (YADE moves the particles after computing the forces).

Contacts (CohFrictMat): linear springs kn = E R*, ks = 0.3 kn, Coulomb friction 0.5, rolling and twisting
resistance 0.1. With Bo > 0 every new grain-grain contact becomes a bond of tensile and shear strength
F_c = Bo m g, which does not form again once broken. Cundall damping 0.3 acts on the total force
(dampGravity = True, the YADE default): with dampGravity = False a resting grain's contact force is damped
too, and the packing carries its weight divided by 0.7.
"""

import sys, os, math, time, random
import numpy as np
from yade import *
from yade import utils

# ------------------------------  INPUTS  ------------------------------ #

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 2           # 2: grains move in the x-y plane, 3: in 3D
BOND = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0      # Bond number Bo = F_c / (m g)
OUT = sys.argv[3] if len(sys.argv) > 3 else f"./YADE_data/pile{DIM}d_bo{BOND:g}"
os.makedirs(OUT, exist_ok=True)
random.seed(1)

# Grains: mean diameter d, density rho, Young's modulus E (soft grains, fine for slow flows), gravity g
d, rho, E, g = 2e-3, 2500.0, 5e5, 9.81
rmin, rmax = (0.8e-3, 1.2e-3) if DIM == 2 else (0.9e-3, 1.1e-3)    # uniform distribution of radii
mg = rho * 4 / 3 * math.pi * (d / 2) ** 3 * g                     # weight of a mean grain
coh = BOND * mg / (d / 2) ** 2                                    # YADE bond strength: coh * R^2 = Bo m g

# Geometry: base half-width (2D) or radius (3D), conduit width (2D) or diameter (3D), conduit depth (= piston
# travel), number of grains poured, pour rate (grains per second), source half-width, dump interval (s)
if DIM == 2:
    HALF, WC, HC, NPOUR, RATE, RSRC, DT_DUMP = 160 * d, 8 * d, 24 * d, 6000, 400.0, 3 * d, 0.1
else:
    HALF, WC, HC, NPOUR, RATE, RSRC, DT_DUMP = 50 * d, 8 * d, 20 * d, 26000, 2600.0, 4 * d, 0.1
VP = 0.01                                                         # piston velocity (m/s)
DT_INS = 0.008                                                    # interval between two poured batches (s)

# Static pile: 99 % of the grains slower than VSTOP and the fixed particles carry the weight to BW_TOL
T_SETTLE, T_SETTLE_MAX, VSTOP, BW_TOL, T_RELAX = 1.0, 30.0, 1e-4, 0.005, 0.5

# ------------------------------  MATERIALS  ------------------------------ #

grain = O.materials.append(CohFrictMat(young=E, poisson=0.3, frictionAngle=math.atan(0.5), density=rho,
                                       isCohesive=BOND > 0, normalCohesion=coh, shearCohesion=coh,
                                       momentRotationLaw=True, etaRoll=0.1, etaTwist=0.1, label="grain"))
wall = O.materials.append(CohFrictMat(young=E, poisson=0.3, frictionAngle=math.atan(0.5), density=rho,
                                      isCohesive=False, momentRotationLaw=True, etaRoll=0.1, etaTwist=0.1,
                                      label="wall"))

# ------------------------------  FIXED PARTICLES: BASE, CONDUIT WALL, PISTON  ------------------------------ #

FIXED, PISTON = set(), []


def add_fixed(p, piston=False):
    """Add a fixed sphere of diameter d (mask 3: the fixed spheres do not interact with each other)."""
    i = O.bodies.append(utils.sphere(p, d / 2, material=wall, fixed=True, mask=3))
    FIXED.add(i)
    if piston:
        PISTON.append(i)


if DIM == 2:
    xw = WC / 2 + d / 2                                           # conduit wall columns, flush with the base row
    x = xw
    while x <= HALF + 1e-9:
        add_fixed((x, 0, 0)); add_fixed((-x, 0, 0)); x += d
    for k in range(1, int(round(HC / d)) + 2):
        add_fixed((xw, -k * d, 0)); add_fixed((-xw, -k * d, 0))
    for k in range(int(round(WC / d))):
        add_fixed((-WC / 2 + d / 2 + k * d, -HC, 0), True)
else:
    rw = WC / 2 + d / 2                                           # conduit wall: staggered rings
    n = int(math.ceil(2 * math.pi * rw / d))
    for k in range(int(round(HC / d)) + 2):
        for j in range(n):
            a = 2 * math.pi * (j + 0.5 * (k % 2)) / n
            add_fixed((rw * math.cos(a), -k * d, rw * math.sin(a)))
    m = int(math.ceil(HALF / d)) + 1                              # base: square lattice outside the conduit
    for i in range(-m, m):
        for j in range(-m, m):
            x, z = (i + 0.5) * d, (j + 0.5) * d
            if rw <= math.hypot(x, z) <= HALF:
                add_fixed((x, 0, z))
    add_fixed((0, -HC, 0), True)                                  # piston: a centre sphere and touching rings
    for rp in [k * d for k in range(1, int(round(WC / 2 / d)))] + [WC / 2 - d / 2]:
        n = int(math.ceil(2 * math.pi * rp / (0.95 * d)))
        for j in range(n):
            a = 2 * math.pi * j / n
            add_fixed((rp * math.cos(a), -HC, rp * math.sin(a)), True)

# ------------------------------  ENGINES  ------------------------------ #

O.engines = [
    ForceResetter(),
    InsertionSortCollider([Bo1_Sphere_Aabb()], avoidSelfInteractionMask=2),
    InteractionLoop([Ig2_Sphere_Sphere_ScGeom6D()],
                    [Ip2_CohFrictMat_CohFrictMat_CohFrictPhys(setCohesionOnNewContacts=BOND > 0)],
                    [Law2_ScGeom6D_CohFrictPhys_CohesionMoment(always_use_moment_law=True, useIncrementalForm=True)]),
    NewtonIntegrator(damping=0.3, dampGravity=True, gravity=(0, -g, 0)),
    PyRunner(command="pour()", virtPeriod=DT_INS),
    PyRunner(command="cleanup()", virtPeriod=0.05),
    PyRunner(command="control()", virtPeriod=0.01),
]
O.dt = 0.3 * rmin * math.sqrt(rho / E)

# state of the run
S = dict(phase="pour", n=0, ysrc=4 * d, recent=[], t0=0.0, k=0, next_dump=0.0, removed=0, inj=set(), y0={},
         wall0=time.time(), next_print=0.0, next_check=0.0, next_sprint=0.0)
log = open(os.path.join(OUT, "log.csv"), "w")
log.write("k,time,iter,phase,n_grains,n_contacts,n_bonds,n_tensile,err_force,err_torque,base_over_weight\n")
with open(os.path.join(OUT, "params.txt"), "w") as f:
    f.write(f"DIM={DIM} BOND={BOND} d={d} rho={rho} E={E} rmin={rmin} rmax={rmax} HALF={HALF} WC={WC} HC={HC} "
            f"NPOUR={NPOUR} VP={VP} DT_DUMP={DT_DUMP} dt={O.dt}\n")

# ------------------------------  PHASES  ------------------------------ #


def pour():
    """Drop a batch of grains at the source, without overlap with the batches still near it."""
    if S["phase"] != "pour" or S["n"] >= NPOUR:
        return
    near = []
    for i in S["recent"]:
        try:
            b = O.bodies[i]
        except IndexError:
            continue
        if b is not None and b.state.pos[1] > S["ysrc"] - 3 * d:
            near.append((b.state.pos, b.shape.radius))
    S["recent"] = S["recent"][-400:]
    nb = max(1, int(round(RATE * DT_INS)))
    placed = []
    for _ in range(20 * nb):
        if len(placed) == nb or S["n"] + len(placed) >= NPOUR:
            break
        r = random.uniform(rmin, rmax)
        if DIM == 2:
            p = Vector3(random.uniform(-RSRC, RSRC), S["ysrc"], 0)
        else:
            a, s = 2 * math.pi * random.random(), RSRC * math.sqrt(random.random())
            p = Vector3(s * math.cos(a), S["ysrc"], s * math.sin(a))
        if all((p - q).norm() > r + rq + 0.1 * d for q, rq in near + placed):
            placed.append((p, r))
    for p, r in placed:
        b = utils.sphere(p, r, material=grain, mask=1)
        b.state.vel = Vector3(0, -0.3, 0)
        if DIM == 2:
            b.state.blockedDOFs = "zXY"                           # 2D: no motion along z, rotation about z only
        S["recent"].append(O.bodies.append(b))
    S["n"] += len(placed)


def cleanup():
    """Remove the grains that fell off the base; keep the source 4 d above the resting apex."""
    top, gone = -1e9, []
    for b in O.bodies:
        if b is None or b.id in FIXED:
            continue
        x, y, z = b.state.pos
        rho_h = abs(x) if DIM == 2 else math.hypot(x, z)
        if (y < -3 * d and rho_h > WC / 2 + 2 * d) or y < -HC - 4 * d:
            gone.append(b.id)
        elif rho_h < RSRC + 2 * d and b.state.vel.norm() < 0.05:
            top = max(top, y)
    for i in gone:
        O.bodies.erase(i)
    S["removed"] += len(gone)
    if S["phase"] == "pour":
        S["ysrc"] = max(S["ysrc"], top + 4 * d)


def control():
    """Move from one phase to the next and write the dumps."""
    t = O.time
    if t >= S["next_print"]:
        S["next_print"] += 0.5
        print(f"t = {t:.2f} s, phase {S['phase']}, grains poured {S['n']}, removed {S['removed']}, "
              f"wall time {time.time() - S['wall0']:.0f} s", flush=True)
    if S["phase"] == "pour":
        if S["n"] >= NPOUR:
            S["phase"], S["t0"] = "settle", t
    elif S["phase"] == "settle" and t - S["t0"] >= T_SETTLE:
        if t < S["next_check"]:
            return
        S["next_check"] = t + 0.1
        free = [b for b in O.bodies if b is not None and b.id not in FIXED]
        v = np.array([b.state.vel.norm() for b in free])
        bw = -sum(O.forces.f(i)[1] for i in FIXED) / (g * sum(b.state.mass for b in free))
        p99 = float(np.percentile(v, 99))
        msg = f"99 % of the grains below {p99:.2e} m/s, fastest {v.max():.2e} m/s, base / weight {bw:.4f}"
        if p99 > VSTOP or abs(bw - 1) > BW_TOL:
            if t - S["t0"] >= T_SETTLE_MAX:
                print(f">> Not static after {t - S['t0']:.1f} s ({msg}): stop", flush=True)
                S["phase"] = "done"
                O.pause()
            elif t >= S["next_sprint"]:
                S["next_sprint"] = t + 1.0
                print(f"   settling: {msg}", flush=True)
            return
        print(f">> Static after {t - S['t0']:.2f} s of settling: {msg}", flush=True)
        for b in O.bodies:                                        # tag the conduit grains, keep the heights
            if b is None:
                continue
            x, y, z = b.state.pos
            S["y0"][b.id] = y
            rho_h = abs(x) if DIM == 2 else math.hypot(x, z)
            if b.id not in FIXED and y < 0 and rho_h < WC / 2:
                S["inj"].add(b.id)
        dump(S["k"]); S["k"] += 1
        for i in PISTON:
            O.bodies[i].state.vel = Vector3(0, VP, 0)
        S["phase"], S["t0"], S["next_dump"] = "inject", t, t + DT_DUMP
    elif S["phase"] == "inject":
        if t >= S["next_dump"] - 0.5 * O.dt:
            S["next_dump"] += DT_DUMP
            dump(S["k"]); S["k"] += 1
        if t - S["t0"] >= HC / VP:
            for i in PISTON:
                O.bodies[i].state.vel = Vector3(0, 0, 0)
            S["phase"], S["t0"] = "relax", t
    elif S["phase"] == "relax" and t - S["t0"] >= T_RELAX:
        dump(S["k"]); S["k"] += 1
        S["phase"] = "done"
        O.pause()

# ------------------------------  DUMP FILES FOR PYSAMMOS  ------------------------------ #


def write_dump(path, kind, header, rows, fmt, bounds):
    """Write one LAMMPS-style dump: 'ATOMS' for the particles, 'ENTRIES' for the contacts."""
    with open(path, "w") as f:
        f.write(f"ITEM: TIMESTEP\n{O.iter}\nITEM: NUMBER OF {kind}\n{len(rows)}\nITEM: BOX BOUNDS ff ff ff\n")
        for lo, hi in bounds:
            f.write(f"{lo:.6g} {hi:.6g}\n")
        f.write(f"ITEM: {kind} {header}\n")
        np.savetxt(f, rows, fmt=fmt)


def dump(k):
    """Write particles.NNNN.dump and contacts.NNNN.dump, and check the contact forces against YADE's."""
    bodies = [b for b in O.bodies if b is not None]
    ids = np.array([b.id for b in bodies])
    vel = np.array([tuple(b.state.vel) for b in bodies])
    pos = np.array([tuple(b.state.pos) for b in bodies]) - vel * O.dt     # positions at the time of the forces
    rad = np.array([b.shape.radius for b in bodies])
    mass = np.array([b.state.mass for b in bodies])
    fixed = np.array([b.id in FIXED for b in bodies], dtype=int)
    inj = np.array([b.id in S["inj"] for b in bodies], dtype=int)
    y0 = np.array([S["y0"].get(b.id, b.state.pos[1]) for b in bodies])
    bounds = [(pos[:, a].min() - d, pos[:, a].max() + d) for a in range(3)]

    # 1. Contacts: the force on id1 from id2, the contact point, and the contact moment on id1
    rows = []
    for i in O.interactions:
        if not i.isReal or (i.id1 in FIXED and i.id2 in FIXED):
            continue
        f = -(i.phys.normalForce + i.phys.shearForce)
        mom = -(i.phys.moment_twist + i.phys.moment_bending)
        rows.append((i.id1, i.id2, *f, *i.geom.contactPoint, i.phys.normalForce.dot(i.geom.normal),
                     0 if i.phys.cohesionBroken else 1, *mom))
    C = np.array(rows).reshape(-1, 13)
    write_dump(os.path.join(OUT, f"contacts.{k:04d}.dump"), "ENTRIES", "id1 id2 fx fy fz cx cy cz fn bond mx my mz",
               C, ["%d", "%d"] + ["%.10g"] * 7 + ["%d"] + ["%.10g"] * 3, bounds)

    # 2. Check: the dumped contacts give back YADE's force and torque on every grain
    i1, i2 = C[:, 0].astype(int), C[:, 1].astype(int)
    f, cp, mom = C[:, 2:5], C[:, 5:8], C[:, 10:13]
    n = ids.max() + 1
    Z, P = np.zeros(n, dtype=int), np.zeros((n, 3))
    np.add.at(Z, i1, 1); np.add.at(Z, i2, 1)
    P[ids] = pos
    F, T = np.zeros((n, 3)), np.zeros((n, 3))
    np.add.at(F, i1, f); np.add.at(F, i2, -f)
    np.add.at(T, i1, np.cross(cp - P[i1], f) + mom); np.add.at(T, i2, np.cross(cp - P[i2], -f) - mom)
    dyn = ids[fixed == 0]
    Fy = np.array([tuple(O.forces.f(int(j))) for j in dyn]).reshape(-1, 3)
    Ty = np.array([tuple(O.forces.t(int(j))) for j in dyn]).reshape(-1, 3)
    err_f = np.abs(F[dyn] - Fy).max() / max(np.abs(Fy).max(), 1e-30)
    err_t = np.abs(T[dyn] - Ty).max() / max(np.abs(Ty).max(), 1e-30)
    bw = -F[list(FIXED)].sum(axis=0)[1] / (mass[fixed == 0].sum() * g)
    n_bonds, n_tensile = int(C[:, 9].sum()), int((C[:, 8] < 0).sum())

    # 3. Particles: the fixed ones (v_fixed = 1) are the boundary for Pysammos
    vol = 4 / 3 * math.pi * rad ** 3
    Pa = np.column_stack([ids, pos, vel, 2 * rad, rad, mass, vol, np.full(len(ids), rho), Z[ids], fixed, inj, y0])
    write_dump(os.path.join(OUT, f"particles.{k:04d}.dump"), "ATOMS",
               "id x y z vx vy vz diameter radius mass v_pvol v_pdens c_Z v_fixed v_inj y0", Pa,
               ["%d"] + ["%.10g"] * 11 + ["%d", "%d", "%d", "%.10g"], bounds)

    log.write(f"{k},{O.time:.6f},{O.iter},{S['phase']},{int((fixed == 0).sum())},{len(C)},{n_bonds},{n_tensile},"
              f"{err_f:.3e},{err_t:.3e},{bw:.5f}\n")
    log.flush()
    print(f">> dump {k:04d}: {int((fixed == 0).sum())} grains, {len(C)} contacts ({n_bonds} bonds, {n_tensile} in "
          f"tension), force check {err_f:.1e}, torque check {err_t:.1e}, base / weight {bw:.4f}", flush=True)

# ------------------------------  RUN  ------------------------------ #


O.run()
O.wait()
print(f"-------------------- YADE run completed: {S['k']} dumps in {OUT}, "
      f"wall time {time.time() - S['wall0']:.0f} s --------------------", flush=True)
