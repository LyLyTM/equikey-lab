"""Exact (Fraction) toy model of SE(3)-equivariant keypose guidance.

One demonstration gives keyposes relative to the object frame.  At test
time the object sits at pose (R, t).  Predictors differ in what they do
with that pose: memorise world coordinates (absolute), follow only the
translation, follow only the rotation, transform the relative keyposes
exactly (equivariant), or transform them with an estimated pose
(quantised / noisy / symmetry-ambiguous).  Everything is exact rational
arithmetic over the 24 rotation matrices of the cube plus rational
rotations, scalings and reflections outside SE(3).
"""
from fractions import Fraction
from itertools import combinations, permutations, product

F = Fraction

# Demo keyposes in the object frame (approach, grasp, lift, place).
KEYPOSES = ((F(2), F(0), F(1)), (F(2), F(1), F(1)),
            (F(0), F(1), F(2)), (F(-1), F(0), F(2)))
TOL2 = F(1, 4)          # success: squared error <= (1/2)^2 per keypose
IDENTITY = ((F(1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(1)))
ZERO = (F(0), F(0), F(0))


def cube_rotations():
    """The 24 orientation-preserving signed permutation matrices."""
    rots = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            m = [[F(0)] * 3 for _ in range(3)]
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row][col] = F(s)
            if det(tuple(tuple(r) for r in m)) == 1:
                rots.append(tuple(tuple(r) for r in m))
    return tuple(rots)


def det(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def trace(m):
    return m[0][0] + m[1][1] + m[2][2]


def apply(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale(s, v):
    return tuple(s * x for x in v)


def err2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def true_keyposes(R, t, s=F(1)):
    """Ground truth when the object is rotated R, moved t, scaled s."""
    return tuple(add(scale(s, apply(R, k)), t) for k in KEYPOSES)


def predict(strategy, R, t, R_est=None, t_est=None):
    if strategy == "absolute":            # memorised world keyposes
        return KEYPOSES
    if strategy == "translation_only":
        return tuple(add(k, t) for k in KEYPOSES)
    if strategy == "rotation_only":
        return tuple(apply(R, k) for k in KEYPOSES)
    if strategy == "equivariant":
        return tuple(add(apply(R, k), t) for k in KEYPOSES)
    if strategy == "estimated_pose":      # equivariant form, estimated pose
        Re = IDENTITY if R_est is None else R_est
        te = ZERO if t_est is None else t_est
        return tuple(add(apply(Re, k), te) for k in KEYPOSES)
    raise ValueError(strategy)


def success(pred, truth):
    return all(err2(p, q) <= TOL2 for p, q in zip(pred, truth))


def mean_err2(pred, truth):
    return sum(err2(p, q) for p, q in zip(pred, truth)) / len(truth)


STRATEGIES = ("absolute", "translation_only", "rotation_only", "equivariant")


def census(strategies=STRATEGIES, span=2):
    """All cube rotations x integer translations in [-span, span]^3."""
    rots = cube_rotations()
    trans = [tuple(F(x) for x in v)
             for v in product(range(-span, span + 1), repeat=3)]
    out = {}
    for strat in strategies:
        ok = tot = 0
        err = F(0)
        for R in rots:
            for t in trans:
                truth = true_keyposes(R, t)
                pred = predict(strat, R, t)
                ok += success(pred, truth)
                err += mean_err2(pred, truth)
                tot += 1
        out[strat] = (F(ok, tot), err / tot, tot)
    return out


def rotation_class(R):
    """Angle class from trace = 1 + 2cos(theta)."""
    return {F(3): "0deg", F(1): "90deg", F(0): "120deg",
            F(-1): "180deg"}[trace(R)]


def census_by_class(strategy="translation_only", span=2):
    rots = cube_rotations()
    trans = [tuple(F(x) for x in v)
             for v in product(range(-span, span + 1), repeat=3)]
    agg = {}
    for R in rots:
        cls = rotation_class(R)
        ok = tot = 0
        err = F(0)
        for t in trans:
            truth = true_keyposes(R, t)
            pred = predict(strategy, R, t)
            ok += success(pred, truth)
            err += mean_err2(pred, truth)
            tot += 1
        a = agg.setdefault(cls, [0, 0, F(0), 0])
        a[0] += ok
        a[1] += tot
        a[2] += err
        a[3] += 1
    return {c: (F(a[0], a[1]), a[2] / a[1], a[3]) for c, a in agg.items()}


def census_by_translation(strategy="rotation_only", span=3):
    """Success by |t|^2 shell (rotation-only predictor)."""
    rots = cube_rotations()
    agg = {}
    for v in product(range(-span, span + 1), repeat=3):
        t = tuple(F(x) for x in v)
        shell = sum(x * x for x in v)
        for R in rots:
            truth = true_keyposes(R, t)
            pred = predict(strategy, R, t)
            a = agg.setdefault(shell, [0, 0])
            a[0] += success(pred, truth)
            a[1] += 1
    return {s: F(a[0], a[1]) for s, a in sorted(agg.items())}


# --- symmetry ambiguity -------------------------------------------------
def symmetry_group(half_extents):
    """Cube rotations mapping the box corners onto themselves."""
    pts = {tuple(F(s) * h for s, h in zip(signs, half_extents))
           for signs in product((1, -1), repeat=3)}
    return tuple(R for R in cube_rotations()
                 if {apply(R, p) for p in pts} == pts)


def symmetry_ambiguity(half_extents=(F(2), F(2), F(1))):
    """Pose estimator cannot distinguish R from R*h for h in the symmetry
    group H; the equivariant predictor then emits R*h*k instead of R*k.
    Census over h in H (R = identity w.l.o.g. by equivariance)."""
    H = symmetry_group(half_extents)
    truth = true_keyposes(IDENTITY, ZERO)
    rows = []
    for h in H:
        pred = tuple(apply(h, k) for k in KEYPOSES)
        rows.append((h, success(pred, truth), mean_err2(pred, truth)))
    ok = sum(r[1] for r in rows)
    # Keypose on the symmetry (z) axis instead of off-axis.
    axis_k = (F(0), F(0), F(2))
    axis_ok = sum(err2(apply(h, axis_k), axis_k) <= TOL2 for h in H)
    return {"group_size": len(H), "success": F(ok, len(H)),
            "mean_err2": sum(r[2] for r in rows) / len(H),
            "axis_success": F(axis_ok, len(H))}


# --- pose estimation noise ---------------------------------------------
def snap_translation(t):
    """Round each coordinate to the nearest integer (half up)."""
    def r(x):
        fl = x.numerator // x.denominator
        return F(fl + 1) if x - fl >= F(1, 2) else F(fl)
    return tuple(r(x) for x in t)


def quantised_census(steps=4):
    """True t on a 1/steps grid in [-1,1]^3, estimator snaps to integers,
    rotation known exactly.  Equivariant form, quantised pose."""
    rots = cube_rotations()
    vals = [F(i, steps) for i in range(-steps, steps + 1)]
    ok = tot = 0
    err = F(0)
    for R in rots:
        for t in product(vals, repeat=3):
            truth = true_keyposes(R, t)
            pred = predict("estimated_pose", R, t, R_est=R,
                           t_est=snap_translation(t))
            ok += success(pred, truth)
            err += mean_err2(pred, truth)
            tot += 1
    return F(ok, tot), err / tot, tot


def rational_rotation_z(cos, sin):
    return ((cos, -sin, F(0)), (sin, cos, F(0)), (F(0), F(0), F(1)))


def snap_rotation(R):
    """Nearest cube rotation by squared Frobenius distance."""
    def dist(C):
        return sum((R[i][j] - C[i][j]) ** 2
                   for i in range(3) for j in range(3))
    return min(cube_rotations(), key=dist)


# Pythagorean (cos, sin) pairs sweeping 0..90 degrees.
ANGLE_SWEEP = ((F(1), F(0)), (F(60, 61), F(11, 61)), (F(12, 13), F(5, 13)),
               (F(4, 5), F(3, 5)), (F(3, 5), F(4, 5)), (F(5, 13), F(12, 13)),
               (F(11, 61), F(60, 61)), (F(0), F(1)))


def rotation_snap_sweep():
    rows = []
    for cos, sin in ANGLE_SWEEP:
        R = rational_rotation_z(cos, sin)
        snapped = snap_rotation(R)
        truth = true_keyposes(R, ZERO)
        pred = predict("estimated_pose", R, ZERO, R_est=snapped,
                       t_est=ZERO)
        rows.append((cos, sin, snapped == IDENTITY,
                     success(pred, truth), mean_err2(pred, truth)))
    return rows


def translation_noise_sweep():
    """Estimator translation off by delta along x; rotation exact."""
    rows = []
    for delta in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        pred = predict("estimated_pose", IDENTITY, ZERO, R_est=IDENTITY,
                       t_est=(delta, F(0), F(0)))
        truth = true_keyposes(IDENTITY, ZERO)
        rows.append((delta, success(pred, truth), mean_err2(pred, truth)))
    return rows


# --- outside SE(3): scale and reflection --------------------------------
def scale_sweep():
    rows = []
    for s in (F(1, 2), F(3, 4), F(7, 8), F(1), F(9, 8), F(5, 4), F(3, 2), F(2)):
        truth = true_keyposes(IDENTITY, ZERO, s=s)
        pred = predict("equivariant", IDENTITY, ZERO)
        rows.append((s, success(pred, truth), mean_err2(pred, truth)))
    return rows


MIRROR_X = ((F(-1), F(0), F(0)), (F(0), F(1), F(0)), (F(0), F(0), F(1)))


def reflection_gap():
    """Truth is mirrored (det -1).  Best any SE(3)-equivariant predictor
    (any cube rotation) can do, and whether the keypose set is chiral."""
    truth = tuple(apply(MIRROR_X, k) for k in KEYPOSES)
    best = min(mean_err2(tuple(apply(R, k) for k in KEYPOSES), truth)
               for R in cube_rotations())
    best_ok = any(success(tuple(apply(R, k) for k in KEYPOSES), truth)
                  for R in cube_rotations())
    # Chirality of the ordered keypose tetrahedron: signed volume flips.
    def vol(pts):
        a, b, c = (sub(pts[i], pts[0]) for i in (1, 2, 3))
        return det((a, b, c))
    return {"best_mean_err2": best, "any_success": best_ok,
            "vol": vol(KEYPOSES), "vol_mirrored": vol(truth)}


# --- augmentation vs equivariance ---------------------------------------
def _rotation_error_table():
    """err[R][R'] = mean squared keypose error using R' when truth is R
    (t = 0; translation handled exactly by both)."""
    rots = cube_rotations()
    table = []
    for R in rots:
        truth = true_keyposes(R, ZERO)
        table.append([mean_err2(tuple(apply(Rp, k) for k in KEYPOSES),
                                truth) for Rp in rots])
    return rots, table


def augmentation_coverage(k):
    """Predictor memorised k augmented rotations; unseen rotation uses
    the nearest memorised one.  Best k-subset by success over all 24
    rotations (exhaustive for k <= 4), plus the equivariant limit."""
    rots, table = _rotation_error_table()
    ok = [[table[i][j] <= TOL2 for j in range(24)] for i in range(24)]
    best = F(0)
    for subset in combinations(range(24), k):
        hits = sum(any(ok[i][j] for j in subset) for i in range(24))
        best = max(best, F(hits, 24))
    return best


# --- sparse keyposes + dense follower -----------------------------------
def greedy_follow(start, targets, obstacles, max_steps=200):
    """Dense follower: step to the free neighbour minimising Manhattan
    distance to the current target (ties x before y); switch target on
    arrival.  Returns (reached_all, steps)."""
    pos = start
    steps = 0
    for target in targets:
        while pos != target:
            if steps >= max_steps:
                return False, steps
            cands = []
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (pos[0] + d[0], pos[1] + d[1])
                if nxt not in obstacles:
                    cands.append((abs(nxt[0] - target[0])
                                  + abs(nxt[1] - target[1]), nxt))
            if not cands:
                return False, steps
            best = min(c[0] for c in cands)
            cur = abs(pos[0] - target[0]) + abs(pos[1] - target[1])
            if best >= cur:      # local minimum: stuck
                return False, steps
            pos = min(c[1] for c in cands if c[0] == best)
            steps += 1
    return True, steps


def bfs_steps(start, target, obstacles, bound=12):
    seen = {start: 0}
    frontier = [start]
    while frontier:
        nxt = []
        for pos in frontier:
            if pos == target:
                return seen[pos]
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (pos[0] + d[0], pos[1] + d[1])
                if (q not in obstacles and q not in seen
                        and abs(q[0]) <= bound and abs(q[1]) <= bound):
                    seen[q] = seen[pos] + 1
                    nxt.append(q)
        frontier = nxt
    return None


def wall_scenario(gap_y, wall_x=2, height=4):
    """Vertical wall x=wall_x, y in [-height, height] except a gap."""
    obstacles = {(wall_x, y) for y in range(-height, height + 1)
                 if y != gap_y}
    start, goal = (0, 0), (4, 0)
    direct = greedy_follow(start, [goal], obstacles)
    via_gap = greedy_follow(start, [(wall_x, gap_y), goal], obstacles)
    optimal = bfs_steps(start, goal, obstacles)
    return direct, via_gap, optimal


def wall_census():
    rows = []
    for gap_y in range(-4, 5):
        direct, via_gap, optimal = wall_scenario(gap_y)
        rows.append((gap_y, direct, via_gap, optimal))
    return rows


# --- error accumulation: open loop vs re-grounded -----------------------
def accumulation(k=4, delta=F(1, 4)):
    """Each keypose predicted with error +-delta in x.  Open loop chains
    predictions (errors add); re-grounding to the object each step keeps
    only the last error.  Exact over all 2^k sign patterns."""
    final_open, final_grounded = [], []
    for signs in product((1, -1), repeat=k):
        final_open.append(sum(s * delta for s in signs))
        final_grounded.append(signs[-1] * delta)
    def stats(vals):
        ok = sum(v * v <= TOL2 for v in vals)
        return F(ok, len(vals)), sum(v * v for v in vals) / len(vals), \
            max(abs(v) for v in vals)
    return stats(final_open), stats(final_grounded)


def rotation_gap():
    """Smallest mean squared keypose error between two distinct cube
    rotations: how far apart memorised rotations sit vs tolerance."""
    rots, table = _rotation_error_table()
    return min(table[i][j] for i in range(24) for j in range(24) if i != j)


def coverage_vs_tolerance(tols=(F(1, 4), F(1), F(2), F(4), F(7))):
    """Rotations covered by ONE memorised rotation as tolerance grows."""
    rots, table = _rotation_error_table()
    rows = []
    for tol in tols:
        best = max(sum(table[i][j] <= tol for i in range(24))
                   for j in range(24))
        rows.append((tol, F(best, 24)))
    return rows
