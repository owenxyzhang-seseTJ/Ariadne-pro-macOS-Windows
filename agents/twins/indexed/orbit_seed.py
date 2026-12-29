"""Common work-only deconvolution, crystallographic output parser and orbit assignment."""

from collections import Counter
import numpy as np
from ariadne_xtal import Atom, Reflections, Structure
from physics import number, Z
from scipy.sparse import diags
from scipy.optimize import minimize, linear_sum_assignment
from orbit import orbit, snap


def sgname(sg):
    return sg.short_name().replace("21", "2(1)")


def label(p):
    return p.read_text(errors="replace").splitlines()[0].split(" in ")[-1].strip().replace(" ", "")


def normalized_hkl(r, a, style, *, full_grid=False):
    if style in ("full", "clean", "plain"):
        return r.proxy(style, a)
    # Positive regularized least squares on mixture sums with shell-specific variance.
    M = r.matrix(a)
    obs = r.y
    K = (~r.absent).astype(float)
    y0 = M @ K
    rowq = np.bincount(r.i, r.q[r.j]) / r.size
    ix = np.argsort(rowq)
    bx = np.array_split(ix, max(4, min(70, len(ix) // 110)))
    q = np.array([np.mean(rowq[t]) for t in bx])
    z = np.array(
        [
            np.mean(np.clip(obs[t], 0, max(1e-8, np.quantile(obs[t], 0.96)))) / max(0.02, np.mean(y0[t]))
            for t in bx
        ]
    )
    prior = np.interp(r.q, q, np.maximum(z, 0.01 * max(1e-8, z.mean()))) * K
    mu = M @ prior
    # Inverse-variance weights use shell means and observed uncertainty.
    s = np.sqrt(r.s**2 + (0.025 * np.maximum(mu, obs)) ** 2 + (0.012 * mu.mean()) ** 2)
    X = (diags(1 / s) @ M @ diags(prior)).tocsr()
    target = obs / s
    beta = 0.35 if style == "nnls" else 1.0
    diag = np.asarray(X.power(2).sum(0)).ravel() + beta
    inv = 1 / np.sqrt(diag)
    XT = X.T.tocsr()

    def f(p):
        u = p * inv
        res = X @ u - target
        return 0.5 * ((res @ res) + beta * np.sum((u - 1) ** 2)), (XT @ res + beta * (u - 1)) * inv

    res = minimize(
        f,
        1 / inv,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0, None)] * len(prior),
        options=dict(maxiter=70, ftol=1.0e-9),
    )
    value = res.x * inv * prior
    sig = np.maximum(r.sigma0 * 0.1, inv * prior)
    if not np.all(np.isfinite(value)):
        raise ValueError("Non-finite intensity estimates.")
    # The FFT grid needs every index, including weakly observed coefficients.
    # For those retain the regularized estimate. Export only supported terms for direct phasing.
    keep = np.ones(r.m, dtype=bool) if full_grid else (K > 0) & (diag > beta + 1e-4)
    if not keep.any():
        return None
    return Reflections(r.h[keep], value[keep], sig[keep])


def parse(path, r):
    lines = path.read_text(errors="replace").splitlines()
    if label(path) != sgname(r.sg):
        return []
    if any("Orientation" in l and "as input" not in l for l in lines):
        raise ValueError("External solver changed the input orientation.")
    active = False
    sfac = []
    seen = []
    xyz = np.empty((0, 3))
    for l in lines:
        a = l.split()
        if not a:
            continue
        if a[0] == "SFAC":
            sfac = [v.capitalize() for v in a[1:]]
        if a[0] == "PLAN":
            active = True
            continue
        if a[0] == "HKLF":
            break
        if not active or len(a) < 7 or not a[1].isdigit():
            continue
        el = sfac[int(a[1]) - 1]
        x = np.array(a[2:5], float) % 1
        if el in ("H", "D"):
            continue
        x = snap(x, r.sg.operations(), r.c.matrix, 0.55)
        eq = orbit(x, r.sg.operations())
        u = float(a[6])
        peak = float(a[7]) if len(a) >= 8 else Z(el)
        contact = np.vstack((xyz, eq[1:])) - x
        if len(contact) and np.linalg.norm((contact - np.rint(contact)) @ r.c.matrix.T, axis=1).min() < 1.01:
            continue
        xyz = np.vstack([xyz, eq])
        seen.append((x, el, u, peak, len(eq)))
    return seen


def seed(path, r, kind):
    seq = parse(path, r)
    if not seq:
        return
    z = r.meta
    remaining = Counter(z["counts"])
    N = len(r.sg.operations())
    m = Structure(r.c, [], z["sg"], z["wavelength"])
    # Prioritize sites that have a legal multiplicity, then perform a global peak-to-element assignment at equal multiplicity.
    strength = np.array([max(0, v[3]) for v in seq])
    highest = max(Z(i) for i in remaining)
    strength *= highest / max(0.1, strength.max())
    for mult in sorted(set(v[4] for v in seq)):
        ids = [i for i, v in enumerate(seq) if v[4] == mult]
        prefer = []
        for e, n in remaining.items():
            if mult == N:
                c = n // N
            else:
                c = (n % N) // mult
            prefer += [e] * c
        if mult < N and len(prefer) < len(ids):
            # Assign complete higher-multiplicity units to sets of equivalent special orbits.
            left = remaining - Counter({e: n * mult for e, n in Counter(prefer).items()})
            if N % mult == 0:
                b = N // mult
                for e in sorted(left, key=lambda e: (min(abs(strength[i] - Z(e)) for i in ids), -Z(e))):
                    for _ in range(left[e] // N):
                        if len(prefer) + b <= len(ids):
                            prefer.extend([e] * b)
        if not prefer:
            continue
        cost = np.array(
            [
                [
                    abs(strength[i] - Z(e)) / (1 + Z(e) ** 0.45)
                    + (0.65 if e != seq[i][1] else 0)
                    + 6 * max(0, seq[i][2] - 0.065)
                    - 0.065 * strength[i]
                    for e in prefer
                ]
                for i in ids
            ]
        )
        # Missing peaks are assigned to the lightest elements first.
        cost -= np.array([0.8 * Z(e) for e in prefer])[None, :]
        a, b = linear_sum_assignment(cost)
        for i, j in zip(a, b):
            e = prefer[j]
            x, el, u, h, k = seq[ids[i]]
            if kind == "core" and (Z(e) < max(11, min(0.4 * highest, 24)) or strength[ids[i]] < 0.28 * Z(e)):
                continue
            if kind == "clean" and Z(e) < 11 and (u > 0.070 or u <= 0.0005 or strength[ids[i]] < 0.5 * Z(e)):
                continue
            m.atoms.append(
                Atom(
                    e + str(len(m.atoms) + 1),
                    e,
                    x,
                    u_iso=float(np.clip(u, 0.012, 0.048)) if el == e else 0.026,
                )
            )
            remaining[e] -= mult
    if m.atoms:
        return number(m)
