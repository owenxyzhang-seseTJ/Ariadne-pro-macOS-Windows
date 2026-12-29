"""Evaluate joint modulus and sparse density projections for inversion-symmetric two-domain data."""

import copy
import sys
import numpy as np
from scipy import fft
from scipy.sparse import diags
from ariadne_xtal import Atom, Structure
from ariadne_xtal.io import write_structure
from ariadne_xtal.scattering import atomic_form_factor
from ariadne_xtal.symmetry import unique_sites
from mixture import ROOT, load_mixture, read
from physics import metric_from, inventory, number, dump
from jointfit import fit_grouped, amp, summarize, sortsites
from orbit import add, peaks
from orbit_seed import normalized_hkl
from scipy.fft import rfftn, irfftn
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import traceback


@lru_cache(maxsize=1)
def observations(key):
    return load_mixture(key)


@lru_cache(maxsize=6)
def proxy_intensities(key, frac):
    _, r, _ = observations(key)
    return normalized_hkl(r, np.array([frac, 1 - frac]), "nnls", full_grid=True).intensity


@lru_cache(maxsize=3)
def grid(key, sh):
    _, r, _ = observations(key)
    if r.sg.number != 2:
        raise ValueError("Contrast requires inversion-related sites in P -1.")
    shape = np.array(sh)
    h = r.h[:, ::-1].copy()
    h[h[:, 2] < 0] *= -1
    realshape = (*sh[:2], sh[2] // 2 + 1)
    size = np.prod(shape)
    idx = np.ravel_multi_index(tuple((h % shape).T), realshape)
    inv = np.where(h[:, 2] == 0)[0]
    ix2 = np.ravel_multi_index(tuple((-h[inv] % shape).T), realshape)
    if np.intersect1d(idx, ix2).size:
        raise ValueError("Friedel pair collides on the FFT grid.")
    q = r.q
    tab = np.indices(realshape).reshape(3, -1).T
    tab = np.where(tab > shape / 2, tab - shape, tab)
    band = r.c.stol_sq(tab[:, ::-1]) <= q.max() + 1.0e-6
    shade = np.ones_like(band, dtype=np.float32)
    shade[~band] = 0.15
    shade[0] = 0.0
    return size, shape, realshape, idx, inv, ix2, shade


@lru_cache(maxsize=8)
def weights(key, frac, u):
    meta, r, _ = observations(key)
    q = r.q
    a = np.array([frac, 1 - frac])
    M = r.matrix(a)
    power = sum(n * atomic_form_factor(l, q) ** 2 for l, n in meta["counts"].items()) * np.exp(
        -16 * np.pi**2 * u * q
    )
    norm = M @ power
    ok = r.s < np.maximum(13.0 * np.median(r.s), 0.14 * r.y)
    scale = np.mean(r.y[ok] / norm[ok])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Non-positive work intensity scale.")
    power *= scale
    norm = M @ power
    good = ok & (r.s < norm * 3.0)
    row = np.where(good, 1.0, 0.0)
    calc = power[r.j] / norm[r.i] * a[r.tag]
    conf = (1 / (1 + (r.s / (0.33 * norm + 0.12 * r.y.clip(0))) ** 2)) * row
    w = conf[r.i] * calc
    den = np.bincount(r.j, w, minlength=r.m)
    amp = np.sqrt(np.maximum(0.003, r.y / norm)).astype("f")
    O = (M @ diags(power)).tocsr()
    O = (diags(1 / norm) @ O).tocsr().astype("f")
    back = (diags(1.0 / np.maximum(0.12, den)) @ O.T @ diags(conf)).tocsr().astype("f")
    base = np.maximum(0.0, 1.0 - den / 0.12).astype("f")
    proxy = np.sqrt(np.maximum(0.0001, proxy_intensities(key, frac) / power)).astype("f")
    return O, back, base, proxy, amp, conf.astype("f"), a


def find_symmetry(r):
    # Seek a non-identity involution with approximately conserved resolution.
    a = r.initial()
    I = normalized_hkl(r, a, "nnls", full_grid=True)
    curve = sum(n * atomic_form_factor(l, r.q) ** 2 for l, n in r.meta["counts"].items()) * np.exp(
        -16 * np.pi**2 * 0.033 * r.q
    )
    E = np.sqrt(np.maximum(0.0, I.intensity / curve))
    lookup = {tuple(t): i for i, t in enumerate(r.h)}
    lookup.update({tuple(-t): i for i, t in enumerate(r.h)})
    n = r.m
    best = []
    for m, t, l, o in product(range(-1, 2), repeat=4):
        if abs(m * o - t * l) != 1:
            continue
        for c, d in product(range(-1, 2), repeat=2):
            Q = np.array([[1, 0, 0], [c, m, t], [d, l, o]])
            if np.any(Q @ Q != np.eye(3)):
                continue
            j = np.array([lookup.get(tuple(z), -1) for z in r.h @ Q.T])
            i = np.where((j >= 0) & (j != np.arange(n)))[0]
            if len(i) < max(30, 0.25 * n):
                continue
            j = j[i]
            err = np.median(abs(r.q[i] - r.q[j])) / max(r.q)
            if err > 0.055:
                continue
            corr = float(np.corrcoef(E[i], E[j])[0, 1])
            if np.isfinite(corr):
                best.append((corr, int(len(i) // 2), float(err), Q.tolist()))
    return max(best) if best else (0.0, 0, 0.0, np.eye(3, dtype=int).tolist())


def one(arg):
    k, z, epochs, Q, sh = arg
    rng = np.random.default_rng(150742 + z)
    sh = tuple(sh)
    frac = float(rng.choice([0.55, 0.535, 0.565, 0.45, 0.465, 0.425]))
    if z % 8 == 0:
        frac = 0.55
    u = float(rng.choice([0.016, 0.020, 0.024, 0.027, 0.031, 0.033]))
    _, r, _ = observations(k)
    size, shape, realshape, idx, inv, ix2, shade = grid(k, sh)
    O, back, base, proxy, amp, conf, a = weights(k, frac, u)
    blend = float(rng.choice([0.0, 0.1, 0.22, 0.40, 0.6]))
    t = float(rng.choice([0.25, 0.42, 0.59, 0.72, 0.92, 0.98]))
    gamma = float(rng.choice([0.71, 0.85, 0.93, 0.99]))
    high = float(rng.choice([0.0, 0.20, 0.38, 0.66]))
    shade = np.where(shade == 0.15, high, gamma).astype("f")
    shade[0] = 0
    count = int(sum(r.meta["counts"].values()) * size / np.linalg.det(r.c.matrix) * rng.uniform(0.11, 0.48))
    count = max(1, min(int(size) - 1, count))
    mode = z % 5
    seed = rng.normal(size=sh).astype("f")
    # Fourier projection on overlap groups, with positive or negative signs and retained unmeasured coefficients.
    glide = 0
    shift = sh[1] // 2 if (z // 3) % 2 else 0
    strength = (
        float(rng.choice([0.33, 0.4, 0.49, 0.5, 0.45, 0.48])) if Q != np.eye(3, dtype=int).tolist() else 0.0
    )
    if strength:
        mirror = np.indices(sh).reshape(3, -1)
        U = np.asarray(Q)[::-1, ::-1].T
        image = np.rint((U @ (mirror / shape[:, None])) * shape[:, None]).astype(int)
        image += np.array([[0], [shift], [glide]])
        mirror = np.ravel_multi_index(tuple(image % shape[:, None]), sh)
        del image

    def project(x):
        h = rfftn(x, workers=1)
        v = h.real.ravel()
        f = v[idx].copy()
        A = np.sqrt(np.maximum(O @ (f * f), 1.0e-8))
        dist = A - amp
        adapt = f * (base + back @ (amp / A))
        v *= shade
        v[idx] = (1 - blend) * adapt + blend * ((1 - base) * np.copysign(proxy, f) + base * f)
        v[ix2] = v[idx[inv]]
        rho = irfftn(v.reshape(realshape), s=sh, workers=1)
        if strength:
            rho += strength * (rho.ravel()[mirror].reshape(sh) - rho)
        return rho, float((dist * conf) @ dist)

    x, _ = project(seed / np.sqrt(size).astype("f"))
    if z % 11 == 0:
        x = irfftn(abs(rfftn(x)), s=sh)
    a0 = x
    for it in range(epochs):
        if it % 8 == 0:
            if not np.isfinite(x).all():
                return
            if it > 0 and np.max(np.abs(x)) > 0.3:
                x, _ = project(a0)
            cut = (
                np.partition(x.ravel(), -count)[-count]
                if mode in [0, 1, 3]
                else float((1.3 + count / (size * 0.04)) * x.std())
            )
        a0 = np.where(x > cut, x - cut * (0.32 if mode == 1 else 0), 0.0)
        y, err = project(2 * a0 - x)
        if mode == 3:
            x = t * (x - a0 + y) + (1.0 - t) * a0
        else:
            x += t * (y - a0)
        if it % 175 == 174 and z % 4 == 0:
            x, _ = project(a0)
    rho, _ = project(a0)
    for it in range(34):
        if it > 17:
            strength *= 0.82
        rho, dist = project(np.maximum(rho - (1.35 if it % 2 else 0.8) * rho.std(), 0.0))
    rho = rho.transpose(2, 1, 0)
    pts, v = peaks(rho)
    m = Structure(r.c, [], r.meta["sg"], r.meta["wavelength"])
    add(m, r.meta["counts"], pts, limit=180, minsep=1.09, sp=False)
    if inventory(m) != r.meta["counts"]:
        return
    try:
        b = a.copy()
        m, b = fit_grouped(m, r, b, steps=18, mode="grow", warm=True)
        m, b = fit_grouped(m, r, b, steps=14, mode="full")
        res = amp_err(m, r, b)
        return res, z, m.atoms, b
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return


def amp_err(m, r, b):
    ok = r.s < np.maximum(13.0 * np.median(r.s), 0.14 * r.y)
    return metric_from(amp(m, r, b)[ok], r.y[ok])["L2"]


def robust(m, r, b, cycles=6, ratio=0.07, floor=0.03):
    b = np.array(b)
    g = copy.copy(r)
    den = np.mean(r.fo**2)
    for i in range(cycles):
        pow = amp(m, r, b) ** 2
        weights = 1.0 / (np.hypot(r.s, 0.1 * pow + den * 0.06))
        sc = np.dot(r.y * weights, pow * weights) / np.dot(pow * weights, pow * weights)
        y = pow * sc
        g.s = np.sqrt(
            r.s**2 + (floor * den) ** 2 + (ratio * y) ** 2 + (np.abs(r.y - y) / (2.5 if i else 4.0)) ** 2
        )
        m, b = fit_grouped(m, g, b, steps=12, mode="full")
    return m, b


def near(m, p, d=1.7):
    seq = []
    for i, t in enumerate(m.atoms):
        for j, _ in unique_sites(m, t):
            v = j - p
            v = v - np.rint(v)
            L = np.linalg.norm(m.cell.matrix @ v)
            if 0.1 < L < d:
                seq.append((i, L, v))
    return seq


def linear(m):
    a = copy.deepcopy(m)
    a.atoms.pop(int(np.argmax([x.u_iso for x in a.atoms])))
    for i, atom in enumerate(a.atoms):
        edges = near(a, atom.frac)
        if len(edges) != 1:
            continue
        j, L, d = edges[0]
        nbr = near(a, a.atoms[j].frac)
        if L < 1.29 or L > 1.60 or len(nbr) != 3:
            continue
        yield (
            number(
                Structure(
                    a.cell,
                    copy.deepcopy(a.atoms)
                    + [
                        Atom(
                            "X",
                            m.atoms[int(np.argmax([x.u_iso for x in m.atoms]))].element,
                            (atom.frac - d * 1.15 / L) % 1,
                            u_iso=0.04,
                        )
                    ],
                    a.spacegroup,
                    a.wavelength,
                )
            ),
            i,
            j,
        )


def search(k, branch):
    meta, r, s = load_mixture(k)
    target = ROOT / "products" / k / branch
    target.mkdir(exist_ok=True, parents=True)
    if (target / "complete.json").exists():
        return
    report = dict(
        arm=branch,
        case=k,
        engine="AriadneXL",
        input_count=r.n,
        exit=0,
        errors=[],
        unavailable=False,
        candidates=[],
    )
    try:
        if r.d != 2 or r.sg.number != 2 or not all(n % 2 == 0 for n in meta["counts"].values()):
            raise ValueError(
                "This density projection requires two domains and inversion-related pairs of sites in P -1."
            )
        cc, pairs, err, Q = find_symmetry(r)
        report.update(correlation=cc, paired_indices=pairs, resolution_mismatch=err, operator=Q)
        if cc < 0.30:
            Q = np.eye(3, dtype=int).tolist()
        start = {"D": 0, "E": 864, "G": 1728}[branch]
        config = read(ROOT / "manifest.json")["contrast"]
        cycles = config["cycles"][branch]
        number_of_starts = config["starts"]
        workers = min(config["workers"], number_of_starts)
        # Fixed seed blocks. Grids are smooth multiples of four with an equal b,c sampling count.
        grids = []
        for spacing in (0.36, 0.33, 0.275):
            smooth = lambda z: next(
                v for v in range(z, z + 512) if v % 4 == 0 and fft.next_fast_len(v, real=True) == v
            )
            yz = smooth(max(int(np.ceil(max(r.c.b, r.c.c) / spacing)), int(2 * abs(r.h[:, 1:]).max() + 1)))
            x = smooth(max(int(np.ceil(r.c.a / spacing)), int(2 * abs(r.h[:, 0]).max() + 1)))
            grids.append((yz, yz, x))
        report.update(
            grids=grids,
            applied_operator=Q,
            workers=workers,
            initial_seeds=[start, start + number_of_starts - 1],
            iterations=cycles,
        )
        jobs = [(k, z, cycles, Q, grids[z % 3]) for z in range(start, start + number_of_starts)]
        if workers == 1:
            trials = [v for v in map(one, jobs) if v is not None]
        else:
            with ProcessPoolExecutor(workers) as pool:
                trials = [
                    v
                    for v in pool.map(one, jobs, chunksize=min(4, max(1, len(jobs) // workers)))
                    if v is not None
                ]
        trials.sort(key=lambda v: v[:2])
        report["valid_starts"] = len(trials)
        report["starts"] = [dict(seed=z, amplitude_error=res) for res, z, m, b in trials]
        keep = []
        for res, z, atoms, b in trials[:3]:
            m = Structure(r.c, atoms, r.meta["sg"], r.meta["wavelength"])
            # The largest displacement parameter identifies a candidate for extrapolation.
            # All one-bond termini next to a three-coordinate centre are considered equally.
            models = [("unextended", copy.deepcopy(m))]
            if max(t.u_iso for t in m.atoms) > 0.095:
                models.extend(("extend_" + str(i + 1), v) for v, i, j in linear(m))
            for route, q in models:
                if inventory(q) != meta["counts"]:
                    continue
                for t in q.atoms:
                    t.u_iso = 0.034
                try:
                    n, a = robust(q, r, b)
                    # Assign elements in scattering order at equal multiplicity.
                    n = sortsites(n, r, a, True)
                    n, a = robust(n, r, a)
                    v = summarize(n, r, s, a)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    report["errors"].append(dict(seed=z, route=route, error=type(exc).__name__))
                    continue
                metric = amp_err(n, r, a) + 0.035 * (v["U_high"] + v["isolated_CN"] + v["close_under_0_95"])
                keep.append((metric, z, route, n, a, v))
        keep.sort(key=lambda row: row[0])
        report["refinements"] = [
            dict(seed=z, action=route, screen=err, **v) for err, z, route, n, a, v in keep
        ]
        for err, z, route, n, a, v in keep[:3]:
            if report["candidates"] and err > keep[0][0] + 0.055:
                break
            uid = "C" + str(1 + len(report["candidates"]))
            write_structure(n, target / (uid + ".json"))
            report["candidates"].append(dict(id=uid, tag="seed_%s_%s" % (z, route), **v))
        report["raw_count"] = len(keep)
    except Exception as exc:
        traceback.print_exc()
        report.update(exit=1, errors=[type(exc).__name__ + " " + str(exc)[:165]])
    report["count"] = len(report["candidates"])
    tmp = target / "complete.part"
    dump(tmp, report)
    tmp.replace(target / "complete.json")


if __name__ == "__main__":
    search(*sys.argv[1:])
