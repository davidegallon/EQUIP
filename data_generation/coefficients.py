"""Reproducible, quota-based sampling of the six stationary operator families."""
import math

import numpy as np

from configs import COEFFICIENT_NAMES, FAMILIES


def vector(case):
    return tuple(case[name] for name in COEFFICIENT_NAMES)


def spectral_gap(ax, ay, k):
    """Include every candidate below k² and a first candidate above it."""
    limit = math.ceil(k / (math.pi * math.sqrt(min(ax, ay)))) + 1
    squared = np.arange(1, limit + 1, dtype=float)**2
    spectrum = math.pi**2 * (ax * squared[:, None] + ay * squared[None, :])
    return float(np.min(np.abs(spectrum - k*k)))


def _log_uniform(rng, bounds):
    return math.exp(rng.uniform(*np.log(bounds)))


def _sample(cfg, family, rng, isotropic, fixed, negative):
    # The class is assigned before drawing coefficients. Rejection retries
    # within the same class, so spectral screening preserves the target mix.
    for _ in range(10000):
        ax = ay = 1.
        bx = by = c = d = beta = 0.
        if family in FAMILIES[:2]:
            if not isotropic:
                ax, ay = rng.uniform(*cfg["linear_diffusion"], size=2)
            if family == "helmholtz":
                helm = cfg["helmholtz"]
                k = 1. if fixed else rng.uniform(*helm["wavenumber"])
                if spectral_gap(ax, ay, k) < helm["gap_per_k"] * k:
                    continue
                c = -k*k
        else:
            advected = family in ("advection_diffusion", "nonlinear_advection")
            bounds = cfg["advection" if advected else "reaction"]["diffusion"]
            ax = _log_uniform(rng, bounds)
            ay = ax if isotropic else _log_uniform(rng, bounds)
            if advected:
                speed = rng.uniform(*cfg["advection"]["speed"])
                angle = rng.uniform(0., 2 * math.pi)
                bx, by = speed * math.cos(angle), speed * math.sin(angle)
                width = cfg["advection"]["min_layer_intervals"] / (cfg["grid_size"] - 1)
                if ax < abs(bx) * width or ay < abs(by) * width:
                    continue
            if family == "advection_diffusion":
                if rng.random() >= cfg["zero_linear_probability"]:
                    c = rng.uniform(*cfg["advection"]["linear_reaction"])
            else:
                reaction = cfg["reaction"]
                beta = _log_uniform(rng, reaction["cubic"])
                lambda1 = math.pi**2 * (ax + ay)
                if negative:
                    c = -lambda1 * max(1e-12, rng.uniform(0., reaction["negative_limit"]))
                elif family != "cubic_reaction" or rng.random() >= cfg["zero_linear_probability"]:
                    c = _log_uniform(rng, reaction["linear"])
                if family != "cubic_reaction":
                    limit = reaction["quadratic_factor"]
                    margin = c + lambda1 if negative else c
                    d = rng.uniform(-limit, limit) * math.sqrt(3 * beta * margin)
                if lambda1 + c - d*d / (3*beta) <= 0.:
                    raise ValueError("Nonpositive monotonicity margin")
        return dict(ax=float(ax), ay=float(ay), bx=bx, by=by, c=c, d=d, beta=beta)
    raise ValueError(f"No feasible {family} operator after 10,000 proposals")


def _quota(n, fraction):
    value = n * fraction
    if not 0 <= fraction <= 1 or abs(value - round(value)) > 1e-8:
        raise ValueError(f"Fraction {fraction} does not give a feasible integer quota for {n} rows")
    return round(value)


def plan(cfg, smoke=False):
    """Return all row assignments before any sources are solved."""
    seed = cfg["seed"]
    if type(seed) is not int or not 0 <= seed < 2**31 - 1:
        raise ValueError("Expected a nonnegative 31-bit seed")
    if cfg["grid_size"] != 256 or set(cfg["family_counts"]) != set(FAMILIES):
        raise ValueError("The scheduled generation requires six families on the 256 grid")
    rows = []
    seen = set()
    for fid, family in enumerate(FAMILIES):
        n = 3 if smoke else cfg["family_counts"][family]
        if type(n) is not int or n < 3:
            raise ValueError("Expected positive family sizes with all three splits")
        sizes = [1, 1, 1] if smoke else [_quota(n, p) for p in cfg["split_fractions"]]
        if len(sizes) != 3 or sum(sizes) != n or not min(sizes):
            raise ValueError("Require three nonempty splits covering the entire family")
        rng = np.random.default_rng([seed, fid, 9301])
        permutation = rng.permutation(n)
        iso_size = 1 if smoke else _quota(n, cfg["isotropic_fraction"])
        fixed_size = iso_size if family == "poisson" else 0
        if family == "helmholtz":
            fixed_size = 1 if smoke else _quota(n, cfg["helmholtz"]["fixed_fraction"])
            if fixed_size > iso_size:
                raise ValueError("Fixed Helmholtz operators must belong to the isotropic class")
        iso = set(permutation[:iso_size])
        fixed = set(permutation[:fixed_size])
        neg_size = (1 if smoke else _quota(n, cfg["reaction"]["negative_fraction"])) if fid >= 3 else 0
        negative = set(rng.permutation(n)[:neg_size])
        splits = rng.permutation(np.repeat(np.arange(3), sizes))
        audits = 0 if smoke else cfg["validation"]["audits_per_family"]
        if not 0 <= audits <= n:
            raise ValueError("Invalid number of independent audits")
        audit = set(rng.permutation(n)[:audits])
        for i in range(n):
            row = len(rows)
            op_seed = (seed << 32) + row + 1
            case = _sample(cfg, family, np.random.default_rng(op_seed), i in iso,
                           i in fixed, i in negative)
            if i not in fixed:
                key = vector(case)
                if key in seen:
                    raise ValueError(f"Repeated variable operator at row {row}")
                seen.add(key)
            case.update(row=row, family=family, family_id=fid, split=int(splits[i]),
                        operator_id=fid if i in fixed else row + 2, source_id=row,
                        source_seed=((seed+1) << 32) + row + 1, evaluation_protocol=int(i in fixed),
                        audit_required=i in audit)
            rows.append(case)
    return rows
