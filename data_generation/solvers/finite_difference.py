"""Centered finite differences with a damped Newton solve for nonlinear reactions."""
import math

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu

from ..forcing import forcing_grid


def fd_matrix(case, nodes):
    n, h = nodes-2, 1/(nodes-1)
    d2 = diags((np.ones(n-1), -2*np.ones(n), np.ones(n-1)), (-1, 0, 1), format="csc")/h**2
    d1 = diags((-np.ones(n-1), np.ones(n-1)), (-1, 1), shape=(n, n), format="csc")/(2*h)
    unit = eye(n, format="csc")
    return (-case["ax"]*kron(d2, unit)-case["ay"]*kron(unit, d2)
            +case["bx"]*kron(d1, unit)+case["by"]*kron(unit, d1)
            +case["c"]*eye(n*n)).tocsc()


def solve(case, coeff, nodes, initial=None):
    """Use a coarser-grid predictor to initialize Newton iterations."""
    h = 1/(nodes-1)
    beta, d = case["beta"], case["d"]
    discrete_lambda1 = 4*(case["ax"]+case["ay"])/h**2*math.sin(math.pi*h/2)**2
    margin = discrete_lambda1+case["c"]-(d*d/(3*beta) if beta else 0)
    if margin <= 0:
        raise ValueError("Discrete FD monotonicity margin is not positive")
    axis = np.linspace(0, 1, nodes)
    forcing = forcing_grid(coeff, axis)
    rhs = forcing[1:-1, 1:-1].ravel()
    matrix = fd_matrix(case, nodes)
    nonlinear = beta != 0 or d != 0
    if initial is not None and nonlinear:
        interp = RectBivariateSpline(initial["axis"], initial["axis"], initial["u"])
        u = interp(axis[1:-1], axis[1:-1]).ravel()
    else:
        u = splu(matrix).solve(rhs)
    scale = max(float(np.linalg.norm(rhs)), 1e-30)
    def residual(value):
        return matrix @ value+d*value**2+beta*value**3-rhs
    if nonlinear:
        for iterations in range(41):
            res = residual(u)
            norm = float(np.linalg.norm(res))
            if norm <= 1e-10*scale:
                break
            if iterations == 40:
                raise RuntimeError("Newton exceeded 40 updates")
            jac = matrix+diags(2*d*u+3*beta*u*u, format="csc")
            direction = splu(jac.tocsc()).solve(-res)
            rate = 1.
            for _ in range(20):
                trial = u+rate*direction
                trial_norm = float(np.linalg.norm(residual(trial)))
                if np.isfinite(trial_norm) and trial_norm < (1-1e-4*rate)*norm:
                    u = trial
                    break
                rate *= .5
            else:
                raise RuntimeError("Newton line search failed")
    relative = float(np.linalg.norm(residual(u))/scale)
    if not np.isfinite(u).all() or not np.isfinite(relative) or relative > 1e-8:
        raise RuntimeError("FD algebraic residual failed: %r" % relative)
    field = np.zeros((nodes, nodes))
    field[1:-1, 1:-1] = u.reshape(nodes-2, nodes-2)
    return {"axis": axis, "u": field}


def interpolate(solution, points, axis):
    spline = RectBivariateSpline(solution["axis"], solution["axis"], solution["u"])
    values = np.column_stack([spline.ev(points[:, 0], points[:, 1], dx=dx, dy=dy)
                              for dx, dy in ((0, 0), (1, 0), (0, 1))])
    return spline(axis, axis), values
