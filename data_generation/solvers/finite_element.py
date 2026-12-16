"""Independent biquadratic FEM with streamline stabilization for advective terms."""
import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ..forcing import quadrature_forcing

ASSEMBLY_CHUNK = 128


def shape1(t):
    return (np.stack((.5*t*(t-1), 1-t*t, .5*t*(t+1)), -1),
            np.stack((t-.5, -2*t, t+.5), -1),
            np.broadcast_to([1., -2., 1.], (*np.shape(t), 3)))


def shape2(points):
    vx, dx, ddx = shape1(points[..., 0])
    vy, dy, ddy = shape1(points[..., 1])
    def tensor(a, b):
        return (a[..., :, None] * b[..., None, :]).reshape(*points.shape[:-1], 9)
    return tensor(vx, vy), tensor(dx, vy), tensor(vx, dy), tensor(ddx, vy), tensor(vx, ddy)


def mesh_axis(cells, graded=False):
    edges = np.linspace(0., 1., cells+1)
    if graded:
        edges = .5*(1-np.cos(math.pi*edges))
    axis = np.empty(2*cells+1)
    axis[::2], axis[1::2] = edges, .5*(edges[:-1]+edges[1:])
    return axis


def elements(axis):
    count = (len(axis)-1)//2
    ix, iy = np.meshgrid(np.arange(count), np.arange(count), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    lx, ly = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    nodes = (2*ix[:, None]+lx.ravel())*len(axis) + 2*iy[:, None]+ly.ravel()
    return ix, iy, nodes


def quadrature(order):
    q, w = leggauss(order)
    x, y = np.meshgrid(q, q, indexing="ij")
    return np.stack((x.ravel(), y.ravel()), -1), (w[:, None]*w[None]).ravel()


def evaluate(reference, coords, gradients=False):
    """Evaluate Q2 fields or a trailing collection of fields in physical units."""
    axis, u = reference["axis"], reference["u"]
    coords = np.asarray(coords)
    if coords.shape[-1] != 2 or not np.isfinite(coords).all() or np.any(coords < 0) or np.any(coords > 1):
        raise ValueError("Coordinates must be finite and inside [0,1]^2")
    shape = coords.shape[:-1]
    coords = coords.reshape(-1, 2)
    edges = axis[::2]
    ix = np.clip(np.searchsorted(edges, coords[:, 0], side="right")-1, 0, len(edges)-2)
    iy = np.clip(np.searchsorted(edges, coords[:, 1], side="right")-1, 0, len(edges)-2)
    hx, hy = edges[ix+1]-edges[ix], edges[iy+1]-edges[iy]
    local = np.stack((2*(coords[:, 0]-edges[ix])/hx-1, 2*(coords[:, 1]-edges[iy])/hy-1), -1)
    phi, dx, dy, _, _ = shape2(local)
    offset = np.arange(3)
    nodal = u[2*ix[:, None, None]+offset[None, :, None],
              2*iy[:, None, None]+offset[None, None, :]]
    scalar = u.ndim == 2
    nodal = nodal.reshape(len(coords), 9, -1)
    value = np.einsum("qim,qi->qm", nodal, phi)
    value = value[:, 0].reshape(shape) if scalar else value.reshape(*shape, -1)
    if not gradients:
        return value
    gx = np.einsum("qim,qi->qm", nodal, dx)*2/hx[:, None]
    gy = np.einsum("qim,qi->qm", nodal, dy)*2/hy[:, None]
    grad = np.stack((gx, gy), -1)
    grad = grad[:, 0].reshape(*shape, 2) if scalar else grad.reshape(*shape, -1, 2)
    return value, grad


def _integral(left, right, weight):
    return np.einsum("eqi,eqj,eq->eij", left, right, weight, optimize=True)


class Q2Operator:
    """Sparse operator independent of source, with consistent SUPG reaction terms."""
    def __init__(self, coefficients, cells, order=6):
        self.coefficients = tuple(coefficients)
        self.cells, self.order = int(cells), int(order)
        ax, ay, bx, by, c, _, _ = self.coefficients
        self.advection = bool(bx != 0 or by != 0)
        self.axis = mesh_axis(cells, graded=self.advection)
        self.q, self.weights = quadrature(order)
        self.phi, self.dx, self.dy, self.ddx, self.ddy = shape2(self.q)
        self.ix, self.iy, self.nodes = elements(self.axis)
        self.hx = self.axis[2*self.ix+2]-self.axis[2*self.ix]
        self.hy = self.axis[2*self.iy+2]-self.axis[2*self.iy]
        self.size = len(self.axis)**2
        # Full connectivity is needed again for nonlinear Jacobians. Avoid
        # accumulating coordinate/source arrays across all elements.
        self.rows = np.broadcast_to(self.nodes[:, :, None], (*self.nodes.shape, 9)).ravel().copy()
        self.cols = np.broadcast_to(self.nodes[:, None, :], (len(self.nodes), 9, 9)).ravel().copy()
        entries = np.empty((len(self.nodes), 9, 9), dtype=np.float64)
        for start in range(0, len(self.nodes), ASSEMBLY_CHUNK):
            s = slice(start, start+ASSEMBLY_CHUNK)
            _, w, p, gx, gy, test = self._local(s)
            adv = bx*gx+by*gy
            block = _integral(gx, gx, ax*w)+_integral(gy, gy, ay*w)+_integral(p, adv+c*p, w)
            if self.advection:
                h1, h2 = self.hx[s], self.hy[s]
                strong = (-ax*self.ddx[None]*4/h1[:, None, None]**2
                          -ay*self.ddy[None]*4/h2[:, None, None]**2+adv+c*p)
                block += _integral(test-p, strong, w)
            entries[s] = block
        full = coo_matrix((entries.ravel(), (self.rows, self.cols)), shape=(self.size, self.size)).tocsc()
        self.interior = np.arange(self.size).reshape(len(self.axis), len(self.axis))[1:-1, 1:-1].ravel()
        self.matrix = full[self.interior][:, self.interior]
        self.factor = splu(self.matrix)

    def _local(self, s):
        h1, h2 = self.hx[s], self.hy[s]
        coords = np.stack((self.axis[2*self.ix[s], None]+(self.q[None, :, 0]+1)*h1[:, None]/2,
                           self.axis[2*self.iy[s], None]+(self.q[None, :, 1]+1)*h2[:, None]/2), -1)
        w = self.weights[None]*h1[:, None]*h2[:, None]/4
        gx, gy = self.dx[None]*2/h1[:, None, None], self.dy[None]*2/h2[:, None, None]
        p = np.broadcast_to(self.phi, gx.shape)
        test = p
        if self.advection:
            ax, ay, bx, by, *_ = self.coefficients
            speed = math.hypot(bx, by)
            epsilon = (ax*bx*bx+ay*by*by)/(speed*speed)
            h = speed/(abs(bx)/h1+abs(by)/h2)
            pe = speed*h/(2*epsilon)
            # Separate the small-Pe branch to avoid cancellation at zero speed.
            factor = np.empty_like(pe)
            small = pe < 1e-3
            factor[small] = pe[small]/3-pe[small]**3/45
            factor[~small] = 1/np.tanh(pe[~small])-1/pe[~small]
            tau = h/(2*speed)*factor
            test = p+tau[:, None, None]*(bx*gx+by*gy)
        return coords, w, p, gx, gy, test

    def load(self, source):
        load = np.zeros(self.size)
        for start in range(0, len(self.nodes), ASSEMBLY_CHUNK):
            s = slice(start, start+ASSEMBLY_CHUNK)
            coords, w, _, _, _, test = self._local(s)
            f = np.asarray(quadrature_forcing(source, coords), dtype=np.float64)
            if f.shape != coords.shape[:-1] or not np.isfinite(f).all():
                raise ValueError("Source evaluator returned invalid quadrature values")
            local = np.einsum("eqi,eq->ei", test, w*f, optimize=True)
            np.add.at(load, self.nodes[s].ravel(), local.ravel())
        return load[self.interior]

    def nonlinear(self, field, jacobian):
        _, _, _, _, _, d, beta = self.coefficients
        vector = np.zeros(self.size)
        entries = np.empty((len(self.nodes), 9, 9)) if jacobian else None
        for start in range(0, len(self.nodes), ASSEMBLY_CHUNK):
            s = slice(start, start+ASSEMBLY_CHUNK)
            _, w, p, _, _, test = self._local(s)
            values = field[self.nodes[s]] @ self.phi.T
            local = np.einsum("eqi,eq->ei", test, w*(d*values**2+beta*values**3), optimize=True)
            np.add.at(vector, self.nodes[s].ravel(), local.ravel())
            if jacobian:
                entries[s] = _integral(test, p, w*(2*d*values+3*beta*values**2))
        if not jacobian:
            return vector[self.interior]
        tangent = coo_matrix((entries.ravel(), (self.rows, self.cols)), shape=(self.size, self.size)).tocsc()
        return vector[self.interior], tangent[self.interior][:, self.interior]

    def solve(self, source, *, initial=None):
        load = self.load(source)
        load_norm = max(float(np.linalg.norm(load)), 1e-30)
        nonlinear = self.coefficients[-2] != 0 or self.coefficients[-1] != 0
        if nonlinear and initial is not None:
            u = _initial_field(initial, self.axis)
        else:
            u = np.zeros(self.size)
            u[self.interior] = self.factor.solve(load)
        if nonlinear:
            for iterations in range(41):
                # An already-converged quadrature-check seed needs no Jacobian.
                if iterations == 0 and initial is not None:
                    reaction = self.nonlinear(u, False)
                    if np.linalg.norm(self.matrix @ u[self.interior]+reaction-load) <= 1e-10*load_norm:
                        break
                reaction, tangent = self.nonlinear(u, True)
                res = self.matrix @ u[self.interior]+reaction-load
                norm = float(np.linalg.norm(res))
                if norm <= 1e-10*load_norm:
                    break
                if iterations == 40:
                    raise RuntimeError("Quadratic/cubic Newton did not converge in 40 updates")
                direction = splu(self.matrix+tangent).solve(-res)
                rate = 1.
                for _ in range(20):
                    trial = u.copy()
                    trial[self.interior] += rate*direction
                    residual = self.matrix @ trial[self.interior]+self.nonlinear(trial, False)-load
                    if np.isfinite(residual).all() and np.linalg.norm(residual) < norm:
                        u = trial
                        break
                    rate *= .5
                else:
                    raise RuntimeError("Quadratic/cubic Newton line search failed")
        residual = self.matrix @ u[self.interior]-load
        if nonlinear:
            residual += self.nonlinear(u, False)
        relative = float(np.linalg.norm(residual)/load_norm)
        if not np.isfinite(u).all() or not np.isfinite(relative) or relative > 1e-8:
            raise RuntimeError(f"Reference algebraic residual failed: {relative}")
        return {"axis": self.axis, "u": u.reshape(len(self.axis), len(self.axis))}


def _initial_field(reference, axis):
    """Evaluate the previous Q2 field at new nodes, with exact zero boundaries."""
    source_axis, field = np.asarray(reference["axis"]), np.asarray(reference["u"])
    if field.shape != (len(source_axis), len(source_axis)) or not np.isfinite(field).all():
        raise ValueError("Invalid warm-start reference")
    if np.array_equal(source_axis, axis):
        result = np.array(field, dtype=np.float64, copy=True)
    else:
        result = np.empty((len(axis), len(axis)), dtype=np.float64)
        # Avoid materializing interpolation data for every fine-mesh node at once.
        for start in range(0, len(axis), 16):
            x, y = np.meshgrid(axis[start:start+16], axis, indexing="ij")
            result[start:start+16] = evaluate(reference, np.stack((x, y), -1))
    result[[0, -1], :] = 0.
    result[:, [0, -1]] = 0.
    return result.ravel()


def compare_references(coarse, fine):
    """Integrate field and gradient changes on the finer mesh, including layers."""
    totals = np.zeros(4)
    q, weights = quadrature(3)
    axis = fine["axis"]
    ix, iy, _ = elements(axis)
    for start in range(0, len(ix), ASSEMBLY_CHUNK):
        ex, ey = ix[start:start+ASSEMBLY_CHUNK], iy[start:start+ASSEMBLY_CHUNK]
        hx, hy = axis[2*ex+2]-axis[2*ex], axis[2*ey+2]-axis[2*ey]
        coords = np.stack((axis[2*ex, None]+(q[None, :, 0]+1)*hx[:, None]/2,
                           axis[2*ey, None]+(q[None, :, 1]+1)*hy[:, None]/2), -1)
        measure = weights[None]*hx[:, None]*hy[:, None]/4
        a, ga = evaluate(coarse, coords, True)
        b, gb = evaluate(fine, coords, True)
        totals += [np.sum(measure*(a-b)**2), np.sum(measure*b*b),
                   np.sum(measure[..., None]*(ga-gb)**2), np.sum(measure[..., None]*gb*gb)]
    return dict(relative_l2_change=float(np.sqrt(totals[0]/max(totals[1], 1e-30))),
                relative_gradient_change=float(np.sqrt(totals[2]/max(totals[3], 1e-30))),
                scope="this sampled operator and source")
