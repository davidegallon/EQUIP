"""Canonical prefix encoding of the six stationary PDE families.

COEF carries a signed physical multiplier or an integer exponent, according to
its position in the tree. All polynomial terms, including first powers, carry
an explicit exponent. F denotes the source field and has no numerical payload.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from configs import COEFFICIENT_NAMES


VOCAB = {name: i for i, name in enumerate(('PAD', 'EQ', 'ADD', 'MUL', 'POW', 'DX', 'DY', 'U', 'F', 'COEF'))}
_NAMES = tuple(VOCAB)
_ARITY = dict(EQ=2, ADD=2, MUL=2, POW=2, DX=1, DY=1, U=0, F=0, COEF=0)
VERSION = 'stationary_prefix_explicit_coef_power_v1'


def _sum(terms):
    """Right-associated ADD; preserve the order of the named physical slots."""
    if not terms:
        return [('COEF', 0)]
    total = terms[-1]
    for term in reversed(terms[:-1]):
        total = [('ADD', 0)] + term + total
    return total


# The equation encoder has a fixed number of learned positional embeddings.
MAX_TOKENS = 69
_NUM_COEFFICIENTS = len(COEFFICIENT_NAMES)


def _power_term(index, exponent):
    # Numeric payloads are gathered from [0, ax, ay, bx, by, c, d, beta, 1, 2, 3].
    return [('MUL', 0), ('COEF', index + 1), ('POW', 0), ('U', 0),
            ('COEF', _NUM_COEFFICIENTS + exponent)]


def _template(bits):
    terms = []
    for i, axis in enumerate(('DX', 'DY')):
        if bits & (1 << i):
            terms.append([('MUL', 0), ('COEF', i+1), (axis, 0), (axis, 0), ('U', 0)])
    for i, axis in enumerate(('DX', 'DY'), start=2):
        if bits & (1 << i):
            terms.append([(axis, 0)] + _power_term(i, 1))
    reaction = [_power_term(i, i-3) for i in range(4, 7) if bits & (1 << i)]
    if reaction:
        terms.append(_sum(reaction))
    return [('EQ', 0)] + _sum(terms) + [('F', 0)]


@lru_cache(maxsize=1)
def _templates():
    """Build the prefix expression for each combination of active terms."""
    ids = np.zeros((1 << _NUM_COEFFICIENTS, MAX_TOKENS), dtype=np.uint8)
    sources = np.zeros_like(ids)
    for bits in range(len(ids)):
        program = _template(bits)
        ids[bits, :len(program)] = [VOCAB[name] for name, _ in program]
        sources[bits, :len(program)] = [source for _, source in program]
    return torch.from_numpy(ids), torch.from_numpy(sources)


class EquationTokenizer(nn.Module):
    """Batched device-side lookup of canonical token IDs, aligned values, and padding."""
    def __init__(self):
        super().__init__()
        ids, sources = _templates()
        self.register_buffer('token_table', ids, persistent=False)
        self.register_buffer('source_table', sources, persistent=False)
        self.register_buffer('bits', 1 << torch.arange(_NUM_COEFFICIENTS, dtype=torch.int64), persistent=False)
        self.register_buffer('degrees', torch.tensor([1, 2, 3]), persistent=False)

    def forward(self, coefficients):
        if coefficients.ndim != 2 or coefficients.shape[1] != _NUM_COEFFICIENTS or not coefficients.is_floating_point():
            raise ValueError('Expected floating physical coefficients with shape (batch,7)')
        finite = torch.isfinite(coefficients).all()
        if coefficients.is_cuda:
            torch._assert_async(finite, 'Nonfinite physical coefficient')
        elif not bool(finite):
            raise ValueError('Nonfinite physical coefficient')
        key = (coefficients.ne(0).to(torch.int64) * self.bits).sum(dim=1)
        ids = self.token_table.index_select(0, key).long()
        indices = self.source_table.index_select(0, key).long()
        # Diffusion enters the LHS with a minus sign in the stationary operator.
        values = torch.cat((coefficients.new_zeros((len(coefficients), 1)), -coefficients[:, :2],
                            coefficients[:, 2:], self.degrees.to(coefficients).expand(len(coefficients), -1)), dim=1)
        return ids, values.gather(1, indices), ids.eq(VOCAB['PAD'])


@dataclass(frozen=True)
class Node:
    op: str
    children: tuple = ()
    value: float = 0.


def parse(ids, values, padding_mask):
    """Parse one encoded equation strictly (a CPU diagnostic, outside training)."""
    ids, values, padding_mask = (torch.as_tensor(x).detach().cpu() for x in (ids, values, padding_mask))
    if (ids.ndim != 1 or ids.dtype != torch.long or not len(ids) or ids.shape != values.shape
            or ids.shape != padding_mask.shape or padding_mask.dtype != torch.bool):
        raise ValueError('Expected matching one-dimensional IDs, values and Boolean padding mask')
    if not torch.equal(ids.eq(VOCAB['PAD']), padding_mask):
        raise ValueError('Token IDs and padding mask differ')
    count = int((~padding_mask).sum())
    if bool(padding_mask[:count].any()):
        raise ValueError('Padding must be trailing')
    if not bool(torch.isfinite(values).all()) or bool(values[ids != VOCAB['COEF']].ne(0).any()):
        raise ValueError('Only COEF may carry a finite nonzero value')
    token_ids, payload = ids[:count].tolist(), values[:count].tolist()

    def node(pos):
        if pos >= count:
            raise ValueError('Incomplete prefix expression')
        if not 0 < token_ids[pos] < len(_NAMES):
            raise ValueError('Unknown token ID')
        name = _NAMES[token_ids[pos]]
        val = float(payload[pos])
        pos += 1
        children = []
        for _ in range(_ARITY[name]):
            child, pos = node(pos)
            children.append(child)
        if name == 'POW':
            base, exponent = children
            if base.op != 'U' or exponent.op != 'COEF' or exponent.value not in (1., 2., 3.):
                raise ValueError('POW requires U and the explicit exponent COEF(1), COEF(2) or COEF(3)')
        return Node(name, tuple(children), val), pos

    tree, end = node(0)
    if end != count or tree.op != 'EQ' or tree.children[1].op != 'F':
        raise ValueError('Expected exactly EQ LHS F')
    def check_lhs(expr):
        if expr.op in ('F', 'EQ'):
            raise ValueError('F and EQ cannot occur inside the operator')
        for child in expr.children:
            check_lhs(child)
    check_lhs(tree.children[0])
    return tree


def evaluate_residual(tree, coords, u, f):
    """Interpret a parsed equation on differentiable pointwise u(x,y), for audits."""
    def evaluate(expr):
        if expr.op == 'U':
            return u
        if expr.op == 'COEF':
            return torch.full_like(u, expr.value)
        a = evaluate(expr.children[0])
        if expr.op in ('DX', 'DY'):
            grad = (torch.autograd.grad(a.sum(), coords, create_graph=True, retain_graph=True, allow_unused=True)[0]
                    if a.requires_grad else None)
            return torch.zeros_like(u) if grad is None else grad[..., int(expr.op == 'DY')]
        if expr.op == 'POW':
            return a.pow(int(expr.children[1].value))
        b = evaluate(expr.children[1])
        if expr.op == 'MUL':
            return a*b
        if expr.op == 'ADD':
            return a+b
        raise ValueError(f'Unexpected operator {expr.op}')
    return evaluate(tree.children[0]) - f
