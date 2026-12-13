"""Exact local and restricted two-qubit synthesis, up to global phase.

Represent SU(2) by the first row (z,w), with second row (-w*,z*).
All lists of gates are in execution order. Products below are matrix products.
"""

from cmath import exp, phase
from math import atan2, cos, hypot, pi, remainder, sin, tau

from .circuits import Op
from .matching import TOL, near

_I = (1 + 0j, 0j)
_MINUS_I_Z = (-1j, 0j)  # Z = i * RZ(pi)


def _mul(left, right):
    a, b = left
    z, w = right
    return a * z - b * w.conjugate(), a * w + b * z.conjugate()


def _adjoint(u):
    z, w = u
    return z.conjugate(), -w


def _unitary(op):
    if op.kind == "rz":
        return exp(-0.5j * op.angle), 0j
    if op.kind == "px":
        return cos(op.angle / 2), 1j * exp(1j * op.phase) * sin(op.angle / 2)
    raise ValueError("Expected a one-qubit operation")


def _emit(q, u):
    """Emit RZ then PX. At a full flip the free Z angle can be zero."""
    z, w = u
    g = -2 * phase(z) if abs(z) > TOL else 0.0
    out = []
    if not near(g, 0):
        out.append(Op("rz", q, remainder(g, tau)))
    if abs(w) > TOL:
        axis = remainder(phase(w) - pi / 2 - g / 2, tau)
        out.append(Op("px", q, 2 * atan2(abs(w), abs(z)), axis))
    return out


def local_block(block):
    u = _I
    for gate in block:
        u = _mul(_unitary(gate), u)
    return _emit(block[0].q, u)


def _basis(x, y, z):
    """A PX rotation V such that V Z V† points along (x,y,z)."""
    angle = atan2(hypot(x, y), z)
    return cos(angle / 2), 1j * exp(1j * atan2(x, y)) * sin(angle / 2)


def _controlled(target, control, u0, u1, relative_phase, control_out=_I):
    """Apply u0 or exp(i*relative_phase) u1, then control_out on the control."""
    z, w = _mul(u1, _adjoint(u0))
    # W = u1 u0† = c I + i (x X + y Y + z_axis Z).
    c, x, y, z_axis = z.real, w.imag, w.real, z.imag
    radius = hypot(x, y, z_axis)
    if radius <= TOL:
        # W is scalar, so only the relative phase survives on the control.
        if c < 0:
            relative_phase += pi
        bases = ()
    elif abs(c) <= TOL:
        # Either sign represents the same reflection with a phase change.
        sign = 1 if z_axis >= 0 else -1
        relative_phase += sign * pi / 2
        bases = (_basis(sign * x, sign * y, sign * z_axis),)
    else:
        # Choose n perpendicular to v, then m = c n + n × v.
        # (m · sigma)(n · sigma) = W. Each reflection costs one CZ.
        if abs(z_axis) <= TOL:
            bases = (_I, _basis(-y, x, c))
        else:
            r = hypot(x, y)
            nx, ny = (-y / r, x / r) if r else (1.0, 0.0)
            bases = (_basis(nx, ny, 0), _basis(c * nx + ny * z_axis, c * ny - nx * z_axis, -r))

    out = []
    pending = u0
    for basis in bases:
        out.extend(_emit(target, _mul(_adjoint(basis), pending)))
        out.append(Op("cz", min(target, control)))
        pending = basis
    out.extend(_emit(target, pending))
    # control_out may exchange |0> and |1>. It must follow the last CZ.
    relative_z = (exp(-0.5j * relative_phase), 0j)
    out.extend(_emit(control, _mul(control_out, relative_z)))
    return tuple(out)


def one_active(block, q, target):
    """Arbitrary CZ count. Only RZ is allowed on the other wire."""
    control = 2 * q + 1 - target
    u0 = u1 = _I
    relative = 1 + 0j
    count = 0
    for op in block:
        if op.kind == "cz":
            u1 = _mul(_MINUS_I_Z, u1)
            count += 1
        elif op.q == target:
            u = _unitary(op)
            u0 = _mul(u, u0)
            u1 = _mul(u, u1)
        elif op.kind == "rz":
            relative *= exp(1j * op.angle)
        else:
            raise ValueError("A passive wire cannot contain PX")
    if count == 2:
        # With two CZs, keep the compact sandwich if both CZs are
        # necessary. A generic pair of reflections could add local gates.
        z, w = map(abs, u0)
        if 2 * z * w > TOL and abs(z * z - w * w) > TOL:
            cz = Op("cz", q)
            passive = _emit(control, (exp(-0.5j * phase(relative)), 0j))
            return (cz, *_emit(target, u0), *passive, cz)
    # Reconstruct i**count exactly, without accumulating count copies of pi/2.
    return _controlled(target, control, u0, u1, phase(relative * (1j ** (count % 4))))


def two_cz(block, q):
    """Synthesize CZ (U tensor V) CZ with zero, one or two CZs."""
    middle = [_I, _I]
    for op in block[1:-1]:
        k = op.q - q
        middle[k] = _mul(_unitary(op), middle[k])
    for i, (z, w) in enumerate(middle):
        if min(abs(z), abs(w)) > TOL:
            continue
        # A diagonal or anti-diagonal operation M can be pulled through
        # the final CZ. A flip leaves an additional Z on the target.
        u = middle[1 - i]
        v = (u[0], -u[1])  # Z U Z
        if abs(z) <= TOL:
            u = _mul(_MINUS_I_Z, u)
            v = _mul(_MINUS_I_Z, v)
        return _controlled(q + 1 - i, q + i, u, v, 0.0, control_out=(z, w))

    # Both mixing angles are nontrivial. The two nonzero Weyl coordinates
    # require both CZs. Compress each intermediate local block independently.
    cz = Op("cz", q)
    return (cz, *_emit(q, middle[0]), *_emit(q + 1, middle[1]), cz)
