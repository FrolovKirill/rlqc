"""Undirected equalities in circuit order. Qubit labels are roles, not indices.

0 is the main wire, 1 its neighbor, 2 the neighbor on the opposite side.
An angle is a number or a symbol with an optional +/- offset. Symbols bind
modulo 2*pi. A repeated PX axis also permits the opposite axis and negated turn.
"""

from dataclasses import dataclass
from math import pi


@dataclass(frozen=True, slots=True)
class Gate:
    kind: str
    roles: tuple[int, ...]
    angle: float | str = 0.0
    phase: float | str = 0.0


def Z(q, angle):
    return Gate("rz", (q,), angle)


def P(q, phase, angle):
    return Gate("px", (q,), angle, phase)


def C(q, other):
    return Gate("cz", tuple(sorted((q, other))))


@dataclass(frozen=True)
class Identity:
    """One declaration yields both matches. Aliases label the two directions."""

    name: str
    left: tuple[Gate, ...]
    right: tuple[Gate, ...]
    aliases: tuple[str, str] | None = None
    signed: bool = False  # s = +/- pi/2
    reflect_time: bool = False  # for involutions, up to global phase

    @property
    def key(self):
        return frozenset((self.left, self.right)), self.signed, self.reflect_time

    def orientations(self):
        names = self.aliases or (self.name, self.name)
        for src, dst, name in (
            (self.left, self.right, names[0]),
            (self.right, self.left, names[1]),
        ):
            yield src, dst, name
            if self.reflect_time:
                yield src[::-1], dst[::-1], name


def unique_identities(definitions):
    """Keep the first name for each literal pair, independent of side order."""
    pairs = {}
    for identity in definitions:
        if identity.left == identity.right:
            raise ValueError(f"Trivial identity: {identity.name}")
        pairs.setdefault(identity.key, identity)
    return tuple(pairs.values())


H = pi / 2
A, B = C(0, 1), C(0, 2)
X, Y, T = P(0, "f", "x"), P(0, "f", "y"), P(0, "f", "t")
S = P(0, "f", H)
V = P(0, "f+h", H)
W = P(1, "p+h", H)

# The default random walk uses these six families without CZ pair insertion.
BASIC = (
    Identity("cz_pair", (A, A), (), ("double_c", "insert_cz_pair")),
    Identity("rz_sum", (Z(0, "x"), Z(0, "t-x")), (Z(0, "t"),), ("double_rz", "single_rz")),
    Identity("px_sum", (X, P(0, "f", "t-x")), (T,), ("double_px", "single_px")),
    Identity("px_rz", (T, Z(0, "g")), (Z(0, "g"), P(0, "f-g", "t"))),
    Identity("rz_cz", (Z(0, "g"), A), (A, Z(0, "g"))),
    Identity("px_pi_cz", (P(0, "f", pi), A), (A, P(0, "f", pi), Z(1, pi)), reflect_time=True),
)

IDENTITIES = unique_identities(
    (
        *BASIC,
        Identity("swap_cz", (A, B), (B, A)),
        Identity(
            "spread_cz",
            (A,),
            (P(0, 0, -H), A, P(0, 0, H), A, P(0, 0, H), A, P(0, 0, -H)),
            ("spread_cz", "collapse_cz"),
        ),
        Identity("fold_cz", (A, X, A, Y, A), (Y, A, X), ("fold_cz", "unfold_cz")),
        Identity(
            "quarter_cz", (A, S, A), (Z(0, "-s"), Z(1, "-s"), S, A, P(0, "f+s", H)), signed=True
        ),
        Identity(
            "triple_cz", (A, S, A, P(0, "f+s", H), A), (Z(0, "s"), Z(1, "s"), S), signed=True
        ),
        Identity("shift_px", (X, A, T, A, Y), (P(0, "f", "x-d"), A, T, A, P(0, "f", "y+d"))),
        Identity(
            "transfer_px",
            (A, T, A),
            (P(0, "f+h", -H), W, A, P(1, "p", "t"), A, V, P(1, "p+h", -H)),
        ),
        Identity("mirror_cz", (A, X, B, T, A, Y, B), (B, Y, A, T, B, X, A)),
    )
)
FAMILY = {name: eq.name for eq in IDENTITIES for _, _, name in eq.orientations()}

# For these identities, gate indices alone identify the site.
UNORIENTED_SITES = frozenset(eq.name for eq in BASIC) | {"swap_cz"}
