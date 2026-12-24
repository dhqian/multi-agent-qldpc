"""The five public literature seeds of the controlled comparison.

One code per overall-weight class w = 6..10 (Supplementary Information, Section S2):
[[340,16,18]] generalized toric (w6), [[248,10,<=21]] and [[306,22,<=24]] coset/cover
codes (w7, w8), [[180,12,<=8]] trivariate tricycle (w9) and [[254,28,14-20]]
generalized bicycle A1 (w10).  FAMILIES is the host-group library registered at
start-up.  Both systems start from exactly this catalog and evaluate every seed afresh
under the common scoring protocol.
"""
from __future__ import annotations

SEEDS = [
    {
        'id': 'seed-w6-gtc-340-16',
        'origin': 'arXiv:2503.03827v3, Table III; benchmark CSSLDPC-000490',
        'family_name': 'abelian_zt',
        'selection': {
            'target_weight': 6,
            'stabilizer_class': 'trivial',
        },
        'selection_evidence': {
            't': 170,
            'n': 340,
            'k': 16,
            'd_upper': 18,
            'rate': 0.047059,
            'weight': 6,
            'row_weight': 6,
            'total_column_weight': 6,
            'overall_weight': 6,
            'girth_hx': 6,
            'girth_hz': 6,
            'components': 1,
            'decomposable': False,
            'merit_kd2_over_n': 15.247059,
            'd_source': 'paper_exact',
        },
        'build_components_src': '''\
from families.toolkit import subgroup


def build_components(t, G):
    def z(a):
        return G.index[(a % t,)]
    K = subgroup(G, [])
    # Twisted-torus basis (0,34),(5,-7): x -> z^7, y -> z^5.
    # f=1+x+y^-4; g=1+y+x^4.
    A = [[[z(0), z(7), z(-20)]]]
    B = [[[z(0), z(5), z(28)]]]
    return {"stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return [170]
''',
        'spec': {
            'construction': 'coset_orbit_balanced_product',
            'valid_t': 't=170',
            'stabilizers': {
                'mode': 'single_K',
                'K': 'K={e}, trivial',
                'normal_flags': {
                    'K': True,
                },
            },
            'shape': {
                'A': [1, 1],
                'B': [1, 1],
            },
            'local_terms': {
                'A': [
                    [
                        ['1', 'z^7', 'z^150'],
                    ],
                ],
                'B': [
                    [
                        ['1', 'z^5', 'z^28'],
                    ],
                ],
            },
            'scaling_rule': {
                'group_order': '|H(t)|=t',
                'coset_count_D': 'D=t',
                'block_length': 'n=2t',
                'n_window': [40, 400],
            },
        },
        'note': 'Neutral public-literature anchor; no prior search experience attached.',
        'proven_distances': {
            170: 18,
        },
        'exact_proofs': {
            170: {
                'proof_level': 'paper_integer_programming_exact',
                'independently_certified': False,
                'source': 'arXiv:2503.03827v3 Table III',
                'matrix_hash': 'bede628b60e76916f8fb26a1d6c206acf95d2483e304cc957d4edd4cdb49bdcc',
            },
        },
        'verified_upper_bounds': {},
        'must_score_ts': [170],
    },
    {
        'id': 'seed-w7-cover-248-10',
        'origin': 'arXiv:2606.17268, Table IV and author repository code_n248_k10_d21_l124_m4_s5_a1_6_51_b1_9_10_113.json; benchmark CSSLDPC-000370',
        'selection': {
            'target_weight': 7,
            'stabilizer_class': 'public_fixed',
            'operational_family': 'public_cover_code',
        },
        'selection_evidence': {
            't': 1,
            'n': 248,
            'k': 10,
            'd_upper': 21,
            'overall_weight': 7,
            'd_source': 'paper_upper',
        },
        'spec': {
            'construction': 'coset_orbit_balanced_product',
            'construction_adapter': 'fixed_public_matrix',
            'public_seed_matrix': 'w7_cover_248_10',
            'group_family': 'public_cover_code',
            'valid_t': 't = 1 only (frozen public matrix)',
            'stabilizers': {
                'mode': 'single_K',
                'K': 'fixed public matrix adapter',
                'normal_flags': {},
            },
            'shape': {
                'A': [1, 1],
                'B': [1, 1],
            },
            'local_terms': {
                'A': [
                    [
                        [],
                    ],
                ],
                'B': [
                    [
                        [],
                    ],
                ],
            },
            'scaling_rule': {
                'group_order': 'not applicable: frozen public matrix',
                'coset_count_D': 'not applicable: frozen public matrix',
                'block_length': 'n = 248',
                'n_window': [40, 400],
            },
            'constraints': {},
        },
        'src': '''\
from bp_search.public_seed_matrices import build_public_seed_matrix

VALID_T = [1]

def build_matrices(t):
    return build_public_seed_matrix('w7_cover_248_10', t)
''',
        'must_score_ts': [1],
        'matrix_hashes': {
            1: '3528d2da0b8a49688a3a1c5159e81a4f07370467f6272392c785439c81bb4d9c',
        },
        'proven_distances': {},
        'verified_upper_bounds': {},
        'note': 'Frozen public matrix; freshly evaluated in both groups.',
    },
    {
        'id': 'seed-w8-cover-306-22',
        'origin': 'arXiv:2606.17268, Table IV and author repository cover_n306_k22_d24_l153_m1_s2_a1_31_134_104_b1_80_105_139.json; benchmark CSSLDPC-000466',
        'selection': {
            'target_weight': 8,
            'stabilizer_class': 'public_fixed',
            'operational_family': 'public_cover_code',
        },
        'selection_evidence': {
            't': 1,
            'n': 306,
            'k': 22,
            'd_upper': 24,
            'overall_weight': 8,
            'd_source': 'paper_upper',
        },
        'spec': {
            'construction': 'coset_orbit_balanced_product',
            'construction_adapter': 'fixed_public_matrix',
            'public_seed_matrix': 'w8_cover_306_22',
            'group_family': 'public_cover_code',
            'valid_t': 't = 1 only (frozen public matrix)',
            'stabilizers': {
                'mode': 'single_K',
                'K': 'fixed public matrix adapter',
                'normal_flags': {},
            },
            'shape': {
                'A': [1, 1],
                'B': [1, 1],
            },
            'local_terms': {
                'A': [
                    [
                        [],
                    ],
                ],
                'B': [
                    [
                        [],
                    ],
                ],
            },
            'scaling_rule': {
                'group_order': 'not applicable: frozen public matrix',
                'coset_count_D': 'not applicable: frozen public matrix',
                'block_length': 'n = 306',
                'n_window': [40, 400],
            },
            'constraints': {},
        },
        'src': '''\
from bp_search.public_seed_matrices import build_public_seed_matrix

VALID_T = [1]

def build_matrices(t):
    return build_public_seed_matrix('w8_cover_306_22', t)
''',
        'must_score_ts': [1],
        'matrix_hashes': {
            1: '58bb3d9720a04b56e664718fe95426712d35e2672f45c5d9b07ec8a086ed6400',
        },
        'proven_distances': {},
        'verified_upper_bounds': {},
        'note': 'Frozen public matrix; freshly evaluated in both groups.',
    },
    {
        'id': 'seed-w9-tricycle-180-12',
        'origin': 'arXiv:2508.08191, Table I; benchmark CSSLDPC-000283',
        'selection': {
            'target_weight': 9,
            'stabilizer_class': 'public_fixed',
            'operational_family': 'trivariate_tricycle',
        },
        'selection_evidence': {
            't': 1,
            'n': 180,
            'k': 12,
            'd_upper': 8,
            'overall_weight': 9,
            'd_source': 'paper_upper',
        },
        'spec': {
            'construction': 'coset_orbit_balanced_product',
            'construction_adapter': 'fixed_public_matrix',
            'public_seed_matrix': 'w9_tricycle_180_12',
            'group_family': 'trivariate_tricycle',
            'valid_t': 't = 1 only (frozen public matrix)',
            'stabilizers': {
                'mode': 'single_K',
                'K': 'fixed public matrix adapter',
                'normal_flags': {},
            },
            'shape': {
                'A': [1, 1],
                'B': [1, 1],
            },
            'local_terms': {
                'A': [
                    [
                        [],
                    ],
                ],
                'B': [
                    [
                        [],
                    ],
                ],
            },
            'scaling_rule': {
                'group_order': 'not applicable: frozen public matrix',
                'coset_count_D': 'not applicable: frozen public matrix',
                'block_length': 'n = 180',
                'n_window': [40, 400],
            },
            'constraints': {},
        },
        'src': '''\
from bp_search.public_seed_matrices import build_public_seed_matrix

VALID_T = [1]

def build_matrices(t):
    return build_public_seed_matrix('w9_tricycle_180_12', t)
''',
        'must_score_ts': [1],
        'matrix_hashes': {
            1: '4808498a25b6fcfb4233d45fda0606bf92a06fe467855ab8bb0b3a029bdbbe8b',
        },
        'proven_distances': {},
        'verified_upper_bounds': {},
        'note': 'Matrix regenerated deterministically from the three Table-I polynomials; freshly evaluated in both groups.',
    },
    {
        'id': 'seed-w10-gb-254-28-a1',
        'origin': 'arXiv:1904.02703v3, Appendix B A1; benchmark CSSLDPC-000379',
        'note': 'Neutral public-literature anchor; the published 14<=d<=20 interval is provenance, not an exact-distance claim.',
        'selection': {
            'group_class': 'abelian',
            'stabilizer_class': 'trivial',
            'target_weight': 10,
        },
        'selection_evidence': {
            't': 127,
            'n': 254,
            'k': 28,
            'd_min': 14,
            'd_max': 20,
            'rate': 0.110236,
            'weight': 10,
            'merit_kd2_over_n_min': 21.606299,
            'merit_kd2_over_n_max': 44.094488,
            'd_source': 'literature_interval',
            'row_weight': 10,
            'column_weight': 5,
            'components': 1,
            'decomposable': False,
        },
        'family_audit': {
            'K_rate': 3,
            'source_top_k': [
                {
                    't': 127,
                    'n': 254,
                    'k': 28,
                    'd': None,
                    'weight': 10,
                    'components': 1,
                    'decomposable': False,
                },
            ],
            'source_champion': {
                't': 127,
                'n': 254,
                'k': 28,
                'd': None,
                'weight': 10,
                'components': 1,
                'decomposable': False,
            },
            'selection_evidence_t': 127,
            'selection_evidence_in_top_k': True,
        },
        'proven_distances': {},
        'audit_corrections': [],
        'spec': {
            'construction': 'coset_orbit_balanced_product',
            'group_family': 'abelian: Z_127 (abelian cyclic), generalized bicycle A1 from arXiv:1904.02703v3; trivial-K LP realization in the coset-orbit balanced-product framework',
            'valid_t': 't = 127 only; gives the published [[254,28,14<=d<=20]] code',
            'stabilizers': {
                'mode': 'single_K',
                'K': 'K = {e}',
                'normal_flags': {
                    'K': True,
                },
            },
            'shape': {
                'A': [1, 1],
                'B': [1, 1],
            },
            'local_terms': {
                'A': [
                    [
                        ['1', 'x^15', 'x^20', 'x^28', 'x^66'],
                    ],
                ],
                'B': [
                    [
                        ['1', 'x^58', 'x^59', 'x^100', 'x^121'],
                    ],
                ],
            },
            'scaling_rule': {
                'group_order': '|H| = t = 127',
                'coset_count_D': 'K trivial => D = |H| = 127',
                'block_length': 'n = 2D = 254',
                'n_window': [40, 400],
            },
            'constraints': {
                'max_local_terms_per_block': 5,
                'max_stabilizer_size': 16,
                'require_beyond_LP': False,
            },
        },
        'src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group, subgroup


def build(t):
    G = abelian_group([t], cls=LazyGroup)
    def x(a): return G.index[(a % t,)]
    K = subgroup(G, [])
    A = [[[x(0), x(15), x(20), x(28), x(66)]]]
    B = [[[x(0), x(58), x(59), x(100), x(121)]]]
    return {"G": G, "stabilizers": {"mode": "single_K", "K": K}, "A": A, "B": B}


def valid_ts():
    return [127]
''',
        'must_score_ts': [127],
        'matrix_hashes': {
            127: '6c78f3b3f797e6b6352351c48a428aa2ab103d12d4c05eae00857699cd91e92c',
        },
    },
]


FAMILIES = [
    {
        'canonical_name': 'abelian_zt',
        'host_definition': 'H(t) = Z_t (cyclic quotient of a twisted-torus translation lattice)',
        'parameter_domain': 'integer t >= 2',
        'probe_ts': [127, 170],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group


def build_group(t):
    if t < 2:
        raise ValueError("t must be at least 2")
    return abelian_group([t], cls=LazyGroup)
''',
    },
    {
        'canonical_name': 'abelian_z30_x_zt',
        'host_definition': 'H(t) = Z_30 x Z_t (abelian direct product)',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [2, 3, 6],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group


def build_group(t):
    return abelian_group([30, t], cls=LazyGroup)
''',
    },
    {
        'canonical_name': 'abelian_z12_x_zt',
        'host_definition': 'H(t) = Z_12 x Z_t (abelian direct product)',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [3, 8, 12],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group


def build_group(t):
    return abelian_group([12, t], cls=LazyGroup)
''',
    },
    {
        'canonical_name': 'metacyclic_z84_sd29_zt',
        'host_definition': 'H(t) = Z_84 semidirect_29 Z_t; t even; the action fixes Z_28 and inverts Z_3',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [2, 4, 6],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    m = 84
    action = 29
    elements = [(a, b) for a in range(m) for b in range(t)]

    def mult(p, q):
        a1, b1 = p
        a2, b2 = q
        return ((a1 + pow(action, b1, m) * a2) % m,
                (b1 + b2) % t)

    def inv_fn(p):
        a, b = p
        factor = pow(pow(action, -1, m), b, m)
        return ((-a * factor) % m, (-b) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'dic3_x_zt',
        'host_definition': 'H(t) = Dic_3 x Z_t, with |Dic_3| = 12',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [6, 9, 15],
        'build_group_src': '''\
from bp_search.group import LazyGroup


M = 3
ORDER_X = 2 * M


def _dic_mult(e1, e2):
    a1, b1 = e1
    a2, b2 = e2
    if b1 == 0:
        return ((a1 + a2) % ORDER_X, b2)
    if b2 == 0:
        return ((a1 - a2) % ORDER_X, 1)
    return ((a1 - a2 + M) % ORDER_X, 0)


def _dic_inv(e):
    a, b = e
    if b == 0:
        return ((-a) % ORDER_X, 0)
    return ((a + M) % ORDER_X, 1)


def build_group(t):
    elements = [
        ((a, b), z)
        for a in range(ORDER_X) for b in (0, 1) for z in range(t)
    ]

    def mult(x, y):
        return (_dic_mult(x[0], y[0]), (x[1] + y[1]) % t)

    def inv_fn(x):
        return (_dic_inv(x[0]), (-x[1]) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'sl23_outer_sd_zt',
        'host_definition': 'H(t) = SL(2,3) semidirect Z_t via the order-2 outer automorphism',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [4, 8, 12],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def _sl2q_elements(q):
    return [
        (a, b, c, d)
        for a in range(q) for b in range(q)
        for c in range(q) for d in range(q)
        if (a * d - b * c) % q == 1
    ]


def _mat_mult(q):
    def mult(x, y):
        a, b, c, d = x
        e, f, g, h = y
        return ((a * e + b * g) % q, (a * f + b * h) % q,
                (c * e + d * g) % q, (c * f + d * h) % q)
    return mult


def _sl2q_inv(q):
    def inv(x):
        a, b, c, d = x
        return (d % q, (-b) % q, (-c) % q, a % q)
    return inv


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    q = 3
    sl_elements = _sl2q_elements(q)
    mat_mult = _mat_mult(q)
    sl_inv = _sl2q_inv(q)
    outer = (1, 0, 0, 2)

    def theta(s):
        return mat_mult(mat_mult(outer, s), outer)

    elements = [(s, z) for s in sl_elements for z in range(t)]

    def mult(x, y):
        s1, z1 = x
        s2, z2 = y
        if z1 % 2:
            s2 = theta(s2)
        return (mat_mult(s1, s2), (z1 + z2) % t)

    def inv_fn(x):
        s, z = x
        sinv = sl_inv(s)
        if z % 2:
            sinv = theta(sinv)
        return (sinv, (-z) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'klein_swap_sd_zt',
        'host_definition': 'H(t) = (Z_2 x Z_2) semidirect Z_t with the toolkit swap action',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [4, 8],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import semidirect_product_v4


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    return semidirect_product_v4(t, cls=LazyGroup)
''',
    },
    {
        'canonical_name': 'd6_x_zt',
        'host_definition': 'H(t) = D_6 x Z_t, where |D_6| = 12',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [6, 9, 15],
        'build_group_src': '''\
from bp_search.group import LazyGroup


ORDER_X = 6


def _dih_mult(e1, e2):
    a1, b1 = e1
    a2, b2 = e2
    sign = -1 if b1 else 1
    return ((a1 + sign * a2) % ORDER_X, (b1 + b2) % 2)


def _dih_inv(e):
    a, b = e
    return ((-a) % ORDER_X, 0) if b == 0 else (a % ORDER_X, 1)


def build_group(t):
    elements = [
        ((a, b), z)
        for a in range(ORDER_X) for b in (0, 1) for z in range(t)
    ]

    def mult(x, y):
        return (_dih_mult(x[0], y[0]), (x[1] + y[1]) % t)

    def inv_fn(x):
        return (_dih_inv(x[0]), (-x[1]) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'a4_outer_sd_zt',
        'host_definition': 'H(t) = A_4 semidirect Z_t via conjugation by a transposition',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [4, 8, 12],
        'build_group_src': '''\
import itertools
from bp_search.group import LazyGroup


def _perm_mult(p, q):
    return tuple(p[q[i]] for i in range(4))


def _perm_inv(p):
    inv = [0, 0, 0, 0]
    for i, value in enumerate(p):
        inv[value] = i
    return tuple(inv)


def _parity(p):
    return sum(
        p[i] > p[j]
        for i in range(4) for j in range(i + 1, 4)
    ) % 2


_OUTER = (1, 0, 2, 3)


def _conj(p):
    return _perm_mult(_perm_mult(_OUTER, p), _OUTER)


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    a4 = [
        p for p in itertools.permutations(range(4))
        if _parity(p) == 0
    ]
    elements = [(p, z) for p in a4 for z in range(t)]

    def mult(x, y):
        p1, z1 = x
        p2, z2 = y
        if z1 % 2:
            p2 = _conj(p2)
        return (_perm_mult(p1, p2), (z1 + z2) % t)

    def inv_fn(x):
        p, z = x
        pinv = _perm_inv(p)
        if z % 2:
            pinv = _conj(pinv)
        return (pinv, (-z) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'gl23_x_zt',
        'host_definition': 'H(t) = GL(2,3) x Z_t',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [1, 2, 4],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def _mat_mult(m1, m2):
    a1, b1, c1, d1 = m1
    a2, b2, c2, d2 = m2
    return ((a1 * a2 + b1 * c2) % 3, (a1 * b2 + b1 * d2) % 3,
            (c1 * a2 + d1 * c2) % 3, (c1 * b2 + d1 * d2) % 3)


def build_group(t):
    matrices = [
        (a, b, c, d)
        for a in range(3) for b in range(3)
        for c in range(3) for d in range(3)
        if (a * d - b * c) % 3 != 0
    ]
    elements = [(matrix, z) for matrix in matrices for z in range(t)]

    def mult(x, y):
        m1, z1 = x
        m2, z2 = y
        return (_mat_mult(m1, m2), (z1 + z2) % t)

    return LazyGroup(elements, mult, abelian=False)
''',
    },
    {
        'canonical_name': 'abelian_z24_x_zt',
        'host_definition': 'H(t) = Z_24 x Z_t (abelian direct product)',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [2, 5, 8],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group


def build_group(t):
    return abelian_group([24, t], cls=LazyGroup)
''',
    },
    {
        'canonical_name': 'q8_x_z7_x_z3_sd_zt',
        'host_definition': 'H(t) = Q_8 x Z_7 x (Z_3 semidirect_-1 Z_t)',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [2, 4],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    two_m = 4
    elements = [
        (i, j, z7, x3, yt)
        for i in range(two_m) for j in range(2)
        for z7 in range(7) for x3 in range(3) for yt in range(t)
    ]

    def dic_mult(i1, j1, i2, j2):
        if j1 == 0:
            return (i1 + i2) % two_m, j2
        if j2 == 0:
            return (i1 - i2) % two_m, 1
        return (i1 - i2 + 2) % two_m, 0

    def mult(u, v):
        i1, j1, z1, x1, y1 = u
        i2, j2, z2, x2, y2 = v
        i3, j3 = dic_mult(i1, j1, i2, j2)
        sign = 1 if y1 % 2 == 0 else -1
        return (i3, j3, (z1 + z2) % 7,
                (x1 + sign * x2) % 3, (y1 + y2) % t)

    def inv_fn(u):
        i, j, z, x, y = u
        if j == 0:
            ii, jj = (-i) % two_m, 0
        else:
            ii, jj = (i + 2) % two_m, 1
        sign = 1 if y % 2 == 0 else -1
        return (ii, jj, (-z) % 7, (-sign * x) % 3, (-y) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'heisenberg3_x_zt',
        'host_definition': 'H(t) = UT(3,Z_3) x Z_t (discrete Heisenberg direct product)',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [4, 6, 7],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def build_group(t):
    elements = [
        (a, b, c, z)
        for a in range(3) for b in range(3)
        for c in range(3) for z in range(t)
    ]

    def mult(x, y):
        a, b, c, z = x
        a2, b2, c2, z2 = y
        return ((a + a2) % 3, (b + b2) % 3,
                (c + c2 + a * b2) % 3, (z + z2) % t)

    def inv_fn(x):
        a, b, c, z = x
        return ((-a) % 3, (-b) % 3,
                (a * b - c) % 3, (-z) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'a4_x_zt',
        'host_definition': 'H(t) = A_4 x Z_t',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [9, 15, 21],
        'build_group_src': '''\
import itertools
from bp_search.group import LazyGroup


def _parity(p):
    return sum(
        p[i] > p[j]
        for i in range(4) for j in range(i + 1, 4)
    ) % 2


def _compose(p, q):
    return tuple(p[q[i]] for i in range(4))


def _inverse(p):
    out = [0] * 4
    for i, value in enumerate(p):
        out[value] = i
    return tuple(out)


def build_group(t):
    a4 = [
        p for p in itertools.permutations(range(4))
        if _parity(p) == 0
    ]
    elements = [(p, z) for p in a4 for z in range(t)]

    def mult(x, y):
        p, z1 = x
        q, z2 = y
        return (_compose(p, q), (z1 + z2) % t)

    def inv_fn(x):
        p, z = x
        return (_inverse(p), (-z) % t)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'sd16_x_z3_sd_zt',
        'host_definition': 'H(t) = SD_16 x (Z_3 semidirect_-1 Z_t), with |SD_16| = 16',
        'parameter_domain': 'positive even integer t',
        'probe_ts': [2, 6, 12],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def _sigma(c):
    return (3 * c) % 8


def _mult_sd16(x, y):
    a, b = x
    c, d = y
    if b == 0:
        return ((a + c) % 8, d % 2)
    return ((a + _sigma(c)) % 8, (b + d) % 2)


def _inv_sd16(x):
    a, b = x
    if b == 0:
        return ((-a) % 8, 0)
    return (_sigma((-a) % 8), 1)


def build_group(t):
    if t <= 0 or t % 2:
        raise ValueError("t must be a positive even integer")
    elements = [
        ((a, b), (c, z))
        for a in range(8) for b in range(2)
        for c in range(3) for z in range(t)
    ]

    def mult_fold(x, y):
        c1, z1 = x
        c2, z2 = y
        sign = -1 if z1 % 2 else 1
        return ((c1 + sign * c2) % 3, (z1 + z2) % t)

    def inv_fn(x):
        core, fold = x
        c, z = fold
        if z % 2:
            fold_inv = (c, (-z) % t)
        else:
            fold_inv = ((-c) % 3, (-z) % t)
        return (_inv_sd16(core), fold_inv)

    def mult(x, y):
        core1, fold1 = x
        core2, fold2 = y
        return (_mult_sd16(core1, core2), mult_fold(fold1, fold2))

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'wreath_zt_wr_z2',
        'host_definition': 'H(t) = (Z_t x Z_t) semidirect_swap Z_2 = Z_t wr Z_2',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [4, 8, 10],
        'build_group_src': '''\
from bp_search.group import LazyGroup


def build_group(t):
    elements = [
        (a, b, s)
        for a in range(t) for b in range(t) for s in range(2)
    ]

    def mult(x, y):
        a1, b1, s1 = x
        a2, b2, s2 = y
        if s1 == 0:
            return ((a1 + a2) % t, (b1 + b2) % t, s2)
        return ((a1 + b2) % t, (b1 + a2) % t, (s1 + s2) % 2)

    def inv_fn(x):
        a, b, s = x
        if s == 0:
            return ((-a) % t, (-b) % t, 0)
        return ((-b) % t, (-a) % t, 1)

    return LazyGroup(elements, mult, abelian=False, inv_fn=inv_fn)
''',
    },
    {
        'canonical_name': 'abelian_z2_x_z2_x_zt',
        'host_definition': 'H(t) = Z_2 x Z_2 x Z_t (rank-3 abelian direct product)',
        'parameter_domain': 'integer t >= 1',
        'probe_ts': [6, 14, 30],
        'build_group_src': '''\
from bp_search.group import LazyGroup
from families.toolkit import abelian_group


def build_group(t):
    return abelian_group([2, 2, t], cls=LazyGroup)
''',
    },
]
