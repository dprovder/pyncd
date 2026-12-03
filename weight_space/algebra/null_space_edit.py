'''The closed-form null-space edit of a `Linear` weight, written as morphisms.

Written by Claude Opus 5.5, effort 10.

A `Linear` with weight `W[K, V]` maps a key `u[K]` to `u W`. The edit changes
`W` by `ΔW` so that each edited key `u_j` gains the output delta `d_j`, and every
key in the protected span `S` keeps its output. AlphaEdit (arXiv 2410.02355)
writes the change through the projection `P` onto the orthogonal complement of
`S`. With `B[s, K]` an orthonormal basis of `S`, the projected key is
`q = u - Bᵀ B u`, and the single-key edit is `ΔW = q dᵀ / (qᵀ u)`. Since
`qᵀ u = uᵀ P u`, the edited key gains `d`, and every protected key `p` gains
`pᵀ q dᵀ / (qᵀ u) = 0` because `pᵀ P = 0`.

For several keys `U[j, K]` with deltas `D[j, V]`, the projected keys are
`Q = U - U Bᵀ B` and the Gram matrix of the projection is `G = Q Uᵀ`, which is
symmetric because `P` is. The edit `ΔW = Qᵀ G⁻¹ D` gives `U ΔW = G G⁻¹ D = D`
and `S ΔW = 0`. It exists when the edited keys stay independent after the
projection, so their count and the dimension of `S` together are at most the
size of `K`.

Every step of the single-key edit is a contraction, a negation, a reciprocal or
an addition, so `rank_one_edit` is a morphism of **Br** from `(W, B, u, d)` to
the edited weight. The edit of several keys needs `G⁻¹`, and **Br** has no
operator that inverts a matrix or solves a linear system. `projected_gram`
writes `Q` and `G`, and `edit_from_inverse_gram` takes `G⁻¹` as an input. An
orthonormal basis `B` of the protected keys needs an orthogonalisation, which
**Br** also lacks, so `B` is an input of both.

The axes of the key and of the value are given as einops strings, such as
`'f'` and `'m'` for the second layer of a feed-forward network, or `'h k'` and
`'m'` for the output projection of attention.
'''
from __future__ import annotations

import construction_helpers as ch  # noqa: F401
import data_structure.Category as cat
import data_structure.Numeric as nm
import data_structure.Operators as ops


def passthrough(axes: str) -> cat.Morphism:
    return cat.ProdObject((cat.Array(
        cat.Reals(), tuple(cat.RawAxis.named(axis) for axis in axes.split())),
    )).identity()


def lifted_over(axes: str, morphism: cat.Morphism) -> cat.Morphism:
    for axis in reversed(axes.split()):
        morphism = cat.RawAxis.named(axis) >> morphism
    return morphism


def subtraction(axes: str) -> cat.Morphism:
    '''`(a, b) -> a - b`, for two arrays with the axes `axes`.'''
    return ((passthrough(axes) * lifted_over(axes, ops.Arithmetic.template(-nm.x)))
            @ ops.AdditionOp.template(f'{axes}, {axes} -> {axes}'))


def projected_keys(key_axes: str) -> cat.Morphism:
    '''`(B[s, K], U[j, K]) -> U - U Bᵀ B`, the keys with their components in the
    span of the rows of `B` removed.'''
    return ((1, 0, 0, 1)
            @ (ops.Einops.template(f'j {key_axes}, s {key_axes} -> j s')
               * passthrough(f's {key_axes}') * passthrough(f'j {key_axes}'))
            @ (ops.Einops.template(f'j s, s {key_axes} -> j {key_axes}')
               * passthrough(f'j {key_axes}'))
            @ (1, 0)
            @ subtraction(f'j {key_axes}'))


def rank_one_edit(key_axes: str, value_axes: str) -> cat.Morphism:
    '''`(W[K, V], B[s, K], u[j, K], d[j, V]) -> W + q dᵀ / (qᵀ u)` with
    `q = u - Bᵀ B u`, for an edited-key axis `j` of size one.'''
    weight = f'{key_axes} {value_axes}'
    return ((0, 1, 2, 2, 3)
            @ (passthrough(weight) * projected_keys(key_axes)
               * passthrough(f'j {key_axes}') * passthrough(f'j {value_axes}'))
            @ (0, 1, 1, 2, 3)
            @ (passthrough(weight) * passthrough(f'j {key_axes}')
               * ops.Einops.template(f'j {key_axes}, j {key_axes} -> j')
               * passthrough(f'j {value_axes}'))
            @ (passthrough(weight) * passthrough(f'j {key_axes}')
               * lifted_over('j', ops.Arithmetic.template(nm.x ** -1))
               * passthrough(f'j {value_axes}'))
            @ (passthrough(weight)
               * ops.Einops.template(
                   f'j {key_axes}, j, j {value_axes} -> {key_axes} {value_axes}'))
            @ ops.AdditionOp.template(f'{weight}, {weight} -> {weight}'))


def projected_gram(key_axes: str) -> cat.Morphism:
    '''`(B[s, K], U[j, K]) -> (Q[j, K], G[j, i])`, the projected keys and their
    Gram matrix `G = Q Uᵀ` against the unprojected keys, with `i` indexing the
    same keys as `j`.'''
    return ((0, 1, 1)
            @ (projected_keys(key_axes) * passthrough(f'i {key_axes}'))
            @ (0, 0, 1)
            @ (passthrough(f'j {key_axes}')
               * ops.Einops.template(f'j {key_axes}, i {key_axes} -> j i')))


def edit_from_inverse_gram(key_axes: str, value_axes: str) -> cat.Morphism:
    '''`(W[K, V], Q[j, K], G⁻¹[j, i], D[i, V]) -> W + Qᵀ G⁻¹ D`.'''
    weight = f'{key_axes} {value_axes}'
    return ((passthrough(weight)
             * ops.Einops.template(
                 f'j {key_axes}, j i, i {value_axes} -> {key_axes} {value_axes}'))
            @ ops.AdditionOp.template(f'{weight}, {weight} -> {weight}'))
