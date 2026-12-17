"""Fourth-order response in the symmetric mode-pair space at fixed momentum."""

import numpy as np
from SCHAModules import add_quartic_cross_moment
from scipy.sparse import csr_matrix

from sscha.QSpace import _sector_pairs


def _accumulate(matrix, pairs, z, f, sqrt_weight):
    """Update the lower triangle by the Hermitian cross moment of uu and uf."""
    _, i, j, scale = pairs
    if not len(i):
        return
    zi, zj = z[i], z[j]
    weight = scale[:, None] * sqrt_weight
    uu = np.asfortranarray(zi * zj * weight)
    zi *= f[j]
    zj *= f[i]
    uf = np.asfortranarray((zi + zj) * weight)
    add_quartic_cross_moment(uu, uf, matrix)


def _pair_action(target, source, query, rotation, nmode):
    """Lift a one-mode rotation to a covariance-scaled unordered pair basis."""
    _, i, j, scale = target
    _, a, b, source_scale = source
    lookup = np.full((nmode, nmode), -1, dtype=np.intp)
    lookup[a, b] = lookup[b, a] = np.arange(len(a))
    columns = lookup[query[i, :, None], query[j, None, :]]
    factors = rotation[i, :, None] * rotation[j, None, :]
    keep = (columns >= 0) & (np.abs(factors) > 32 * np.finfo(float).eps)
    rows, _, _ = np.nonzero(keep)
    columns = columns[keep]
    values = factors[keep] * scale[rows] / source_scale[columns]
    return csr_matrix((values, (rows, columns)), shape=(len(i), len(a)))


class QuarticResponse:
    """Accumulate raw moments once per time-reversal pair, then average point operations."""

    def __init__(self, transform, sectors, operations, w, widths, temperature):
        self.minus = transform.minus_q
        self.ndof = transform.ndof
        self.nmode = transform.nq * transform.ndof
        self.operations = operations
        self.plan = {}
        sources_needed = set()
        for iq in sectors:
            routes = []
            for sources, rotation in operations:
                actual = iq if sources is None else sources[iq]
                source = min(actual, self.minus[actual])
                routes.append((source, actual != source, sources, rotation))
                sources_needed.add(source)
            self.plan[iq] = routes
        self.pairs = {
            q: _sector_pairs(q, transform, w, widths, temperature)
            for q in sources_needed | sectors.keys()
        }
        self.matrices = {
            q: np.zeros((len(self.pairs[q][1]),) * 2, dtype=complex, order="F")
            for q in sorted(sources_needed)
        }

    def accumulate(self, z, f, weights, pool):
        """Share one projected batch among the requested response blocks."""
        z = np.ascontiguousarray(z.reshape(len(z), -1).T)
        f = np.ascontiguousarray(f.reshape(len(f), -1).T)
        sqrt_weight = np.sqrt(weights)
        tasks = []
        for q, matrix in self.matrices.items():
            args = matrix, self.pairs[q], z, f, sqrt_weight
            if pool is None:
                _accumulate(*args)
            else:
                tasks.append(pool.submit(_accumulate, *args))
        for task in tasks:
            task.result()

    def system(self, iq):
        """Average the symmetry-related responses and add the Dyson identity."""
        pair = self.pairs[iq]
        routes = self.plan[iq]
        if len(routes) == 1 and routes[0][2] is None:
            system = self.matrices.pop(iq)
        else:
            n = len(pair[1])
            system = np.zeros((n, n), dtype=complex, order="F")
            # A source belongs to this q star only. Complete its upper triangle
            # after streaming, and release it as soon as this star is assembled.
            raw = {q: self.matrices.pop(q) for q, *_ in routes if q in self.matrices}
            for matrix in raw.values():
                for k in range(len(matrix)):
                    matrix[k, k + 1:] = matrix[k + 1:, k].conj()
            for q, reverse, sources, rotation in routes:
                matrix = raw[q].T if reverse else raw[q]
                if rotation is None:
                    system += matrix
                    continue
                source_q = self.minus[sources] if reverse else sources
                ndof = self.ndof
                query = (source_q[:, None, None] * ndof + np.arange(ndof)).reshape(-1, ndof)
                query = np.repeat(query, ndof, axis=0)
                action = _pair_action(
                    pair, self.pairs[q], query, rotation.reshape(-1, ndof), self.nmode,
                )
                system += (action.conj() @ (action @ matrix).T).T
            system /= len(routes)
        system.flat[:: len(system) + 1] += 1
        return system
