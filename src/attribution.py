"""Owen values over a binary hierarchy (and unconstrained Shapley) by
Monte Carlo sampling of hierarchy-consistent orderings, with antithetic pairs.

Game: v(S) = mean_b f(x_S, b_{-S}) over background windows b, where masking
replaces a sensor's whole time series in the window.  For a binary hierarchy
the Owen value equals the mean marginal contribution over orderings in which
every subtree is contiguous; these are sampled uniformly by flipping the child
order independently at every internal node.  A reversed ordering is also
consistent, so antithetic pairs (order, reverse) are used.
"""
import numpy as np, jax, jax.numpy as jnp
import detector

class Tree:
    def __init__(self, Z, leaves):
        """Z: scipy linkage over len(leaves) items; leaves: feature indices."""
        n = len(leaves); self.leaves = np.asarray(leaves)
        self.children = {}
        for r, row in enumerate(Z):
            self.children[n + r] = (int(row[0]), int(row[1]))
        self.root = n + len(Z) - 1 if len(Z) else 0; self.n = n
    def sample(self, rng):
        out = []; stack = [self.root]
        while stack:
            v = stack.pop()
            if v < self.n: out.append(self.leaves[v]); continue
            a, b = self.children[v]
            if rng.rand() < 0.5: a, b = b, a
            stack.append(b); stack.append(a)
        return np.array(out)

class FlatTree:  # unconstrained Shapley: uniform random permutations
    def __init__(self, leaves): self.leaves = np.asarray(leaves)
    def sample(self, rng): return rng.permutation(self.leaves)

def _eval(params, x, bgs, orders, D):
    """Mean marginal contributions along each ordering. x:(T,D), bgs:(nb,T,D)."""
    P, L = orders.shape
    masks = np.zeros((P, L + 1, D), bool)
    # features outside the ordering (removed sensors) stay at background
    for p in range(P):
        for j in range(L): masks[p, j + 1:, orders[p, j]] = True
    m = jnp.asarray(masks.reshape(-1, D))[None, :, None, :]           # (1,M,1,D)
    X = jnp.where(m, x[None, None], bgs[:, None])                        # (nb,M,T,D)
    nb, M = X.shape[:2]
    f = detector.predict(params, X.reshape(nb * M, *x.shape)).reshape(nb, P, L + 1).mean(0)
    f = np.asarray(f)
    phi = np.zeros(D)
    for p in range(P): phi[orders[p]] += np.diff(f[p])
    return phi / P

def owen(params, x, bgs, tree, n_pairs, rng, D=52):
    orders = []
    for _ in range(n_pairs):
        o = tree.sample(rng); orders += [o, o[::-1]]
    return _eval(params, jnp.asarray(x), jnp.asarray(bgs), np.stack(orders), D)

def value(params, X, bgs):
    """v(all) for rows of X (n,T,D) averaged over background not needed: plain f."""
    return np.asarray(detector.predict(params, jnp.asarray(X)))
