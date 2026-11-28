"""Helpers shared by the extended analyses: pruned hierarchy sampler, batched deletion
AOPC and ensemble weights.
"""
import numpy as np, jax.numpy as jnp
import attribution as A

class Pruned:
    """Original tree with sensor U pruned: sample an ordering of the original
    hierarchy and drop U. Child flips are independent and uniform, so this
    samples the pruned tree's consistent orderings uniformly; relationships
    between the remaining sensors are unchanged."""
    def __init__(self, tree, removed):
        self.tree = tree; self.removed = set(int(u) for u in removed)
        self.leaves = np.array([l for l in tree.leaves if int(l) not in self.removed])
    def sample(self, rng):
        o = self.tree.sample(rng)
        return np.array([s for s in o if int(s) not in self.removed])

def aopc_batch(predict, x, bgs, phi, kmax=10):
    """Deletion AOPC: mean over k=1..kmax of f(x) - mean_b f(x with top-k set to b)."""
    order = np.argsort(-phi)[:kmax]; Xs = []
    for k in range(1, kmax + 1):
        X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, order[:k]] = bgs[:, :, order[:k]]; Xs.append(X)
    z = np.asarray(predict(jnp.asarray(np.concatenate(Xs)))).reshape(kmax, len(bgs)).mean(1)
    f0 = float(np.asarray(predict(jnp.asarray(x[None])))[0])
    return f0 - z.mean(), f0 - z          # AOPC, full deletion curve

def ens_weights(c, tau):
    if np.isinf(tau): return np.eye(c.shape[1])[c.argmax(1)]
    w = np.exp(tau * (c - c.max(1, keepdims=True))); return w / w.sum(1, keepdims=True)
