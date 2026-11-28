"""2-layer LSTM detector (hidden 64, dropout 0.2) in JAX."""
import jax, jax.numpy as jnp, numpy as np, optax, pickle

H = 64
def init(key, D):
    ks = jax.random.split(key, 5)
    def lstm(k, i):
        s = 1 / np.sqrt(H)
        return dict(W=jax.random.uniform(k, (i + H, 4 * H), minval=-s, maxval=s), b=jnp.zeros(4 * H).at[H:2*H].set(1.0))
    return dict(l1=lstm(ks[0], D), l2=lstm(ks[1], H),
                out=dict(W=jax.random.normal(ks[2], (H, 1)) * 0.05, b=jnp.zeros(1)))

def _layer(p, xs):  # xs: (T, B, I)
    B = xs.shape[1]
    def step(c, x):
        h, cc = c
        g = jnp.concatenate([x, h], -1) @ p['W'] + p['b']
        i, f, o, u = jnp.split(g, 4, -1)
        cc = jax.nn.sigmoid(f) * cc + jax.nn.sigmoid(i) * jnp.tanh(u)
        h = jax.nn.sigmoid(o) * jnp.tanh(cc)
        return (h, cc), h
    _, hs = jax.lax.scan(step, (jnp.zeros((B, H)), jnp.zeros((B, H))), xs)
    return hs

def logits(p, X, key=None, rate=0.2):  # X: (B, T, D) -> (B,)
    hs = _layer(p['l1'], jnp.swapaxes(X, 0, 1))
    if key is not None:
        hs = hs * jax.random.bernoulli(key, 1 - rate, hs.shape) / (1 - rate)
    hs = _layer(p['l2'], hs)
    h = hs[-1]
    if key is not None:
        k2 = jax.random.fold_in(key, 1)
        h = h * jax.random.bernoulli(k2, 1 - rate, h.shape) / (1 - rate)
    return (h @ p['out']['W'] + p['out']['b'])[:, 0]

predict = jax.jit(logits)

def train(X, y, epochs=30, bs=64, lr=2e-3, seed=0):
    key = jax.random.PRNGKey(seed)
    p = init(key, X.shape[-1])
    pos_w = (y == 0).sum() / max((y == 1).sum(), 1)  # balance classes
    opt = optax.adam(lr); st = opt.init(p)
    def loss(p, xb, yb, k):
        z = logits(p, xb, k)
        w = jnp.where(yb > 0, pos_w, 1.0)
        return jnp.mean(w * optax.sigmoid_binary_cross_entropy(z, yb))
    @jax.jit
    def upd(p, st, xb, yb, k):
        l, g = jax.value_and_grad(loss)(p, xb, yb, k)
        u, st = opt.update(g, st); return optax.apply_updates(p, u), st, l
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        idx = rng.permutation(len(X)); L = []
        for s in range(0, len(X) - bs + 1, bs):
            b = idx[s:s + bs]; key, k = jax.random.split(key)
            p, st, l = upd(p, st, X[b], y[b], k); L.append(float(l))
        if ep % 5 == 4: print(f'epoch {ep+1} loss {np.mean(L):.4f}', flush=True)
    return p

def save(p, f): pickle.dump(jax.tree_util.tree_map(np.asarray, p), open(f, 'wb'))
def load(f): return jax.tree_util.tree_map(jnp.asarray, pickle.load(open(f, 'rb')))
