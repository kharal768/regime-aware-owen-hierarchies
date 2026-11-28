"""Numerical check of Proposition 1 (Eq. 1) by exact enumeration on random games and
random binary hierarchies. Prints the maximum absolute error. Paper: Section 2.2.
"""
import itertools, numpy as np
rng = np.random.default_rng(0)
def orders_of(tree):  # tree: int leaf or (left,right); all consistent orderings
    if isinstance(tree, int): return [[tree]]
    L, R = orders_of(tree[0]), orders_of(tree[1])
    return [a + b for a in L for b in R] + [b + a for a in L for b in R]
def owen(v, tree, players):
    os_ = orders_of(tree); phi = {p: 0.0 for p in players}
    for o in os_:
        S = frozenset()
        for p in o: phi[p] += v(S | {p}) - v(S); S = S | {p}
    return {p: x / len(os_) for p, x in phi.items()}
def prune(tree, u):
    if isinstance(tree, int): return None if tree == u else tree
    a, b = prune(tree[0], u), prune(tree[1], u)
    return b if a is None else a if b is None else (a, b)
def leaves(t): return [t] if isinstance(t, int) else leaves(t[0]) + leaves(t[1])
def rand_tree(ps):
    if len(ps) == 1: return ps[0]
    k = rng.integers(1, len(ps)); ps = [int(x) for x in rng.permutation(ps)]; return (rand_tree(ps[:k]), rand_tree(ps[k:]))
def lca_split(tree, t, u):
    while not isinstance(tree, int):
        a, b = tree; la, lb = leaves(a), leaves(b)
        if t in la and u in la: tree = a
        elif t in lb and u in lb: tree = b
        else: return (a, b) if t in la else (b, a)
maxerr = 0; maxpred = 0
for trial in range(300):
    D = int(rng.integers(3, 7)); P = list(range(D))
    coef = {frozenset(c): rng.normal() for k in range(1, D + 1) for c in itertools.combinations(P, k) if rng.random() < 0.6}
    v = lambda S: sum(c for k, c in coef.items() if k <= S)
    H = rand_tree(P); T, U = rng.choice(D, 2, replace=False); T, U = int(T), int(U)
    lhs = owen(v, H, P)[T] - owen(lambda S: v(S - {U}), prune(H, U), [p for p in P if p != U])[T]
    # RHS: 1/2 E_C psi_T^A(S -> v(S|C|B) - v(S|C|B\U)); enumerate orderings of H to get distribution of C
    A, B = lca_split(H, T, U); A_set, B_set = set(leaves(A)), set(leaves(B)); blk = A_set | B_set
    Cs = []
    for o in orders_of(H):
        pos = [i for i, p in enumerate(o) if p in blk]; Cs.append(frozenset(o[:pos[0]]))
    rhs = 0.0
    for C in Cs:
        g = lambda S, C=C: v(S | C | B_set) - v(S | C | (B_set - {U}))
        rhs += 0.5 * owen(g, A, leaves(A))[T]
    rhs /= len(Cs)
    maxerr = max(maxerr, abs(lhs - rhs)); maxpred = max(maxpred, abs(lhs))
print('max |LHS-RHS| =', maxerr, ' max |LHS| =', maxpred)
