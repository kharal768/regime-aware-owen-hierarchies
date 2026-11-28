"""Worked toy example: exact Owen values of a 4-sensor detector under two hierarchies,
by enumerating all hierarchy-consistent orderings.
Output: results/toy_example.json.   Paper: Table 1.
"""
import itertools, json, numpy as np
def f(z):  # z: 0/1 presence of sensors 1..4 (instance = 1, background = 0)
    return 3.0 * z[0] * z[1] * z[2] + 1.2 * z[3]
def value(S): z = np.zeros(4); z[list(S)] = 1; return f(z)
def consistent(order, groups):
    pos = {s: i for i, s in enumerate(order)}
    return all(max(pos[s] for s in g) - min(pos[s] for s in g) == len(g) - 1 for g in groups)
def owen(groups):
    phi = np.zeros(4); orders = [o for o in itertools.permutations(range(4)) if consistent(o, groups)]
    for o in orders:
        S = []
        for s in o: phi[s] += value(S + [s]) - value(S); S.append(s)
    return phi / len(orders), len(orders)
out = {}
for name, g in [('Shapley (no hierarchy)', []), ('H_A: {s1,s3},{s2,s4}', [(0, 2), (1, 3)]), ('H_B: {s1,s2},{s3,s4}', [(0, 1), (2, 3)])]:
    phi, k = owen(g); out[name] = dict(phi=[round(x, 3) for x in phi], orderings=k, ranking=[f's{i+1}' for i in np.argsort(-phi, kind='stable')])
print(json.dumps(out, indent=1)); json.dump(out, open('../results/toy_example.json', 'w'), indent=1)
