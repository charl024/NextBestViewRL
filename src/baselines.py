"""Baselines, for comparison"""

import itertools

import numpy as np

def random_views(P, views, start, k, rng):
    ''' Get a set of k views, randomly '''
    rest = [v for v in range(len(P)) if v != start]
    return [start] + list(rng.choice(rest, size=k-1, replace=False))

def farthest_point(P, views, start, k, rng=None):
    ''' Next views are one with largest angle to nearest chosen view '''
    d = views / np.linalg.norm(views, axis=1, keepdims=True)
    chosen = [start]
    for _ in range(k - 1):
        closest = (d @ d[chosen].T).max(axis=1)
        closest[chosen] = np.inf
        chosen.append(int(closest.argmin()))
    return chosen

def top_k_area(P, views, start, k, rng=None, A=None):
    ''' The single-view salient-view metric applied k-1 times. '''
    A = P.sum(axis=1) if A is None else A
    order = [int(v) for v in np.argsort(-A) if v != start]
    return [start] + order[:k - 1]

def greedy(P, views, start, k, rng=None):
    ''' Greedy choice algorithm, choices are based on knowing the table already '''
    best = P[start].copy()
    chosen = [start]
    for _ in range(k - 1):
        g = np.maximum(P - best, 0.0).sum(axis=1)
        g[chosen] = -1.0
        a = int(g.argmax())
        chosen.append(a)
        best = np.maximum(best, P[a])
    return chosen

def optimal(P, views, start, k, rng=None):
    ''' Brute force search over all view sets after the start view (k = 3 or 4).
        Loops over the first k - 2 views; the last view is scored for all candidates at once. '''
    assert k in (3, 4), "brute force is limited to k = 3 or 4"
    rest = np.array([v for v in range(len(P)) if v != start])
    best_val, best_set = -1.0, None
    for combo in itertools.combinations(range(len(rest)), k - 2):
        last = rest[combo[-1] + 1:]                     # each set once, in index order
        if len(last) == 0:
            continue
        chosen = rest[list(combo)]
        B = np.maximum.reduce([P[start], *P[chosen]])
        vals = np.maximum(B, P[last]).sum(axis=1)
        j = int(vals.argmax())
        if vals[j] > best_val:
            best_val, best_set = vals[j], [*chosen, last[j]]
    return [start, *(int(v) for v in best_set)]

def fixed_sequence(P, views, start, k, rng=None, seq=None):
    ''' Shape-blind baseline: the same views for every object with the same start view.
        seq (n_views, >= k) comes from fixed_sequence.fit on the training meshes. '''
    return [int(v) for v in seq[start, :k]]

BASELINES = {"random": random_views, "farthest": farthest_point, "top_k_area": top_k_area, "greedy": greedy}
