"""Independent finite tests of the metric conditions.

Python 3. The metric comparisons use exact integers, without rescaling.
The partition test does not assume either of the two stated obstructions.
"""
from itertools import product, combinations, permutations
from functools import lru_cache
from collections import Counter


@lru_cache(None)
def edges(n):
    return tuple(combinations(range(n), 2))


def table(n, lengths):
    d = [[0]*n for _ in range(n)]
    for (i, j), l in zip(edges(n), lengths, strict=True):
        d[i][j] = d[j][i] = l
    return d


def metric(d):
    for i, j, k in combinations(range(len(d)), 3):
        a, b, c = d[i][j], d[j][k], d[i][k]
        if a+b < c or b+c < a or c+a < b:
            return False
    return True


def restriction(d, ids):
    return [[d[i][j] for j in ids] for i in ids]


def shape(d):
    """Direct formula with endpoints, oriented steps and incidence tests."""
    es = [(d[i][j], i, j) for i, j in edges(len(d))]
    if not es:
        return False
    if max(es)[0] > 3*min(es)[0]:
        return True
    for length, x, y in es:
        choices = [(a,b) for l, i, j in es if l < length
                   for a,b in ((i,j), (j,i))]
        for (a,b), (c,e) in product(choices, repeat=2):
            if d[a][b]+d[c][e] >= length:
                continue
            if not ({x,a} & {b,c} or {b,c} & {e,y} or {x,a} & {e,y}):
                return True
    return False


@lru_cache(None)
def partitions(n):
    if not n:
        return ((),)
    out = []
    for part in partitions(n-1):
        for i in range(len(part)):
            out.append(part[:i]+(part[i]+(n-1,),)+part[i+1:])
        out.append(part+((n-1,),))
    return tuple(out)


def partition_test(d):
    """Try all zero components and their cheapest two- and three-step walks."""
    n = len(d)
    for part in partitions(n):
        if len(part) < 2:
            continue
        cost, span = {}, {}
        for i, j in edges(len(part)):
            ds = [d[x][y] for x in part[i] for y in part[j]]
            cost[i,j] = cost[j,i] = min(ds)
            span[i,j] = span[j,i] = max(ds)
            if 3*cost[i,j] < span[i,j]:
                return True
        for i, j, k in permutations(range(len(part)), 3):
            if cost[i,j]+cost[j,k] < span[i,k]:
                return True
    return False


def verify_metrics():
    for n, top in ((3, 12), (4, 6)):
        totals = Counter()
        for ls in product(range(1, top+1), repeat=len(edges(n))):
            d = table(n, ls)
            if metric(d):
                b = shape(d)
                assert b == partition_test(d), ls
                if n == 3:
                    assert b == (max(ls) > 3*min(ls))
                totals[b] += 1
        print("metrics", n, "diameter at most", top, dict(totals))
    totals = Counter()
    for a, b in combinations(range(15), 2):
        for c in set(range(15))-{a,b}:
            ls = [4]*15
            ls[a] = ls[b] = 2
            ls[c] = 5
            d = table(6, ls)
            if not metric(d):
                continue
            bad = shape(d)
            assert bad == partition_test(d), ls
            minimal = bad and not any(shape(restriction(d, p))
                                      for p in combinations(range(6), 5))
            if minimal:
                assert len(set(edges(6)[a]+edges(6)[b]+edges(6)[c])) == 6
            totals[bad,minimal] += 1
    print("six-point incidence pairs (obstruction, minimal)", dict(totals))
    assert totals[True,True] and totals[False,False]


def verify_markers():
    """Enumerate walks on three disjoint pairs, including reversed orientations."""
    counts = Counter()
    def visit(x, here, net, ordinary):
        for y in (here, here^1):
            nw = list(net)
            if y != here:
                nw[here//2] += 1 if here%2 == 0 else -1
            counts['walks'] += 1
            if len(set(nw)) == 1:
                reached = {x}
                for _ in range(6):
                    for u,v in ordinary:
                        if u in reached or v in reached:
                            reached.update((u,v))
                if y not in reached:
                    assert abs(nw[0]) == 1, (x,y,nw,ordinary)
                    counts['disconnected'] += 1
            if len(ordinary) < 4:
                for k in range(6):
                    if k != y:
                        visit(x, k, nw, ordinary+[(y,k)])
    for x in range(6):
        visit(x, x, [0,0,0], [])
    print("oriented marker walks", dict(counts))
    assert counts['disconnected']


def verify_thresholds():
    n = 0
    for a in range(1, 35):
        for diameter in range(3*a+1, 400):
            h = (diameter-a+4*a-1)//(4*a)
            assert (2*h+1)*a < diameter <= (4*h+1)*a
            n += 1
    print("strict aspect-ratio thresholds", n)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify_metrics()
    verify_markers()
    verify_thresholds()
