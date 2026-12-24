"""Finite checks. No group or undecidability oracles.

The walks are generated on the original zero forests without using the
one-edge lemma, excursion cost bounds, or parity capacities to prune them.
"""
from collections import Counter
from functools import lru_cache
from itertools import product, combinations, permutations
from math import gcd
from heapq import heappop, heappush
from finite_shape import edges, table, metric, partitions


def three_sites(d):
    """Test directly via all partitions."""
    for part in partitions(len(d)):
        if len(part) < 3:
            continue
        for a, b, c in permutations(part, 3):
            if (min(d[i][j] for i in a for j in b)
                + min(d[i][j] for i in b for j in c)
                    < max(d[i][j] for i in a for j in c)):
                return True
    return False


@lru_cache(None)
def tree_runs(n, tree, start):
    """All final vertices of a zero run and oriented tree-edge counts."""
    out = []
    def walk(i, prev, hist):
        out.append((i, tuple(hist)))
        for k, (u, v) in enumerate(tree):
            if i not in (u, v):
                continue
            j = v if i == u else u
            if j == prev:
                continue
            new = hist.copy()
            new[k] = 1 if i == u else -1
            walk(j, i, new)
    walk(start, -1, [0]*len(tree))
    return out


def shortcuts(d, tree, sites):
    """Dijkstra on vertices, net counts and number of changes of site."""
    n = len(d)
    longest = max(map(max, d))
    for start in range(n):
        base = (start, (0,)*len(tree), 0)
        heap = [(0, base)]
        best = {base: 0}
        while heap:
            cost, state = heappop(heap)
            if cost != best[state]:
                continue
            at, vec, switches = state
            for end, delta in tree_runs(n, tree, at):
                nxt = tuple(a+b for a,b in zip(vec, delta, strict=True))
                if cost < d[start][end]:
                    yield start, end, nxt, switches, cost
                for k, length in enumerate(d[end]):
                    new = cost+length
                    if length and new < longest:
                        alt = switches + (sites[end] != sites[k])
                        target = (k, nxt, alt)
                        if best.get(target, longest) > new:
                            best[target] = new
                            heappush(heap, (new, target))


def verify_two_sites():
    totals = Counter()
    for n, top in ((3, 17), (4, 8)):
        for vals in product(range(1, top+1), repeat=len(edges(n))):
            a = vals[0]  # edge 0,1
            L = vals[-1]  # edge 1,2 (triangle) or 2,3 (four points)
            if L <= 3*a:
                continue
            d = table(n, vals)
            if not metric(d) or three_sites(d):
                continue
            odd = 3*a < L <= 5*a
            even = 4*a < L <= 6*a
            if n == 3:
                tests = [('triangle', ((0,2),), 'aba', odd)]
            else:
                tests = [('odd', ((2,0),(1,3)), 'abab', odd),
                         ('even', ((2,0),(0,3)), 'abaa', even)]
            for name, tree, sites, expect in tests:
                if not expect:
                    continue
                largest = 0
                for x, y, net, switches, cost in shortcuts(d, tree, sites):
                    if len(set(net)) == 1:
                        assert abs(net[0]) == 1
                        largest = max(largest, (switches+1)//2)
                assert largest == 2, (name, vals, largest)
                totals[name] += 1
    assert min(totals[k] for k in ('triangle','odd','even')) > 0
    print('walk capacities for the nonseparation examples', dict(totals))


def verify_stretched():
    totals = Counter()
    for a in range(1, 5):
        for b in range(a, 7):
            for c in range(b, a+b+1):
                for L in range(2*b+c+1, 2*b+c+1+5*a):
                    # 0 = p, 1 = q, 2 = r, 3 = x
                    d = table(4, (b,c,L,a,L,L))
                    assert metric(d)
                    n = (L-1-2*b-c)//a+2
                    mincost = None
                    found = set()
                    for x, y, net, switches, cost in shortcuts(
                            d, ((3,0),(1,2)), 'abba'):
                        assert net != (0,0)
                        if net != (1,n):
                            continue
                        assert x == 3 and switches <= 3, (d, x, y, net, switches)
                        found.add(switches)
                        if switches == 3 and y == 2:
                            mincost = cost if mincost is None else min(cost,mincost)
                    assert mincost == 2*b+c+(n-2)*a, (d, n, found, mincost)
                    totals[n] += 1
    print('excursions with prescribed net count', dict(totals))


def verify_arithmetic():
    for m in range(1, 1001):
        mod = 5*m
        u = next(v for v in range(2,mod,5) if gcd(v,mod) == 1)
        v = pow(u,-1,mod)
        assert v % 5 == 3 and (u*v-1) % m == 0
        assert any((12*t*t-7*t+1) % m == 0 for t in range(m))
        for b in (3, 8, 25, 60, 100):
            M = 4*b+3
            t = next(j for j in range(m) if gcd(2+M*j,m) == 1)
            s = pow(2+M*t,-1,m)
            assert (s*(2+M*t)-1) % m == 0
    print('congruence tests, each modulus from 1 to 1000')


def verify_interleaving():
    def reduced(word):
        out = []
        for c in word:
            if not out or c != out[-1]:
                out.append(c)
        if len(out)>1 and out[0]==out[-1]:
            out.pop()
        return out
    def interleaves(w):
        return any(w[i]==w[k] and w[j]==w[l] and w[i]!=w[j]
                   for i,j,k,l in combinations(range(len(w)),4))
    tested = 0
    for size in range(3,10):
        for w in product('ABC', repeat=size):
            if len(set(w))==3:
                assert interleaves(w) == (len(reduced(w))>=5)
                tested += 1
    print('cyclic words on three sites', tested)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    verify_arithmetic()
    verify_interleaving()
    verify_two_sites()
    verify_stretched()
