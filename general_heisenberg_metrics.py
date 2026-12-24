"""Finite checks. Run with python -B, without -O.

The finite checks use integer coordinates. They neither assume an oracle for
the general truth table nor replace the all-metric lifting arguments.
"""
from itertools import product, combinations, permutations
from math import gcd
from random import Random
from collections import Counter
from fixed_group_metrics import shortcuts
from finite_shape import edges, table, metric


def mul(*args):
    a = b = c = 0
    for s, t, u in args:
        a, b, c = a+s, b+t, c+u+a*t
    return a, b, c


def inv(el):
    x, y, z = el
    return -x, -y, x*y-z


def power(el, n):
    if n < 0:
        return power(inv(el), -n)
    out = (0, 0, 0)
    while n:
        if n & 1:
            out = mul(out, el)
        n >>= 1
        el = mul(el, el)
    return out


def Y(t):
    return (0, t, 0)


def labels(N):
    R = (2*N+2)//3
    J = N-3
    m, d, b, h, r = ((3*R-1, R-1, R, 1-R, 2),
                     (3*R-2, R, R-1, R-2, 1),
                     (3*R-1, R-1, R, 2, 1))[J % 3]
    U = (1, h, 0)
    P = (-r, b, -1-J*r*d+h*r*(r+1)//2)
    D = Y(d)
    C = mul(inv(mul(P, D)), Y(m))
    return U, P, D, C


def check_height():
    modular = direct = lower = 0
    for N in range(6, 10006):
        R, J = (2*N+2)//3, N-3
        U, P, D, C = labels(N)
        assert max(abs(t) for z in (U, P, D, C) for t in z[:2]) == R
        Q = mul(P, D)
        K = mul(Q, C)
        S = mul(P, inv(Q))
        m, d, r = K[1], D[1], -P[0]
        assert K == Y(m) and S == (0, -d, r*d)
        assert mul(K, S) == mul(S, K)
        l, err = divmod(J*d-P[1]-U[1]*r, m)
        assert not err
        assert mul(power(U, r), power(K, l), power(S, J), P) == (0, 0, -1)
        assert J-m < -N-1 and J+m > N
        iv = pow(d, -1, m)
        assert min(iv, m-iv) > J
        if r == 1:
            assert iv > J+1  # only this sign is possible with two switches
        if N <= 360:
            # Enumerate both terminal choices and all counts of right steps,
            # including cancellations. Check center conditions for each split.
            for k in range(1, N+1):
                for tail in (0, 1):
                    for charge in range(-N+k, N-k+1):
                        if (d*(charge-tail)-P[1]-U[1]*r) % m:
                            continue
                        for steps in range(abs(charge), N-k+1, 2):
                            assert k <= 3
                            if k == 1:
                                continue
                            for i in range(-(steps-charge)//2, (steps+charge)//2+1):
                                if k == 2:
                                    # r*(di-mt)=1
                                    assert (r*d*i-1) % (r*m)
                                else:
                                    assert (d*i % m) not in (1, m-1)
                                direct += 1
            for modulus in range(1, 257):
                t = next(t for t in range(modulus) if gcd(m*t-d, modulus) == 1)
                x = -pow(m*t-d, -1, modulus)
                walk = mul(power(U, r-x), power(K, t), S, power(U, x),
                           power(K, l-t), power(S, J-1), P)
                assert walk[:2] == (0, 0) and walk[2] % modulus == 0
                modular += 1
        # A putative smaller-height triangle after the inverse bound.
        H = R-1
        for mm in range(2*J+3, 3*H+1):
            for ss in range(mm-2*H, H+1):
                lower += 1
                g = gcd(mm, ss)
                period = mm//g
                k = pow(ss//g, -1, period)
                assert min(k, period-k) <= J
    print("four-label heights", 10000, "signed splits", direct,
          "modular walks", modular, "smaller triangles", lower)


def check_six():
    # Exhaust the comparison model including every possible nonzero left
    # side of cost <=362. Higher costs cannot move past any right side.
    changed = []
    count = 0
    for r, s, t, u in product(range(23), range(3), range(2), range(2)):
        for q in range(4):
            def lt(w):
                return 16*r+129*s+t*w+362*u < (16, 129, w, 362)[q]
            if lt(354) != lt(358):
                changed.append((r, s, t, u, q))
            count += 1
    assert changed == [(6, 2, 0, 0, 2)]
    # Independent specific 6-prescription witness for the smaller metric.
    B, M = 83, 5**11
    lab = [Y(2), Y(2*B), Y(2*B**2), (0, -2*(1+2*B+2*B**2), -1)]
    assert sum(abs(g[1]) for g in lab)*23 < M-1 and 3*23 < B
    d = table(6, [{(0, 1): 16, (2, 3): 129, (4, 5): 354}.get(e, 362)
                  for e in edges(6)])
    tree = ((4, 1), (1, 2), (3, 1), (1, 5))
    eligible = set()
    checks = 0
    for i, j, cnt, k, cost in shortcuts(d, tree, 'uvvvvv'):
        checks += 1
        if not sum(g[1]*n for g, n in zip(lab, cnt, strict=True)) % M:
            assert cnt in ((1, 2, 2, 1), (-1, -2, -2, -1))
            assert {i, j} == {4, 5} and k <= 4
            eligible.add((k, cost))
    assert eligible == {(0, 258), (2, 290), (4, 322)}
    for m in range(1, 4097):
        t = next(t for t in range(m) if gcd(M*t+2*B+2*B**2, m) == 1)
        x = pow(M*t+2*B+2*B**2, -1, m)
        pair = mul(lab[1], lab[2])
        w = mul(lab[0], Y(-M*t), (x, 0, 0), Y(M*t), pair,
                (-x, 0, 0), pair, lab[3])
        assert w == (0, 0, x*(M*t+2*B+2*B**2)-1) and w[2] % m == 0
    print("six points", count, "comparisons", changed, checks, "path states",
          sorted(eligible), "central orders", 4096)


def check_stars():
    # Direct images of the correction with x,p,q,y free modulo m.
    cases = 0
    for m in range(2, 10):
        for a, b, c in product(range(m), repeat=3):
            k = (a+b+c) % m
            vals = {(a*x*(p+q)+b*x*y+c*y*(k-p)) % m
                    for x, y, p, q in product(range(m), repeat=4)}
            assert vals == set(range(0, m, gcd(a, b, c, m)))
            cases += 1
    print("star coefficient triples", cases)


def check_four_bounded():
    # Enumerate the three-site test and the possible five-visit lifts.
    pts = set(range(4))
    orders = list(permutations(range(3)))
    def cyclic_interleave(w):
        if sorted(Counter(w).values()) != [1, 2, 2]:
            return False
        rep = [x for x in w if w.count(x) == 2]
        return all(r != s for r, s in zip(rep, rep[1:]+rep[:1], strict=True))
    interleaved = [w for w in product(range(3), repeat=5) if cyclic_interleave(w)]
    requests = [w for k in (3, 4) for w in product(range(3), repeat=k)
                if len(set(w)) == 3 and all(i != j for i, j in zip(w, w[1:]))]
    counts = Counter()
    E = edges(4)
    for data in product(range(1, 8), repeat=6):
        if max(data) > 5*min(data):
            continue
        d = table(4, data)
        if not metric(d):
            continue
        counts['labelled'] += 1
        if max(data) <= 2*min(data):
            continue
        # Find (II) using the incidence criterion, without choosing a bridge.
        def length(e):
            return d[e[0]][e[1]]
        if not any(length(e)+length(f) < length(g) and
                   not (set(e) & set(f) & set(g))
                   for e, f in combinations(E, 2) for g in E):
            continue
        counts['three sites'] += 1
        if any(3*length(e)+length(f) < length(g) and
               (not set(e) & set(f) or not set(f) & set(g))
               for e, f, g in permutations(E, 3)):
            counts['unit'] += 1
            continue
        found = False
        for pair in E:
            sites = [pair]+[(i,) for i in sorted(pts-set(pair))]
            lo, hi = [[0]*3 for _ in range(3)], [[0]*3 for _ in range(3)]
            for a, b in product(range(3), repeat=2):
                vals = [d[i][j] for i in sites[a] for j in sites[b]]
                lo[a][b] = min(vals)
                hi[a][b] = max(vals)
            def works(w):
                return sum(lo[i][j] for i, j in zip(w, w[1:])) < hi[w[0]][w[-1]]
            if any(map(works, requests)) and not any(map(works, interleaved)):
                found = True
                break
        assert found, (data, d)
        counts['bridge'] += 1
    print("four-point diameter bound", dict(counts))


def block_values(m, a, b, word):
    # Each letter is a conjugate of X(a) or Y(b), along with its own
    # central coefficient. The state remembers both (unscaled) exponents.
    states = {(0, 0, 0)}
    for y_letter, offset in word:
        if y_letter:
            states = {(x, (y+t) % m, (z+t*(offset+a*b*x)) % m)
                      for x, y, z in states for t in range(m)}
        else:
            states = {((x+t) % m, y, (z+t*offset) % m)
                      for x, y, z in states for t in range(m)}
    return states


def check_eight():
    rng = Random(263)
    checks = 0
    for m in (4, 5, 6, 8, 9, 10):
        for lens in ((1, 2, 2), (2, 1, 2), (2, 2, 1), (2, 2, 2)):
            for starts in product((0, 1), repeat=3):
                a, b = rng.randrange(1, m), rng.randrange(1, m)
                # Arbitrary offsets include the central shifts from conjugation.
                shifts = [[rng.randrange(m) for _ in range(2)] for _ in lens]
                def word(sizes):
                    return [((s+j) % 2, pair[(s+j) % 2])
                            for s, pair, num in zip(starts, shifts, sizes, strict=True)
                            for j in range(num+1)]
                orig = block_values(m, a, b, word([n+2 for n in lens]))
                short = block_values(m, a, b, word(lens))
                assert orig == short
                g = gcd(m, a*b, *(u-v for left, right in zip(shifts, shifts[1:])
                                   for u, v in zip(left, right, strict=True)))
                assert len(short) == m**3//g
                checks += 1
    print("three-segment modular images", checks)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run the tests without -O')
    check_six()
    check_height()
    check_four_bounded()
    check_stars()
    check_eight()
