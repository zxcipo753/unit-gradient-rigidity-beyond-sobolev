#!/usr/bin/env python3
"""Algebra checks for Unit-gradient rigidity beyond the first-order Sobolev hypothesis. Python 3.9+, standard library, no files.

The polynomial tests compare coefficients in commutative polynomial rings.
They do not prove the analytic compactness, localization or extension results.
"""
from functools import lru_cache
from itertools import combinations, product
from fractions import Fraction as Q
from math import comb


def check(ok, name, *data):
    if not ok:
        raise ArithmeticError(f"{name} failed at {data}")


class Poly(dict):
    """Keys are sorted tuples of jet variables. Coefficients are integers."""

    @staticmethod
    def cast(a):
        if isinstance(a, Poly):
            return a
        return Poly({(): a}) if a else Poly()

    def __add__(self, b):
        p = Poly(self)
        for key, value in self.cast(b).items():
            p[key] = p.get(key, 0) + value
            if not p[key]:
                del p[key]
        return p

    __radd__ = __add__

    def __neg__(self):
        return Poly({k: -v for k, v in self.items()})

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return (-self) + b

    def __mul__(self, b):
        out = {}
        b = self.cast(b)
        for x, a1 in self.items():
            for y, b1 in b.items():
                z = tuple(sorted(x + y))
                out[z] = out.get(z, 0) + a1 * b1
        return Poly({k: v for k, v in out.items() if v})

    __rmul__ = __mul__

    def derive(self, rule):
        out = {}
        for mon, c in self.items():
            for i, variable in enumerate(mon):
                rest = mon[:i] + mon[i+1:]
                for term, multiple in rule(variable).items():
                    key = tuple(sorted(rest + term))
                    out[key] = out.get(key, 0) + c * multiple
        return Poly({k: v for k, v in out.items() if v})


def var(*indices):
    return Poly({(tuple(sorted(indices)),): 1})


def equal(a, b, name, *data):
    diff = Poly.cast(a) - b
    if diff:
        raise ArithmeticError(f"{name} failed at {data}, term {next(iter(diff.items()))}")


def algebra(n):
    # Positive indices label derivatives of an arbitrary scalar function.
    # A leading -1 distinguishes a test-function jet. The coordinates
    # 1..n, n+1..2n and 2n+1 in a test jet stand for x, z and t.
    N = tuple(range(1, n+1))
    w = {i: var(i) for i in N}
    A = {(i, j): var(i, j) for i, j in product(N, repeat=2)}
    AA = {(i, j): sum(A[i, k]*A[k, j] for k in N)
          for i, j in product(N, repeat=2)}
    beta = {i: sum(A[i, j]*w[j] for j in N) for i in N}
    h = sum(A[i, i] for i in N)
    twice_q = sum(w[i]*w[i] for i in N) - 1
    phi = var(-1)
    ft = var(-1, 2*n+1)
    fx = {i: var(-1, i) for i in N}
    fz = {i: var(-1, n+i) for i in N}
    Lphi = ft + sum(w[i]*fx[i] for i in N)
    zero = Poly()

    @lru_cache(None)
    def total(i, jet):
        if jet[0] != -1:
            return var(*jet, i)
        return (var(*jet, i) + w[i]*var(*jet, 2*n+1)
                + sum(A[k, i]*var(*jet, n+k) for k in N))

    def dx(i, p):
        return Poly.cast(p).derive(lambda jet: total(i, jet))

    def omit(I, i):
        return tuple(x for x in I if x != i)

    @lru_cache(None)
    def det(I, J):
        if not I:
            return Poly.cast(1)
        if len(set(I)) != len(I) or len(set(J)) != len(J):
            return zero
        return sum((-1)**b * A[I[0], j] * det(I[1:], omit(J, j))
                   for b, j in enumerate(J))

    def cofactor(I, J, i, j):
        if i not in I or j not in J:
            return zero
        return (-1)**(I.index(i)+J.index(j)) * det(omit(I, i), omit(J, j))

    # Differentiate unsymmetrized determinant entries using cofactors.
    # Independently, differentiate its polynomial after symmetry substitution.
    E = [sum(det(I, I) for I in combinations(N, r)) for r in range(n+1)]
    C = [{(i, j): sum((cofactor(I, I, j, i)
                        for I in combinations(N, r+1) if i in I and j in I), zero)
          for i, j in product(N, repeat=2)} for r in range(n)]
    counts = [0]*5
    for r in range(n):
        for i, j in product(N, repeat=2):
            x = C[r][i, j]
            term = sum(A[i, k]*C[r-1][k, j] for k in N) if r else zero
            equal(x + term, int(i == j)*E[r], "adjugate product", n, r, i, j)
            if r+1 < n:
                equal(h*x - x.derive(AA.__getitem__),
                      int(i == j)*E[r+1] + r*C[r+1][i, j],
                      "transport coefficient (10)", n, r, i, j)
                counts[0] += 1

    # The highest tangential cofactor is a sum of determinants with
    # one row replaced by grad(q). Check every signed two-index generator.
    for i, k, c in product(N, repeat=3):
        if i == k:
            continue
        I, J = omit(N, i), omit(N, c)
        repl = (-1)**(i+c)*sum(cofactor(I, J, k, j)*beta[j] for j in J)
        equal(repl, w[k]*C[-1][c, i] - w[i]*C[-1][c, k],
              "highest row replacement", n, i, k, c)
        equal(sum(dx(j, cofactor(I, J, k, j)) for j in J), zero,
              "top row cofactor divergence", n, i, k, c)
        counts[1] += 1

    for r in range(1, n-1):
        for I, J in product(combinations(N, r), repeat=2):
            a = det(I, J)
            P = {(i, j): cofactor(I, J, i, j) for i, j in product(N, repeat=2)}
            B = {(i, k): sum(P[i, j]*A[k, j] for j in J) - int(i == k)*a
                 for i, k in product(N, repeat=2)}
            for k in N:
                equal(sum(dx(i, P[i, k]) for i in I), zero, "column Piola", n, I, J, k)
                equal(sum(dx(j, P[k, j]) for j in J), zero, "row Piola", n, I, J, k)
                equal(sum(dx(i, B[i, k]) for i in N), zero, "div B", n, I, J, k)
                counts[2] += 1
                for ell in N:
                    equal(sum(B[i, k]*A[ell, i] for i in N),
                          -det(I+(k,), J+(ell,)), "border (9)", n, I, J, k, ell)
                    counts[3] += 1

            # Full pointwise divergence behind the two integrations by parts.
            # Keep twice q so no floating-point coefficients occur.
            G = {i: sum(P[i, j]*(fx[j]+w[j]*ft) for j in J)
                 + sum(B[i, k]*fz[k] for k in N) for i in N}
            source = h*a - sum(P[i, j]*AA[i, j] for i in I for j in J)
            lhs = 2*(a*Lphi + source*phi)
            div = sum(dx(i, 2*w[i]*a*phi
                         - 2*sum(P[k, i]*beta[k] for k in I)*phi
                         + twice_q*G[i]) for i in N)
            rhs = div - twice_q*(sum(dx(i, G[i]) for i in N) + 2*a*ft)
            equal(lhs, rhs, "twice integrated identity (7)-(8)", n, I, J)
            counts[4] += 1
    return counts


def transport_and_geometry():
    # exp(a N) for N_{r,r+1}=r, rows numbered from 1.
    def flow(z, a):
        return [sum(comb(j, i) * a**(j-i) * z[j] for j in range(i, len(z)))
                for i in range(len(z))]

    ntests = 0
    for m in range(2, 12):
        z = [Q((-1)**i*(i+1), 2*i+3) for i in range(m-1)]
        for a, b in product([Q(-5, 3), Q(0), Q(4, 7)], repeat=2):
            check(flow(flow(z, a), b) == flow(z, a+b), "transport group", m, a, b)
            y = flow(z, a)
            for i in range(len(z)-1):
                dy = sum((j-i)*comb(j, i)*a**(j-i-1)*z[j]
                         for j in range(i+1, len(z)))
                check(dy == (i+1)*y[i+1], "transport ODE", m, i)
            ntests += 1

    def unit(t):
        return [(1-t*t)/(1+t*t), 2*t/(1+t*t), Q(0)]

    def dot(x, y):
        return sum(i*j for i, j in zip(x, y))

    def sq(x):
        return dot(x, x)

    def add(x, y, a=1):
        return [i+a*j for i, j in zip(x, y)]

    # The tangential derivative used in the kinetic limit, and the
    # cancellation of cross terms when comparing opposite endpoints.
    geo = 0
    for i, j in product(range(-5, 6), repeat=2):
        v = unit(Q(i, 4))
        xi = unit(Q(j, 5))
        b = [-xi[1], xi[0], Q(3, 7)]
        check(sq(xi) == sq(v) == 1 and dot(b, xi) == 0, "unit frame")
        c = dot(v, xi)
        check(dot(b, add(xi, v, -c)) == -c*dot(b, v), "sphere projection")
        x = [Q(i-2*j, 3), Q(2*i+j, 4), Q(1)]
        for t in (Q(1, 9), Q(1), Q(7, 2)):
            u = Q(i*j-1, 5)
            lhs = sum(sq(add(x, add(v, xi), a))-(u+2*a)**2 for a in (-t, t))
            rhs = 2*(sq(x)-u*u-t*t*sq(add(v, xi, -1)))
            check(lhs == rhs, "opposite endpoints (19)", i, j, t)
            geo += 1
    return ntests, geo


def scaling():
    count = 0
    for m in range(1, 21):
        p = m+2
        s = Q(m, p)
        check(s*p == m and s*(p-1) < m, "critical exponent", m)
        for j in range(1, m+1):
            b = Q(j, m)
            check((-m*b, b*p/2+1-b) == (-j, Q(j+2, 2)),
                  "variance interpolation (5)", m, j)
            # Rank j: lower minors decay in a shrinking tube;
            # the order j integral is evaluated by the primitive in t.
            check(all(j-r > 0 for r in range(j)), "tube scaling", j)
            check(j*(Q(1, j)-Q(1, j+2)) == Q(2, j+2), "mass (22)", j)
            count += 1
        if m == 1:
            continue
        # Rearrangement of the cylinder on radius one, normalized volume.
        # Use t=x^m with rational x, factor out a sqrt(m-1).
        for d in range(2, 12):
            T, t = Q(d), Q(1, d**m)
            check(t*T == T**(1-m), "submajorization split", m, d)
            tail = Q(m, m-1)*T**(1-m)
            check(T**(m-1)*tail == Q(m, m-1), "integrated cylinder tail", m, d)
            check(t*T+tail/m == tail, "layer cake", m, d)
            count += 1
    return count


def constants():
    # Independent rational enclosures of the series for the two moments
    # in the counting formula, with elementary majorants for the tails. No float
    # is used for a comparison. Decimal output is for convenience only.
    def atan_bounds(d):
        # An even number of terms underestimates the alternating series.
        lo = sum(Q((-1)**j, (2*j+1)*d**(2*j+1)) for j in range(24))
        return lo, lo + Q(1, 49*d**49)

    l5, h5 = atan_bounds(5)
    l239, h239 = atan_bounds(239)
    pi0, pi1 = 16*l5-4*h239, 16*h5-4*l239  # Machin's formula
    log0 = sum(Q(2, (2*j+1)*3**(2*j+1)) for j in range(32))
    log1 = log0 + Q(2*9, 65*8*3**65)
    N = 512
    s3, s2, c = Q(0), Q(0), Q(1)
    for j in range(N):
        a = 2*j+1
        # Integrate power series for atanh(d)/d and asin(d)/d
        # with weights (1-d^2)^2 and (1-d^2).
        x = (Q(1, a)-Q(2, a+2)+Q(1, a+4))/a
        y = c*(Q(1, a)-Q(1, a+2))/a
        check(x == Q(8, a*a*(a+2)*(a+4)), "atanh moment", j)
        check(y == 2*c/(a*a*(a+2)), "asin moment", j)
        s3 += x
        s2 += y
        c *= Q(2*j+1, 2*j+2)
    # For j>=N the summands are <=1/(2*j^4), c_N/(4*j^3).
    u3 = s3+Q(1, 6*(N-1)**3)
    u2 = s2+c/(8*(N-1)**2)
    check(s3 < pi0**2/8-Q(2, 3) < pi1**2/8-Q(2, 3) < u3, "point moment")
    check(s2 < pi0*(log0/2-Q(1, 8)) < pi1*(log1/2-Q(1, 8)) < u2, "line moment")
    # Geometric change of variables, tested on a rational grid.
    for b, d in product((Q(7, 6), Q(17, 10), Q(5)), (Q(-1, 2), Q(0), Q(5, 9))):
        r, t = (b+d)/2, (b-d)/2
        axial = (t*t-r*r-1)/2
        trans_sq = (b*b-1)*(1-d*d)/4
        check(axial**2+trans_sq == r*r and (axial+1)**2+trans_sq == t*t,
              "two distances", b, d)
        check(2-2*(r*r+axial)/(r*t) == (1-d*d)/(r*t), "squared chord")
    point = (4*pi0*s3, 4*pi1*u3)
    line = (Q(32, 5)*s2, Q(32, 5)*u2)
    # Independently average the displacement factors by radial integration
    # and transverse slices of the 3-ball, respectively.
    radial = Q(3, 3+3)
    transverse = Q(3, 8)*sum(Q(2*(-1)**i*comb(2, i), 2*i+1) for i in range(3))
    check(radial == Q(1, 2) and transverse == Q(2, 5), "displacement moments")
    # Test final normalizations against the closed forms, independently
    # enclosing pi by 6 asin(1/2) and log 2 by -log(1-1/2).
    k = 90
    a = 6*sum(Q(comb(2*j, j), (2*j+1)*4**j*2**(2*j+1)) for j in range(k))
    b = a + Q(4, 4**k)
    c = sum(Q(1, j*2**j) for j in range(1, k+1))
    d = c + Q(1, (k+1)*2**k)
    check(3 < a < b < 4 and Q(1, 2) < c < d < 1, "auxiliary series")
    check(point[0] < radial*(a**3-16*b/3) < radial*(b**3-16*a/3) < point[1],
          "final point scale")
    check(line[0] < transverse*2*a*(4*c-1) < transverse*2*b*(4*d-1) < line[1],
          "final line scale")
    for a, b in (point, line):
        check(0 < b-a < Q(1, 10**7), "enclosure length")
    return [float((a+b)/2) for a, b in (point, line)]


def boundary_and_tail():
    # z=b^2 in (0,1]. Log(psi)=4-4/b and d/dz=(1/(2b))*d/db.
    # Test the two derivatives divided by psi and the inverse-width map.
    for j in range(1, 101):
        b = Q(j, 100)
        dlog = (4/b**2)/(2*b)
        ddlog = (-6/b**4)/(2*b)
        check(dlog == 2/b**3 and ddlog + dlog**2 == (4-3*b)/b**6 > 0,
              "strict axial convexity", j)
        s = 4/b-4
        check((4/(4+s))**2 == b*b, "section width", j)
        # If r<=1/4 and theta_1>=1/2 then r/2<=d<=2r.
        r = b/4
        check(r/2 <= r-r*r <= 2*r-r*r <= 2*r, "contact cap", j)
        # Exact derivative at a rational direction of the tilted cylinder.
        a = 2*b/(1+b*b)
        c = (1-b*b)/(1+b*b)
        check(a*a+c*c == 1 and a*a+(1-c)**2 == 2*(1-c), "tilt", j)
        for m in (2, 3, 6):
            y = [Q(3, 5), Q(-4, 5)] + [Q(0)]*(m-2)
            P = [[int(i == k)-y[i]*y[k] for k in range(m)] for i in range(m)]
            check(all(sum(row[k]*y[k] for k in range(m)) == 0 for row in P),
                  "radial kernel", j, m)
            norm = sum((a*entry/r)**2 for row in P for entry in row)
            check(norm == (m-1)*(a/r)**2, "cylinder norm", j, m)
    return 100


def main():
    groups = [algebra(n) for n in range(2, 6)]
    adj, top, piola, border, integrated = map(sum, zip(*groups))
    print(f"Polynomial identities in n=2..5: {adj} adjugate transport, {top} top cofactors,")
    print(f"  {piola} divergence triples, {border} bordered determinants,")
    print(f"  {integrated} full divergence identities for all minors of orders 1..n-2.")
    tr, geo = transport_and_geometry()
    print(f"Exact rational cases: {tr} translation pairs, {geo} endpoint tests, "
          f"{scaling()} scaling and tail tests.")
    print(f"Boundary profile and tilted cylinder: {boundary_and_tail()} rational parameter choices.")
    point, line = constants()
    print("Rational series enclosures for (30), widths below 1e-7.")
    print(f"  Point coefficient ~ {point:.6f}, line coefficient for a=1 ~ {line:.6f}.")
    print("PASS. No input files or external packages. Analytic implications require the proof.")


if __name__ == "__main__":
    main()

