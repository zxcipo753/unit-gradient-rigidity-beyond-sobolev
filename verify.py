#!/usr/bin/env python3
"""Finite algebraic checks for Unit-gradient rigidity beyond the first-order Sobolev hypothesis.

Run with Python 3.8 or later and the standard library. No files are read.
The tests cover polynomial and series identities and particular models.
The estimates and classification on smooth manifolds are analytic.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial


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
                      "transport coefficient (A.4)", n, r, i, j)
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
                          -det(I+(k,), J+(ell,)), "border (A.3)", n, I, J, k, ell)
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
            equal(lhs, rhs, "twice integrated identity (A.1)-(A.2)", n, I, J)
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
            check(lhs == rhs, "opposite endpoints (28)", i, j, t)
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
                  "variance interpolation", m, j)
            # Rank j: lower minors decay in a shrinking tube;
            # the order j integral is evaluated by the primitive in t.
            check(all(j-r > 0 for r in range(j)), "tube scaling", j)
            check(j*(Q(1, j)-Q(1, j+2)) == Q(2, j+2), "mass (44)", j)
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


def accumulate(d, key, value):
    if value:
        d[key] = d.get(key, 0) + value
        if not d[key]:
            del d[key]


def exterior_control():
    """Exterior multiplication by sum e_{2i} wedge e_{2i+1}, and its adjoint."""
    count = 0
    mid = 0
    for m in range(1, 8):
        pairs = [3 << (2*i) for i in range(m)]
        for mask in range(1 << (2*m)):
            # Moving a complete adjacent pair past other factors has even sign.
            k = bin(mask).count("1")
            out = {}
            for p in pairs:
                if not (mask & p):
                    lifted = mask | p
                    for q in pairs:
                        if lifted & q == q:
                            accumulate(out, lifted ^ q, 1)
                if mask & p == p:
                    lowered = mask ^ p
                    for q in pairs:
                        if not (lowered & q):
                            accumulate(out, lowered | q, -1)
            check(out == ({mask: m-k} if k != m else {}), "Lefschetz", m, mask)
            count += 1
            mid += int(k == m-1)
        check(comb(2*m, m-1) == comb(2*m, m+1), "middle dimensions", m)
    print("Exterior commutator: %d basis monomials, %d in degree m-1 (m=1..7)" %
          (count, mid))


# Bivariate jets use (power of s, power of h), h = sign*(t-s).
# No floating point and no sorting of Jacobi eigendirections is involved.
def add(*polys):
    out = {}
    for a in polys:
        for ij, x in a.items():
            accumulate(out, ij, x)
    return out


def scale(p, a):
    return {ij: a*x for ij, x in p.items() if a*x}


def mul(p, q, cap):
    out = {}
    for (i, j), x in p.items():
        for (k, l), y in q.items():
            if i+j+k+l <= cap:
                accumulate(out, (i+k, j+l), x*y)
    return out


def dh(p):
    return {(i, j-1): j*x for (i, j), x in p.items() if j}


def integrate_twice(p, cap):
    return {(i, j+2): x*Q(1, (j+1)*(j+2)) for (i, j), x in p.items()
            if i+j+2 <= cap}


def mat(n, f):
    return [[f(i, j) for j in range(n)] for i in range(n)]


def pmatmul(A, B, cap):
    n = len(A)
    return mat(n, lambda i, j: add(*(mul(A[i][k], B[k][j], cap)
                                    for k in range(n))))


def det_variation(J, variation, cap):
    """Leibniz determinant and its derivative by a two-term product rule."""
    n = len(J)
    K, D = {}, {}
    for perm in permutations(range(n)):
        inv = sum(x > y for i, x in enumerate(perm) for y in perm[i+1:])
        a, d = {(0, 0): (-1)**inv}, {}
        for i, j in enumerate(perm):
            d = add(mul(d, J[i][j], cap), mul(a, variation[i][j], cap))
            a = mul(a, J[i][j], cap)
        K = add(K, a)
        D = add(D, d)
    return K, D


def reverse_jet(poly, sign):
    # J(s,t) in the same orbit frame. Substitute (s + sign*h, -h).
    out = {}
    for (i, j), x in poly.items():
        for r in range(i+1):
            accumulate(out, (i-r, j+r), x*comb(i, r)*sign**r*(-1)**j)
    return out


def jacobi_data(m, sign, cap):
    # R at signed position sign*s+h. Adjacent off-diagonal entries vary,
    # and R(0) does not commute with its derivative when m >= 2.
    def coefficient(i, j):
        a = (i+1)**2 if i == j else 0
        b = 2*int(abs(i-j) == 1) + (i+2)*int(i == j)
        c = (i+1)*(j+1) - int(i == j)
        return {key: x for key, x in
                [((0, 0), a), ((1, 0), b*sign), ((0, 1), b),
                 ((2, 0), c), ((1, 1), 2*c*sign), ((0, 2), c)] if x}
    R = mat(m, coefficient)
    start = mat(m, lambda i, j: {(0, 1): 1} if i == j else {})
    J = start
    # Picard iteration on J = h I - double integral of R J.
    for _ in range((cap+1)//2):
        RJ = pmatmul(R, J, cap)
        J = mat(m, lambda i, j: add(start[i][j],
                                     scale(integrate_twice(RJ[i][j], cap), -1)))
    Jp = mat(m, lambda i, j: dh(J[i][j]))
    RJ = pmatmul(R, J, cap-2)
    for i in range(m):
        for j in range(m):
            check(not add(dh(Jp[i][j]), RJ[i][j]), "Jacobi ODE", i, j, sign)
            check(not add(J[i][j], reverse_jet(J[j][i], sign)),
                  "two-endpoint reciprocity", m, sign, i, j)
    return J, Jp


def integrated_moments(poly, coeff, cap, sign):
    # Exact undifferentiated integral of s^i h^j * t^r over 0 <= t <= s.
    out = {}
    for (i, j), x in poly.items():
        for r, c in enumerate(coeff):
            d = i+j+r+1
            if d <= cap:
                accumulate(out, d, c*x*(-sign)**j *
                           Q(factorial(j)*factorial(r), factorial(j+r+1)))
    return out


def differentiated_integral(poly, r, order, sign, stop):
    # Independent monomial expansion in s,t. Differentiate in s first,
    # keeping t fixed, then integrate t^r. Moving-end term is separate.
    out = {}
    for (i, j), x in poly.items():
        degree = i+j+r+1-order
        if degree > stop:
            continue
        for k in range(j+1):
            a = i+j-k
            if a >= order:
                c = sign**j * (-1)**(j-k) * comb(j, k)
                factor = Q(factorial(a), factorial(a-order)*(k+r+1))
                accumulate(out, degree, x*c*factor)
    return out


def riccati_control(m, sign, K, D, depth):
    """An independent one-variable replay at s=0.

    Use the shape operator Rho = J' J^{-1} = I/h + sum A_k h^k.
    Its Riccati equation and the log volume equation do not require
    either determinants or the entries of J. The ordering in S J'
    is first distinguished in this test at h^(m+7).
    """
    def curvature(d, i, j):
        if d == 0:
            return (i+1)**2 if i == j else 0
        if d == 1:
            return (i+2 if i == j else (2 if abs(i-j) == 1 else 0))
        if d == 2:
            return (i+1)*(j+1) - int(i == j)
        return 0

    A = {}
    volume = [1]
    shear = [0]
    for k in range(1, depth+1):
        # A_k = -(R_(k-1) + sum A_i A_(k-1-i))/(k+2).
        def entry(i, j):
            quad = sum(A[r][i][a]*A[k-1-r][a][j]
                       for a in range(m) for r in range(1, k-1))
            return -(curvature(k-1, i, j)+quad)*Q(1, k+2)
        A[k] = mat(m, entry)
        check(A[k] == [list(row) for row in zip(*A[k])], "shape symmetry")
        volume.append(sum(trace(A[r])*volume[k-1-r] for r in range(1, k))*Q(1, k))
        c = sum((2*i-m+1)*A[k][i][i] for i in range(m))
        if k >= 2:
            c += 2*sign*sum(A[k-1][i][i+1] for i in range(m-1))
        shear.append(c)
    for k in range(depth+1):
        check(K.get((0, m+k), 0) == volume[k], "Riccati volume", m, sign, k)
        expected = sum(volume[k-r]*shear[r] for r in range(k+1))
        check(D.get((0, m+k), 0) == expected, "Riccati shear", m, sign, k)


def volterra_control():
    trials, comparisons = 0, 0
    for m in range(1, 5):
        cap = m+7
        for sign in (-1, 1):
            J, Jp = jacobi_data(m, sign, cap+1)
            # S_0 = diag(2i-m+1), S_1 has ones just off the diagonal.
            # The actual test on the source side is S(t) = S_0 + t S_1.
            def shear(i, j):
                if i == j:
                    return scale({(0, 0): 1}, 2*i-m+1)
                if abs(i-j) == 1:
                    return {(1, 0): 1, (0, 1): sign}
                return {}
            S = mat(m, shear)
            K, D = det_variation(J, pmatmul(S, Jp, cap), cap)
            riccati_control(m, sign, K, D, cap-m)
            if m == 2:
                # Explicit negative control. At this jet order the two
                # matrix products agree through m+6 at s=0, but then differ.
                _, swapped = det_variation(J, pmatmul(Jp, S, cap), cap)
                check(all(D.get((0, j), 0) == swapped.get((0, j), 0)
                          for j in range(m+7)), "low-order control")
                check(D.get((0, m+7), 0) != swapped.get((0, m+7), 0),
                      "swapped product undetected", sign)
            check(K[0, m] == 1 and all(j >= m for i, j in K), "volume order")
            check(K.get((0, m+1), 0) == 0 and
                  K[0, m+2] == -Q(sum((i+1)**2 for i in range(m)), 6),
                  "volume curvature", m, sign)
            check(all(j >= m+1 for i, j in D), "shear order", m, sign)
            sr = sum((2*i-m+1)*(i+1)**2 for i in range(m))
            check(D.get((0, m+1), 0) == -Q(sr, 3), "anisotropic term", m, sign)
            _, bad = det_variation(J, Jp, cap)
            check(bad[0, m-1] == m, "nonzero trace control", m, sign)
            # Solve using (m+1)-fold differentiation, then test against
            # the original integral via beta moments (no differentiation).
            order, stop = m+1, cap-m
            rhs = differentiated_integral(D, 0, order, sign, stop)
            # The signed kernel yields this diagonal term. The overall
            # sign in (12) cancels in (13) and is not tested by this replay.
            diag = (-sign)**m*factorial(m)
            cols = [differentiated_integral(K, r, order, sign, stop)
                    for r in range(stop+1)]
            check(all(k > r for r, col in enumerate(cols) for k in col),
                  "nontriangular remainder")
            coeff = []
            for d in range(stop+1):
                rem = sum(b*cols[r].get(d, 0) for r, b in enumerate(coeff))
                coeff.append((rhs.get(d, 0)-rem)*Q(1, diag))
            left = integrated_moments(K, coeff, cap+1, sign)
            right = integrated_moments(D, [1], cap+1, sign)
            check(left == right, "Volterra replay", m, sign, left, right)
            check(coeff[0] == 0 and coeff[1] == Q(sign*(m+1)*sr, 3),
                  "linear correction sign", m, sign, coeff[:2])
            if m > 1:
                check(right and left != integrated_moments(K, [-x for x in coeff],
                                                           cap+1, sign),
                      "wrong sign went undetected")
            trials += 1
            comparisons += len(coeff)
    print("Jacobi/Riccati and Volterra: %d signed flows, %d Volterra comparisons "
          "(m=1..4); trace and product-order controls detected" % (trials, comparisons))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def mv(A, x):
    return [dot(row, x) for row in A]


def mm(A, B):
    trans = list(zip(*B))
    return [[dot(row, col) for col in trans] for row in A]


def trace(A):
    return sum(row[i] for i, row in enumerate(A))


def unit(n, seed):
    # Rational stereographic chart, not a basis-vector sample.
    a = [Q((i+1)*seed-2, 7+i) for i in range(n-1)]
    r = dot(a, a)
    return [2*x/(1+r) for x in a] + [(1-r)/(1+r)]


def proj(z):
    return mat(len(z), lambda i, j: int(i == j)-z[i]*z[j])


def flux_control():
    components = 0
    for n in range(2, 9):
        m = n-1
        for seed in (-2, 1, 4):
            z = unit(n, seed)
            xi = unit(n, seed+1)
            P, U = proj(z), proj(xi)
            check(dot(z, z) == dot(xi, xi) == 1, "unit directions")
            C = mat(n, lambda i, j: Q((i+2)*(j+2)+seed*int(i == j), 5))
            A = mm(mm(P, C), P)
            h = trace(A)
            S = mat(n, lambda i, j: A[i][j]-h*P[i][j]/m)
            check(trace(S) == 0 and not any(mv(A, z)), "jet", n)
            if m == 1:
                check(not any(any(row) for row in S), "planar shear")
            # g(z) = |z dot xi|^2 + z dot d. Compute the derivative of
            # its spherical gradient explicitly in each base direction.
            d = [Q(i+1, 11) for i in range(n)]
            c = dot(z, xi)
            grad = [2*c*x+y for x, y in zip(xi, d)]
            tang = mv(P, grad)
            dz = list(zip(*A))
            dtang = []
            for e in dz:
                dgrad = [2*dot(e, xi)*x for x in xi]
                beta = dot(e, grad)+dot(z, dgrad)
                dtang.append([v-beta*x-dot(z, grad)*w for v, x, w in zip(dgrad, z, e)])
            for i in range(n):
                div = dot(grad, dz[i]) - sum(
                    dtang[j][i]*z[j]+tang[i]*A[j][j] for j in range(n))/m
                check(div == dot(S[i], tang), "flux residual", n, seed, i)
                components += 1
            # Identity (22) with the scalar H' divided out.
            delta = Q(1, 13)
            a = mv(U, [x/delta for x in mv(P, xi)])
            check(a == [-c*x/delta for x in mv(U, z)], "angular projection", n)
    print("Entropy flux and equator projection: %d components (n=2..8)" % components)


def models_control():
    cases = 0
    for m in range(1, 9):
        p = m+2
        for j in range(1, m+1):
            # Interpolation of rho^(-j) W^((j+2)/2) in section 2.
            theta = Q(j, m)
            check(m*theta == j and Q(p, 2)*theta+1-theta == Q(j+2, 2),
                  "order weights", m, j)
        for a, b in ((Q(1), Q(0)), (Q(3, 5), Q(4, 5)), (Q(5, 13), Q(12, 13))):
            check(a*a+b*b == 1, "tilt")
            for r in (Q(1, 8), Q(1, 25), Q(1, 57), Q(1, 128)):
                # Differential of (sigma,r)=(s+b*l,a*l), height bs+l.
                check(b*b+a*a == 1 and b*(2+b*r)+a*(a*r) == 2*b+r,
                      "height conversion")
                for c, k in ((0, 0), (1, 2), (3, -1), (-2, 1)):
                    f, fp = r*(1+c*r*r), 1+3*c*r*r
                    h, hp = 1+k*r*r, 2*k*r
                    w2 = 1-b*b/(h*h)
                    check(w2 > 0 and h > 0 and f > 0, "warped model domain")
                    # Avoid sqrt(w2). Entries are represented by w*H_rr,
                    # H_rs, H_ss/w in the orthonormal frame.
                    rrw, rs, ssw = b*b*hp/h**3, -b*hp/h**2, hp/h
                    check(rrw+rs*b/h == 0 and rs+ssw*b/h == 0, "Hessian null")
                    check(rrw*ssw-rs*rs == 0, "block rank")
                    block2 = rrw**2/w2 + 2*rs**2 + w2*ssw**2
                    check(block2 == (hp/h)**2/w2, "warped Hessian")
                    norm2 = block2 + (m-1)*w2*(fp/f)**2
                    # Exact residual after removing the 1/r^2 singularity.
                    residual = ((w2-a*a)/r**2 +
                                w2*4*c*(1+2*c*r*r)/(1+c*r*r)**2)
                    check(norm2 - (m-1)*a*a/r**2 == block2 + (m-1)*residual,
                          "singular coefficient", m, c, k)
                    check((w2-a*a)/r**2 == b*b*k*(2+k*r*r)/h**2,
                          "bounded remainder")
                    cases += 1
        for radius in (Q(1, 3), Q(1, 11), Q(1, 64)):
            # Flat tube (a=1), normalize by |I|*omega_m. At T with
            # T^2=(m-1)/radius^2 the distribution is radius^m.
            if m > 1:
                T2 = Q(m-1)/radius**2
                check(T2**m*(radius**m)**2 == (m-1)**m, "tube distribution")
                # Integral of sqrt(m-1)/r over the upper tail.
                tail2 = Q(m*m, m-1)*radius**(2*m-2)
                check(T2**(m-1)*tail2 == m*m*(m-1)**(m-2), "tail test")
            point_dimension = m+1
            check(Q(point_dimension, point_dimension+p-1) == Q(1, 2),
                  "averaged point moment")
    print("Curved and flat models: %d rational Hessian cases; scaling and tails OK" %
          cases)


def main():
    exterior_control()
    volterra_control()
    flux_control()
    models_control()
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
    print("Rational series enclosures for (39), widths below 1e-7.")
    print(f"  Point coefficient ~ {point:.6f}, line coefficient for a=1 ~ {line:.6f}.")
    print("PASS. No input files or external packages. Analytic implications require the proof.")


if __name__ == "__main__":
    main()

