#!/usr/bin/env python3
"""Numerical consistency checks for the linear spin-wave theory of Section 5.

What is tested
--------------
Part 1 (finite cluster).  A random cluster of N spins (S0 = 1/2) with anisotropic bilinear
couplings and a random field is minimized to a stationary state.  Then
  * the finite-difference Hessian of the classical energy equals S0^2 H  (Eq. 'harmonic');
  * the Jacobian of the torque equation equals S0 J H, and that of the Landau-Lifshitz equation
    equals S0/(1+a^2) (J - a) H  (linearization);
  * the roots of det[H - i (w/S0)(J + a)] are the eigenvalues of i M_alpha  (dispersion relation);
  * the Cholesky reduction reproduces the eigenvalues, with Z positive and Z negative ones;
  * the damped reduction  L^+ M_alpha L^-+ = c [K_h - i a L^+ L]  reproduces them;
  * the first-order decay rates agree with the exact ones to O(alpha^2).
Part 2 (two-class Bloch model).  A random translation-invariant model with two classes and
2x2 transverse blocks is built in Fourier space.  Then
  * H(k) is Hermitian and H(-k) = H(k)^*;
  * H(k+G) = U_G^+ H(k) U_G  (and the opposite orientation fails);
  * spec M(-k) = -spec M(k)  (mirror partners);
  * the mode vectors phi = sqrt(2 w/S0) xi satisfy the normalization
        phi_n^+ (iJ) phi_m = 2 delta_nm,   phi_n(k)^+ (iJ) phi_m(-k)^* = 0,
    and the stiffness form  phi_n^+ H phi_m = (2 w_n/S0) delta_nm.

What is NOT tested: the Ewald dipolar sums, the actual Er2O3 parameters, or the er2o3_magnon package.  See docs/STATUS.md.

Usage:  python verification/check_lswt.py        (exit code 0 if every check passes)
"""
import sys
import numpy as np
from scipy.optimize import minimize

S0, HBAR = 0.5, 1.0
J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
results = []


def record_bool(name, condition):
    results.append(bool(condition))
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}")


def record(name, err, tol):
    ok = bool(err < tol)
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<62s} error {err:9.2e}  (tol {tol:.0e})")


# ----------------------------------------------------------------------------- part 1
def cluster(seed=5, N=4):
    rng = np.random.default_rng(seed)
    K = {}
    for i in range(N):
        for j in range(i + 1, N):
            A = rng.normal(size=(3, 3)) * 0.3
            K[(i, j)], K[(j, i)] = A, A.T
    zeta = rng.normal(size=(N, 3)) * 1.5

    def energy(m):
        m = m.reshape(N, 3)
        e = sum(0.5 * S0**2 * m[i] @ A @ m[j] for (i, j), A in K.items())
        return e - S0 * np.sum(zeta * m)

    def field(S):  # effective field b = -dE/dS
        return np.array([zeta[j] - sum(K[(j, i)] @ S[i] for i in range(N) if i != j) for j in range(N)])

    unit = lambda v: v.reshape(N, 3) / np.linalg.norm(v.reshape(N, 3), axis=1)[:, None]
    best = None
    for _ in range(30):
        r = minimize(lambda v: energy(unit(v)), rng.normal(size=3 * N), method="BFGS", options={"gtol": 1e-13})
        if best is None or r.fun < best.fun:
            best = r
    s = unit(best.x)
    b = field(S0 * s)
    h = np.sum(s * b, axis=1)
    P = []
    for j in range(N):  # transverse frame (e1, e2, s) right-handed
        t = np.array([1.0, 0, 0]) if abs(s[j][0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = np.cross(t, s[j]); e1 /= np.linalg.norm(e1)
        P.append(np.stack([e1, np.cross(s[j], e1)], 1))
    H = np.zeros((2 * N, 2 * N))
    for i in range(N):
        for j in range(N):
            if i != j:
                H[2 * i:2 * i + 2, 2 * j:2 * j + 2] = P[i].T @ K[(i, j)] @ P[j]
        H[2 * i:2 * i + 2, 2 * i:2 * i + 2] += h[i] / S0 * np.eye(2)
    return dict(N=N, s=s, b=b, h=h, P=P, H=H, energy=energy, field=field)


def chart(c, xi):
    xi = xi.reshape(c["N"], 2)
    return np.array([c["s"][j] * np.sqrt(1 - xi[j] @ xi[j]) + c["P"][j] @ xi[j] for j in range(c["N"])])


def part1():
    print("Part 1: finite cluster, random anisotropic couplings (S0 = 1/2)")
    c = cluster(); N, H = c["N"], c["H"]; J = np.kron(np.eye(N), J2)
    record("stationarity  max|s x b|", np.abs(np.cross(c["s"], c["b"])).max(), 1e-6)
    record_bool("H is positive definite (min eigenvalue > 0)", np.linalg.eigvalsh(H).min() > 0)
    eps = 1e-4
    Hn = np.zeros_like(H)
    for a in range(2 * N):
        for d in range(2 * N):
            def f(da, dd):
                x = np.zeros(2 * N); x[a] += da; x[d] += dd
                return c["energy"](chart(c, x))
            Hn[a, d] = (f(eps, eps) - f(eps, -eps) - f(-eps, eps) + f(-eps, -eps)) / (4 * eps**2)
    record("Hessian of E in the chart  vs  S0^2 H", np.abs(Hn - S0**2 * H).max(), 1e-6)

    def xidot(xi, alpha):
        S = S0 * chart(c, xi); b = c["field"](S)
        Sd = (np.cross(S, b) - alpha / S0 * np.cross(S, np.cross(S, b))) / ((1 + alpha**2) * HBAR)
        return np.concatenate([c["P"][j].T @ Sd[j] / S0 for j in range(N)])

    def jac(alpha, e=1e-5):
        Jd = np.zeros((2 * N, 2 * N))
        for a in range(2 * N):
            d = np.zeros(2 * N); d[a] = e
            Jd[:, a] = (xidot(d, alpha) - xidot(-d, alpha)) / (2 * e)
        return Jd

    record("Jacobian of torque eq. (alpha=0)  vs  S0 J H", np.abs(jac(0.0) - S0 * J @ H).max(), 1e-8)
    alpha = 0.2
    Ma = S0 / (1 + alpha**2) * (J - alpha * np.eye(2 * N)) @ H
    record("Jacobian of Landau-Lifshitz eq. (alpha=0.2)  vs  S0/(1+a^2)(J-a)H", np.abs(jac(alpha) - Ma).max(), 1e-8)
    lam = np.linalg.eigvals(1j * Ma)
    det = max(abs(np.linalg.det(H - 1j * (w / S0) * (J + alpha * np.eye(2 * N)))) for w in lam)
    record("dispersion relation: |det| at eigenvalues / |det H|", det / abs(np.linalg.det(H)), 1e-9)
    L = np.linalg.cholesky(H)
    Kh = L.conj().T @ (1j * J) @ L
    w0 = np.sort(np.linalg.eigvals(1j * S0 * J @ H).real)
    record("Cholesky: S0 eig(L^+ iJ L)  vs  eig(M)", np.abs(np.sort(S0 * np.linalg.eigvalsh(Kh)) - w0).max(), 1e-10)
    ev = np.linalg.eigvalsh(Kh)
    record_bool("Cholesky: number of positive/negative eigenvalues = Z/Z", ((ev > 0).sum(), (ev < 0).sum()) == (N, N))
    A = S0 / (1 + alpha**2) * (Kh - 1j * alpha * (L.conj().T @ L))
    ea, eb = np.sort_complex(np.linalg.eigvals(A)), np.sort_complex(np.linalg.eigvals(1j * Ma))
    record("damped Cholesky form  vs  eig(i M_alpha)", np.abs(ea - eb).max(), 1e-10)
    # first-order decay rates
    G_exact = np.sort(-eb.imag[eb.real > 0])
    w, V = np.linalg.eig(1j * S0 * J @ H)
    pos = np.argsort(w.real)[N:]
    G1 = np.sort([alpha * S0 * (V[:, k].conj() @ H @ H @ V[:, k]).real / (V[:, k].conj() @ H @ V[:, k]).real for k in pos])
    record("first-order decay rates, max relative error (O(alpha^2))", np.abs(G1 / G_exact - 1).max(), 0.10)


# ----------------------------------------------------------------------------- part 2
def bloch_model(seed=11, Z=2, Rmax=2, L=1.0):
    rng = np.random.default_rng(seed)
    rA = np.array([0.0, 0.37])[:Z]
    blk = {}
    for A in range(Z):
        for B in range(Z):
            for R in range(-Rmax, Rmax + 1):
                if A == B and R == 0:
                    continue
                if (A, B, R) in blk:
                    continue
                M = rng.normal(size=(2, 2)) * 0.15
                blk[(A, B, R)] = M
                blk[(B, A, -R)] = M.T            # real symmetric real-space matrix
    def Hk(k):
        out = np.zeros((2 * Z, 2 * Z), complex)
        for A in range(Z):
            out[2 * A:2 * A + 2, 2 * A:2 * A + 2] += 3.0 * np.eye(2)   # on-site term h/S0 (large: H > 0)
            for B in range(Z):
                for R in range(-Rmax, Rmax + 1):
                    if (A, B, R) in blk:
                        out[2 * A:2 * A + 2, 2 * B:2 * B + 2] += blk[(A, B, R)] * np.exp(1j * k * (R * L + rA[B] - rA[A]))
        return out
    return Hk, rA, Z, L


def modes(H, Z):
    J = np.kron(np.eye(Z), J2)
    L = np.linalg.cholesky(H)
    w, y = np.linalg.eigh(L.conj().T @ (1j * J) @ L)
    pos = np.argsort(w)[Z:]
    xi = np.linalg.solve(L.conj().T, y[:, pos])
    om = S0 * w[pos]
    return om, np.sqrt(2 * om / S0) * xi, J


def part2():
    print("Part 2: two-class Bloch model (Fourier space)")
    Hk, rA, Z, L = bloch_model()
    k = 0.37
    J = np.kron(np.eye(Z), J2)
    record("H(k) Hermitian", np.abs(Hk(k) - Hk(k).conj().T).max(), 1e-12)
    record("H(-k) = H(k)^*", np.abs(Hk(-k) - Hk(k).conj()).max(), 1e-12)
    record_bool("H(k) positive definite", np.linalg.eigvalsh(Hk(k)).min() > 0)
    G = 2 * np.pi / L
    U = np.diag(np.repeat(np.exp(1j * G * rA), 2))
    ok = np.abs(Hk(k + G) - U.conj().T @ Hk(k) @ U).max()
    wrong = np.abs(Hk(k + G) - U @ Hk(k) @ U.conj().T).max()
    record("H(k+G) = U_G^+ H(k) U_G", ok, 1e-12)
    print(f"         (opposite orientation U_G H U_G^+ differs by {wrong:.2f}: it is not the correct relation)")
    Mk = 1j * S0 * J @ Hk(k); Mm = 1j * S0 * J @ Hk(-k)
    ek, em = np.linalg.eigvals(Mk), np.linalg.eigvals(Mm)
    record("spec M(k) is real", np.abs(ek.imag).max(), 1e-10)
    record("mirror partners: spec M(-k) = - spec M(k)", np.abs(np.sort(em.real) + np.sort(ek.real)[::-1]).max(), 1e-10)
    kk = np.pi / L                                 # 2k is a reciprocal-lattice vector
    e1 = np.sort(np.linalg.eigvals(1j * S0 * J @ Hk(kk)).real)
    record("at 2k in the reciprocal lattice: omega(k) = omega(-k)", np.abs(e1 + e1[::-1]).max(), 1e-9)
    om, phi, _ = modes(Hk(k), Z)
    om_m, phi_m, _ = modes(Hk(-k), Z)
    iJ = 1j * J
    record("normalization  phi_n^+ (iJ) phi_m = 2 delta_nm", np.abs(phi.conj().T @ iJ @ phi - 2 * np.eye(Z)).max(), 1e-10)
    record("normalization  phi_n(k)^+ (iJ) phi_m(-k)^* = 0", np.abs(phi.conj().T @ iJ @ phi_m.conj()).max(), 1e-10)
    record("stiffness form  phi_n^+ H phi_m = (2 w_n/S0) delta_nm",
           np.abs(phi.conj().T @ Hk(k) @ phi - np.diag(2 * om / S0)).max(), 1e-10)
    record("phi_m(-k)^* is an eigenvector of M(k) with eigenvalue -w_m(-k)",
           np.abs(Mk @ phi_m.conj() + phi_m.conj() * om_m).max(), 1e-10)


if __name__ == "__main__":
    part1()
    print()
    part2()
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} checks passed")
    sys.exit(0 if n_ok == len(results) else 1)
