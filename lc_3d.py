"""Lemaitre-Chaboche elastoplasticity in 3D, with its consistent tangent.

Reference model for the RNO surrogate: it generates the training data and is
the baseline the surrogate is compared against. Two Armstrong-Frederick
backstresses and Voce isotropic hardening, with constants for 316H stainless
steel at 550 °C.

Voigt order is [11, 22, 33, 12, 13, 23]. Stress and backstress hold tensor
shear components; strain holds engineering shear (gamma_12 = 2 eps_12), as in
Abaqus.

The return map is fully implicit. Armstrong-Frederick recovery divides each
backstress by d_k = 1 + gamma_k * dlam, which turns the flow direction away
from the trial direction, so a radial return would leave the updated state off
the yield surface. The direction is taken instead from

    xi_hat(dlam) = s_tr - sum_k chi_k_n / d_k,    N = xi_hat / mises(xi_hat),

which keeps the update a scalar equation in dlam:

    G(dlam) = mises(xi_hat) - (3 mu + sum_k C_k / d_k) dlam - (sigma_y + R) = 0.

The consistent tangent of this scheme is not symmetric. Abaqus/Standard uses it
as returned only if the material is declared with UNSYMM.
"""

import numpy as np


def ddot_voigt(a, b):
    """a:b for Voigt vectors holding tensor shear components."""
    normal = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    shear = a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
    return float(normal + 2.0 * shear)


def mises_stress(xi):
    """Von Mises stress of a deviatoric Voigt vector with tensor shear components."""
    normal = xi[0] ** 2 + xi[1] ** 2 + xi[2] ** 2
    shear = xi[3] ** 2 + xi[4] ** 2 + xi[5] ** 2
    return np.sqrt(1.5 * (normal + 2.0 * shear))


class LemaitreChaboche3D:
    """Lemaitre-Chaboche model for 316H stainless steel at 550 °C, in MPa.

    Backstress k has modulus Ck[k] and recovery rate gk[k]; isotropic hardening
    saturates at Q with rate b.
    """

    def __init__(self, nu=0.3):
        self.E = 158_000.0
        self.nu = nu
        self.mu = self.E / (2 * (1 + nu))
        self.K = self.E / (3 * (1 - 2 * nu))
        self.sigma_y = 98.8
        self.Ck = np.array([64341.0, 5227.0])
        self.gk = np.array([1410.85, 47.19])
        self.Q = 142.7
        self.b = 6.9

        lam = self.E * nu / ((1 + nu) * (1 - 2 * nu))
        self.C_el = np.zeros((6, 6))
        self.C_el[:3, :3] = lam
        self.C_el[[0, 1, 2], [0, 1, 2]] = lam + 2 * self.mu
        self.C_el[[3, 4, 5], [3, 4, 5]] = self.mu

        # 2 mu I_dev in engineering Voigt
        self._C_dev = np.zeros((6, 6))
        self._C_dev[:3, :3] = 2 * self.mu * (np.eye(3) - np.ones((3, 3)) / 3.0)
        self._C_dev[[3, 4, 5], [3, 4, 5]] = self.mu

        self._delta = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

    def _plastic_residual(self, s_tr, chi1_n, chi2_n, R_n, d_lambda):
        """Evaluate the return map at a trial d_lambda.

        Returns G, -dG/d(d_lambda), q = mises(xi_hat), N, z = d(xi_hat)/d(d_lambda)
        and R.
        """
        d1 = 1.0 + self.gk[0] * d_lambda
        d2 = 1.0 + self.gk[1] * d_lambda
        dR = 1.0 + self.b * d_lambda

        xi_hat = s_tr - chi1_n / d1 - chi2_n / d2
        q = mises_stress(xi_hat)
        N = xi_hat / q

        A = 3 * self.mu + self.Ck[0] / d1 + self.Ck[1] / d2
        R_curr = (R_n + self.b * self.Q * d_lambda) / dR
        res = q - A * d_lambda - (self.sigma_y + R_curr)

        z = chi1_n * (self.gk[0] / d1**2) + chi2_n * (self.gk[1] / d2**2)
        K_bar = (
            3 * self.mu
            + self.Ck[0] / d1**2
            + self.Ck[1] / d2**2
            + self.b * (self.Q - R_n) / dR**2
        )
        K_eff = K_bar - 1.5 * ddot_voigt(N, z)

        return res, K_eff, q, N, z, R_curr

    def step(self, sigma_n, chi1_n, chi2_n, R_n, p_n, d_eps, tol=1e-8, max_iter=1000):
        """Advance the state over one strain increment d_eps.

        Returns sigma, chi1, chi2, R, p, the consistent tangent and whether the
        increment was plastic.
        """
        sigma_tr = sigma_n + self.C_el @ d_eps
        hyd = (sigma_tr[0] + sigma_tr[1] + sigma_tr[2]) / 3.0
        s_tr = sigma_tr - hyd * self._delta
        xi_tr = s_tr - (chi1_n + chi2_n)
        f_tr = mises_stress(xi_tr) - (self.sigma_y + R_n)

        if f_tr <= tol:
            return (
                sigma_tr,
                chi1_n.copy(),
                chi2_n.copy(),
                R_n,
                p_n,
                self.C_el.copy(),
                False,
            )

        # Safeguarded Newton on G(d_lambda). G(0) = f_tr > 0, so lo (where G > 0)
        # starts at 0 and hi is the smallest d_lambda found with G < 0. A Newton
        # step that leaves (lo, hi) is replaced by bisection, or by doubling
        # while no hi is known.
        d_lambda = f_tr / (3 * self.mu + self.Ck[0] + self.Ck[1])
        lo, hi = 0.0, np.inf
        for _ in range(max_iter):
            res, K_eff, *_ = self._plastic_residual(s_tr, chi1_n, chi2_n, R_n, d_lambda)
            if abs(res) < tol:
                break
            if res > 0.0:
                lo = max(lo, d_lambda)
            else:
                hi = min(hi, d_lambda)
            if K_eff > 0.0:
                cand = d_lambda + res / K_eff
            else:
                cand = np.inf if res > 0.0 else 0.5 * (lo + d_lambda)
            if not np.isfinite(cand) or not (lo < cand < hi):
                cand = (
                    0.5 * (lo + hi) if np.isfinite(hi) else 2.0 * max(d_lambda, 1e-16)
                )
            d_lambda = max(cand, 0.0)

        # Re-evaluate at the final d_lambda so that state, tangent and residual
        # agree even if max_iter was reached.
        _, K_eff, q, N, z, R_new = self._plastic_residual(
            s_tr, chi1_n, chi2_n, R_n, d_lambda
        )

        d1 = 1.0 + self.gk[0] * d_lambda
        d2 = 1.0 + self.gk[1] * d_lambda
        chi1_new = (chi1_n + self.Ck[0] * d_lambda * N) / d1
        chi2_new = (chi2_n + self.Ck[1] * d_lambda * N) / d2
        p_new = p_n + d_lambda
        sigma_new = sigma_tr - 3 * self.mu * d_lambda * N

        # Consistent tangent: derivative of sigma_new with N depending on
        # d_lambda through xi_hat. The z_hat term makes it non-symmetric.
        theta = 1.0 - 3 * self.mu * d_lambda / q
        beta = d_lambda / q - 1.0 / K_eff
        z_hat = z - 1.5 * ddot_voigt(N, z) * N
        C_ep = (
            self.K * np.outer(self._delta, self._delta)
            + theta * self._C_dev
            + 9 * self.mu**2 * beta * np.outer(N, N)
            - (9 * self.mu**2 * d_lambda / (q * K_eff)) * np.outer(z_hat, N)
        )

        return sigma_new, chi1_new, chi2_new, R_new, p_new, C_ep, True

    def solve_trajectory(self, eps_history):
        """Integrate a strain path of shape (n, 6) from the virgin state.

        Returns the stress (n, 6), the tangent (n, 6, 6) and a dict of state
        histories with keys p, R, chi1, chi2, chi_total and plastic.
        """
        n = len(eps_history)
        sigma_h = np.zeros((n, 6))
        tang_h = np.zeros((n, 6, 6))
        p_h = np.zeros(n)
        R_h = np.zeros(n)
        chi1_h = np.zeros((n, 6))
        chi2_h = np.zeros((n, 6))
        plastic_h = np.zeros(n, dtype=bool)
        tang_h[0] = self.C_el

        sigma = np.zeros(6)
        chi1 = np.zeros(6)
        chi2 = np.zeros(6)
        R = p = 0.0
        for i in range(1, n):
            d_eps = eps_history[i] - eps_history[i - 1]
            sigma, chi1, chi2, R, p, C_ep, plastic = self.step(
                sigma, chi1, chi2, R, p, d_eps
            )
            sigma_h[i] = sigma
            chi1_h[i] = chi1
            chi2_h[i] = chi2
            R_h[i] = R
            p_h[i] = p
            tang_h[i] = C_ep
            plastic_h[i] = plastic

        states = {
            "p": p_h,
            "R": R_h,
            "chi1": chi1_h,
            "chi2": chi2_h,
            "chi_total": chi1_h + chi2_h,
            "plastic": plastic_h,
        }
        return sigma_h, tang_h, states
