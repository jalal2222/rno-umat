"""Strain trajectories for training the RNO, with the LC response along them.

Each trajectory is a random walk in strain space, generated as in Heidenreich
et al. (2024): waypoints drawn uniformly inside a ball of radius eps_max are
joined in sequence from the origin by straight segments and resampled by arc
length. The number of segments is drawn per trajectory, so the number of load
reversals varies from path to path rather than being prescribed. A Gaussian
filter rounds the segment vertices.

There are four control modes (MODE_SPECS). In the bulk mode all six strain
components are driven. In the three free-surface modes one or two components
are driven and the stress in every other component is held at zero, which is
the state at a traction-free surface such as a notch root.

Strain is in engineering Voigt order [e11, e22, e33, g12, g13, g23] with
g = 2 eps, as in Abaqus.

Heidenreich, J. N., Bonatti, C. and Mohr, D. (2024). Transfer learning of
recurrent neural network-based plasticity models. International Journal for
Numerical Methods in Engineering, 125(1), e7357.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

NORMALS = [0, 1, 2]
SHEARS = [3, 4, 5]

# n_nor, n_shr: number of normal and shear strain components driven by the
#   walk, chosen at random for each trajectory.
# free_surface: hold the stress in all other components at zero.
# iso_cap: cap the volumetric strain.
MODE_SPECS = {
    "bulk": {"n_nor": 3, "n_shr": 3, "free_surface": False, "iso_cap": True},
    "uniaxial": {"n_nor": 1, "n_shr": 0, "free_surface": True, "iso_cap": False},
    "biaxial": {"n_nor": 2, "n_shr": 0, "free_surface": True, "iso_cap": False},
    "surface_shear": {"n_nor": 1, "n_shr": 1, "free_surface": True, "iso_cap": False},
}


def _choose_components(spec, rng):
    """Draw the driven components; return them and the stress-free ones."""
    driven = []
    for comps, n in ((NORMALS, spec["n_nor"]), (SHEARS, spec["n_shr"])):
        if n > 0:
            driven += sorted(rng.choice(comps, size=n, replace=False).tolist())
    free = [c for c in range(6) if c not in driven] if spec["free_surface"] else []
    return driven, free


class PhysicalTrajectoryGenerator:
    """Random-walk strain paths and the response of an LC model along them.

    Parameters
    ----------
    lc_model : model with step() and C_el, e.g. lc_3d.LemaitreChaboche3D
    seg_range : inclusive (min, max) number of straight segments per path
    poisson_tol : tolerance on the free stress components, in MPa
    poisson_max_iter : Newton iterations allowed in the free-surface solve
    smooth_sigma : bandwidth of the Gaussian filter, in increments; 0 keeps the
        segment vertices sharp
    noise_frac : amplitude of superposed noise, as a fraction of eps_max
    vol_limit : cap on the volumetric strain in the bulk mode
    """

    def __init__(
        self,
        lc_model,
        seg_range=(3, 8),
        poisson_tol=1e-4,
        poisson_max_iter=20,
        smooth_sigma=1.0,
        noise_frac=0.0,
        vol_limit=0.003,
    ):
        if seg_range[0] < 1 or seg_range[1] < seg_range[0]:
            raise ValueError(f"seg_range must satisfy 1 <= min <= max, got {seg_range}")
        self.lc = lc_model
        self.seg_range = (int(seg_range[0]), int(seg_range[1]))
        self.tol = poisson_tol
        self.max_iter = poisson_max_iter
        self.smooth_sigma = smooth_sigma
        self.noise_frac = noise_frac
        self.vol_limit = vol_limit

    def generate(self, mode, n_steps=100, eps_max=0.02, seed=None):
        """Generate one trajectory. The seed fixes everything about it.

        Returns the strain (n_steps, 6), the stress (n_steps, 6) in MPa, the
        normalised time (n_steps,) on [0, 1] and the LC tangent
        (n_steps, 6, 6) in MPa.
        """
        if n_steps < 2:
            raise ValueError(f"n_steps must be >= 2, got {n_steps}")
        rng = np.random.default_rng(seed)
        spec = MODE_SPECS[mode]
        driven, free = _choose_components(spec, rng)
        path = self._driven_path(rng, driven, n_steps, eps_max, spec["iso_cap"])

        d_path = np.zeros_like(path)
        d_path[1:] = np.diff(path, axis=0)
        eps, sig, tang = self._integrate(driven, free, d_path)
        return eps, sig, np.linspace(0.0, 1.0, n_steps), tang

    def _driven_path(self, rng, driven, n_steps, eps_max, iso_cap):
        """Random walk in the driven components, shape (n_steps, len(driven))."""
        n_drv = len(driven)
        n_seg = int(rng.integers(self.seg_range[0], self.seg_range[1] + 1))

        waypoints = np.zeros((n_seg + 1, n_drv))
        for k in range(1, n_seg + 1):
            v = rng.normal(size=n_drv)
            # radius ~ u^(1/n) makes the waypoints uniform by volume in the ball
            r = eps_max * rng.uniform() ** (1.0 / n_drv)
            waypoints[k] = v / np.linalg.norm(v) * r

        seg_len = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        s = np.linspace(0.0, arc[-1], n_steps)
        path = np.empty((n_steps, n_drv))
        for c in range(n_drv):
            path[:, c] = np.interp(s, arc, waypoints[:, c])

        if self.noise_frac > 0.0:
            noise = rng.normal(scale=self.noise_frac * eps_max, size=(n_steps, n_drv))
            noise[0] = 0.0
            path = path + noise

        if self.smooth_sigma > 0.0:
            path = gaussian_filter1d(
                path, sigma=self.smooth_sigma, axis=0, mode="nearest"
            )
        # the filter moves the first point off the origin
        path = path - path[0]

        # Plastic flow is isochoric, so volumetric strain beyond the cap would
        # only build hydrostatic stress elastically.
        normal_cols = [i for i, c in enumerate(driven) if c in NORMALS]
        if iso_cap and len(normal_cols) >= 2:
            vol = path[:, normal_cols].sum(axis=1)
            over = np.abs(vol) > self.vol_limit
            excess = vol[over] - np.sign(vol[over]) * self.vol_limit
            path[np.ix_(over, normal_cols)] -= (excess / len(normal_cols))[:, None]

        # noise, re-centring and the cap can take the path past eps_max
        peak = float(np.sqrt((path**2).sum(axis=1)).max())
        if peak > eps_max:
            path = path * (eps_max / peak)
        return path

    def _integrate(self, driven, free, d_path):
        n_steps = len(d_path)
        eps = np.zeros((n_steps, 6))
        sig = np.zeros((n_steps, 6))
        tang = np.zeros((n_steps, 6, 6))
        tang[0] = self.lc.C_el

        sigma, chi1, chi2 = np.zeros(6), np.zeros(6), np.zeros(6)
        R = p = 0.0
        for i in range(1, n_steps):
            d_eps = np.zeros(6)
            d_eps[driven] = d_path[i]
            if free:
                d_eps, sigma, chi1, chi2, R, p, C_ep = self._free_surface_step(
                    sigma, chi1, chi2, R, p, d_eps, free
                )
            else:
                sigma, chi1, chi2, R, p, C_ep, _ = self.lc.step(
                    sigma, chi1, chi2, R, p, d_eps
                )
            eps[i] = eps[i - 1] + d_eps
            sig[i] = sigma
            tang[i] = C_ep
        return eps, sig, tang

    def _free_surface_step(self, sigma_n, chi1_n, chi2_n, R_n, p_n, d_eps, free):
        """One increment with the free strains chosen so that sigma[free] = 0."""
        driven = [c for c in range(6) if c not in free]
        C = self.lc.C_el
        # elastic estimate of the free strains, then Newton on sigma[free]
        d_free = np.linalg.solve(
            C[np.ix_(free, free)],
            -(sigma_n[free] + C[np.ix_(free, driven)] @ d_eps[driven]),
        )
        d_eps = d_eps.copy()
        for _ in range(self.max_iter):
            d_eps[free] = d_free
            sigma, chi1, chi2, R, p, C_ep, _ = self.lc.step(
                sigma_n, chi1_n, chi2_n, R_n, p_n, d_eps
            )
            r = sigma[free]
            if np.linalg.norm(r) < self.tol:
                break
            J = C_ep[np.ix_(free, free)]
            try:
                d_free -= np.linalg.solve(J, r)
            except np.linalg.LinAlgError:
                # singular tangent block: take a diagonal step instead
                d_free -= r / np.maximum(np.diag(J), 1.0)
        return d_eps, sigma, chi1, chi2, R, p, C_ep
