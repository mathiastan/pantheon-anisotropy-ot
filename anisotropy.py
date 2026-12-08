"""Wasserstein-based tests of Gaussianity and isotropy for Pantheon+SH0ES
Hubble residuals. Used by `anisotropy_wasserstein_tests.ipynb`."""
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import ot
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table
from joblib import Parallel, delayed
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import gammaln
from scipy.stats import norm, t

# Data

RELEASE_URL = ("https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/"
               "main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/")
FILES = {"table": "Pantheon+SH0ES.dat", "cov": "Pantheon+SH0ES_STAT+SYS.cov"}


def fetch_pantheon(data_dir="data"):
    """Download the public Pantheon+SH0ES distances and STAT+SYS covariance (~33 MB)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = data_dir / name
        if not path.exists():
            print(f"Downloading {name} ...")
            urlretrieve(RELEASE_URL + name.replace("+", "%2B"), path)
    return data_dir


class Residuals:
    """Hubble residuals of the cleaned Pantheon+SH0ES sample.

    Keeps non-calibrator SNe with z_HD > zmin, computes r = mu - mu_LCDM(z),
    removes the GLS offset and stores sky unit vectors and the Cholesky factor
    of the STAT+SYS covariance."""

    def __init__(self, data_dir="data", H0=72.2, Om0=0.31, zmin=0.01):
        data_dir = Path(data_dir)
        tab = Table.read(data_dir / FILES["table"], format="ascii")
        z = np.asarray(tab["zHD"], float)
        mu = np.asarray(tab["MU_SH0ES"], float)
        n_all = len(mu)
        C = np.loadtxt(data_dir / FILES["cov"], skiprows=1).reshape(n_all, n_all)
        C = 0.5 * (C + C.T)

        keep = (np.asarray(tab["IS_CALIBRATOR"], int) == 0) & (z > zmin)
        self.n_all = n_all
        self.z, self.mu = z[keep], mu[keep]
        self.C = C[np.ix_(keep, keep)]
        self.L = cholesky(self.C, lower=True)
        self.n = len(self.z)
        self._Cinv1 = cho_solve((self.L, True), np.ones(self.n))

        self.cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
        self.r = self.mu - self.cosmo.distmod(self.z).value   # raw residuals
        self.q = self.gls_center(self.r)                      # GLS-centred residuals
        self.w = self.whiten(self.q)                          # decorrelated residuals

        ra = np.deg2rad(np.asarray(tab["RA"], float)[keep])
        dec = np.deg2rad(np.asarray(tab["DEC"], float)[keep])
        self.ra_deg, self.dec_deg = np.rad2deg(ra), np.rad2deg(dec)
        self.vecs = np.column_stack((np.cos(dec) * np.cos(ra),
                                     np.cos(dec) * np.sin(ra),
                                     np.sin(dec)))
        self.sigma = np.sqrt(np.diag(self.C))

    def gls_center(self, x):
        """Remove the GLS-weighted mean  (1^T C^-1 x) / (1^T C^-1 1)."""
        return x - cho_solve((self.L, True), x).sum() / self._Cinv1.sum()

    def whiten(self, x):
        """Decorrelate: L^{-1} x, with C = L L^T (centred to zero mean)."""
        e = solve_triangular(self.L, x, lower=True)
        return e - e.mean()

    def draw_null(self, rng, noise="gauss", nu=None):
        """One mock residual vector: L @ e, e ~ N(0, I) or unit-variance Student-t."""
        if noise == "gauss":
            e = rng.standard_normal(self.n)
        else:
            e = rng.standard_t(nu, self.n) * np.sqrt((nu - 2) / nu)
        return self.L @ e


def unit_vector(ra_deg, dec_deg):
    ra, dec = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


# 1D tests: W2 distance to the Normal / Student-t location-scale families

def _normal_weights(n):
    # int_{(i-1)/n}^{i/n} Phi^{-1}(s) ds = phi(Phi^{-1}((i-1)/n)) - phi(Phi^{-1}(i/n))
    u = norm.ppf(np.linspace(0, 1, n + 1))
    return norm.pdf(u[:-1]) - norm.pdf(u[1:])


def _student_weights(n, nu):
    # int u f_nu(u) du = -nu/(nu-1) C_nu (1+u^2/nu)^{-(nu-1)/2}
    u = t.ppf(np.linspace(0, 1, n + 1), df=nu)
    log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi)
    with np.errstate(over="ignore"):
        g = np.where(np.isfinite(u), (1 + u**2 / nu) ** (-(nu - 1) / 2), 0.0)
    return nu / (nu - 1) * np.exp(log_c) * (g[:-1] - g[1:])


def R_normal(x):
    """R_n = W2^2(P_n, Normal family) / S_n^2  (del Barrio et al. 1999)."""
    x = np.asarray(x) - np.mean(x)
    return 1 - np.dot(np.sort(x), _normal_weights(len(x))) ** 2 / np.mean(x**2)


def R_student(x, nu):
    """R_n = W2^2(P_n, Student-t(nu) location-scale family) / S_n^2."""
    x = np.asarray(x) - np.mean(x)
    I = np.dot(np.sort(x), _student_weights(len(x), nu))
    return 1 - (nu - 2) / nu * I**2 / np.mean(x**2)


def mc_pvalue(obs, sims):
    """One-sided Monte Carlo p-value, (1 + #{sim >= obs}) / (1 + N_sim)."""
    sims = np.asarray(sims)
    return (1 + np.count_nonzero(sims >= obs)) / (1 + len(sims))


# Spatial test: W2 on the sphere between positive and negative residuals

def geodesic_cost(a, b):
    return np.arccos(np.clip(a @ b.T, -1.0, 1.0)) ** 2


def W2_atomic(x, vecs):
    """T = W2 between nu+ = sum q_i^+ delta_{n_i} and nu- = sum q_i^- delta_{n_i}."""
    pos, neg = x > 0, x < 0
    a, b = x[pos], -x[neg]
    return np.sqrt(ot.emd2(a / a.sum(), b / b.sum(), geodesic_cost(vecs[pos], vecs[neg])))


class SmoothW2:
    """Same statistic after von Mises-Fisher smoothing on a HEALPix grid."""

    def __init__(self, vecs, nside=8, kappa=50.0):
        import healpy as hp
        self.nside, self.kappa = nside, kappa
        self.grid = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T
        self.cost = geodesic_cost(self.grid, self.grid)
        # vMF kernel; its normalisation kappa/(4 pi sinh kappa) cancels after normalising
        self.K = np.exp(kappa * (self.grid @ vecs.T - 1.0))

    def densities(self, x):
        a = self.K[:, x > 0] @ x[x > 0]
        b = self.K[:, x < 0] @ (-x[x < 0])
        return a / a.sum(), b / b.sum()

    def __call__(self, x):
        a, b = self.densities(x)
        return np.sqrt(ot.emd2(a, b, self.cost))


# Monte Carlo helpers (parallel, reproducible)

def _chunk(fn, n, seed):
    rng = np.random.default_rng(seed)
    return [fn(rng) for _ in range(n)]


def simulate(fn, n_sim, seed, n_jobs=-1, n_chunks=8):
    """Run fn(rng) n_sim times in parallel with independent, seeded streams."""
    seeds = np.random.SeedSequence(seed).spawn(n_chunks)
    sizes = [len(c) for c in np.array_split(np.arange(n_sim), n_chunks)]
    out = Parallel(n_jobs=n_jobs)(delayed(_chunk)(fn, k, s) for k, s in zip(sizes, seeds))
    return np.array([v for chunk in out for v in chunk])
