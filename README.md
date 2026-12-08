# Testing the isotropy of the Universe with optimal transport

Statistical tests built on **Wasserstein distances** applied to the Hubble residuals of the
1,580 type Ia supernovae of [Pantheon+SH0ES](https://github.com/PantheonPlusSH0ES/DataRelease).

**Question:** do supernovae that are brighter or fainter than the cosmological model predicts
sit in different parts of the sky? If the Universe is isotropic, they should not.

<p align="center"><img src="figures/fig4_smoothed_maps.png" width="85%"></p>

## Method in one paragraph

Residuals $q_i = \mu_i - \mu_{\Lambda\mathrm{CDM}}(z_i)$ are computed with the full STAT+SYS
covariance $C$. Positive and negative residuals define two probability measures on the sphere,
and the test statistic is the **$W_2$ optimal transport distance between them** (geodesic cost,
solved exactly with [POT](https://pythonot.github.io/), also in a von Mises–Fisher-smoothed version
on a HEALPix grid). Its null distribution is simulated from $\mathcal N(0, C)$ or from
Student-t noise **at fixed sky positions**, so the uneven survey footprint cannot fake a signal.
A 1D Wasserstein goodness-of-fit test (del Barrio et al., 1999) is used first to choose the noise model.

## Results

| Test | Result |
|---|---|
| Isotropy, $W_2$ between positive and negative residuals (4 variants) | **no anisotropy detected**, p ≈ 0.58–0.68 |
| Power against a dipole aligned with the CMB dipole | ≈ 80% at A = 0.03 mag, ≈ 100% at A = 0.05 mag |
| Gaussianity of the pooled residuals | compatible once heteroscedastic errors are accounted for (p = 0.25) |
| Gaussianity of the whitened residuals | rejected (p < 1e-4); Student-t with ν ≈ 8 fits (bootstrap p = 0.64) |

<p align="center"><img src="figures/fig6_power.png" width="60%"></p>

Note on the normality test: tested against i.i.d. Gaussian draws, the pooled residuals seem
heavy-tailed (p < 1e-4). This comes from the per-supernova uncertainties, which vary by a factor
of six. With the right null, $\mathcal N(0, C)$, the residuals are compatible with Gaussian errors.

## Repository

```
anisotropy_wasserstein_tests.ipynb   main notebook: explanations, plots, all results
anisotropy.py                        test statistics and Monte Carlo helpers
report/report.tex, biblio.bib        write-up of the method and results (LaTeX)
figures/                             figures produced by the notebook
data/                                Pantheon+SH0ES files, downloaded on first run (not versioned)
```

## Run it

```bash
pip install -r requirements.txt
jupyter lab anisotropy_wasserstein_tests.ipynb
```

The notebook downloads the public data (~33 MB) on first run. All simulations are seeded; a full
run takes about 10 minutes on 4 cores. To build the report: `cd report && latexmk -pdf report.tex`.

## References

- Scolnic et al. (2022), Brout et al. (2022): the Pantheon+ data set and analysis, ApJ 938.
- del Barrio, Cuesta-Albertos, Matrán & Rodríguez-Rodríguez (1999), *Tests of goodness of fit based on the L2-Wasserstein distance*, Ann. Statist. 27(4).
- Flamary et al. (2021), *POT: Python Optimal Transport*, JMLR 22.
