# Higher-Order Mode Systematic Bias Benchmark (`SXS:BBH:2499v3.0`)

Reproducible Bayesian parameter estimation (PE) study quantifying systematic parameter biases caused by omitting higher-order gravitational-wave modes (`(3,3)`, `(2,1)`, `(4,4)`, `(3,2)`) in a non-spinning, mass-ratio $q = 4$ binary black hole merger.

The benchmark pairs **numerical relativity (NR) injections** with both **linear Fisher / Cutler–Vallisneri (CV) forecasts** and **full nested-sampling Bayesian inference (`Bilby` + `dynesty`)**, verifying every frame convention through automated null-test gates.

---

## Key Results at a Glance

- **Higher-mode omission drives large, systematic bias at inclined orientations:** At $\iota = 60^\circ$ ($80^\circ$) and $\rho_{\mathrm{net}} = 30$, `(2,2)`-only templates (`IMRPhenomD`, `IMRPhenomXAS`) shift the recovered chirp mass down by **$-7.4$ to $-10.3\,M_\odot$** ($-3.0$ to $-4.4\sigma$), pull mass ratio $q = m_2/m_1$ down from `0.250` to **`0.171–0.183`** ($-2.4$ to $-3.4\sigma$), and drive effective aligned spin $\chi_{\mathrm{eff}}$ negative (**`-0.27` to `-0.41`**). Including higher modes (`IMRPhenomXHM`) removes the bias cleanly (`|z| <= 0.80` across every parameter).
- **Strong Bayesian evidence matches mismatch scaling:** Zero-noise log Bayes factors reach **`ln B(XHM / XAS) = +51.34 ± 0.32`** ($\iota = 60^\circ$) and **`+68.20 ± 0.34`** ($\iota = 80^\circ$), tracking the fixed-parameter mismatch ceiling $\rho_{\mathrm{net}}^2 \mathcal{M}$ (`64.4` and `88.0` nats) with biased parameter shifts absorbing **20.3%** and **22.5%** of the penalty. At face-on ($\iota = 0^\circ$), **`ln B(XHM / XAS) = -2.98 ± 0.32`** matches the expected isotropic inclination Occam penalty (`-2.48` from $\theta_{95}$ ratio).
- **Nonlinear prior release at high SNR ($\rho_{\mathrm{net}} = 80$):** Scaling SNR from `30` to `80` at $\iota = 60^\circ$ increases standardized bias ratios to **`z_Mc(80)/z_Mc(30) = 3.50`** and **`z_q(80)/z_q(30) = 3.36`** (exceeding linear `2.67`) as the sharper likelihood overcomes volumetric $p(d_L) \propto d_L^2$ and $\sin\theta_{JN}$ priors and aligns $d_L$ (`z = -2.98`) with the linear CV prediction (`-3.04`).
- **Zero prior clipping & verified wave-frame alignment:** Locking `POLARIZATION_SIGN = -1.0` (equivalent to $\psi \to \psi + \pi/2$) aligns SXS modes with `LALSimulation` at **`match = 0.998997`** inside Bilby's exact H1/L1 signal path at $\iota = 60^\circ$. All 11 runs finished with `clip_flags = none`.

---

## Experimental Setup

| Parameter | Value |
| :--- | :--- |
| **NR Injection** | `SXS:BBH:2499v3.0` (12 modes: `(2,±2), (2,±1), (3,±3), (3,±2), (4,±4), (4,±3)`) |
| **Total Mass / Chirp Mass** | $M_{\mathrm{tot}} = 110.00\,M_\odot$, $\mathcal{M}_c = 36.632\,M_\odot$ |
| **Mass Ratio** | $q_{\mathrm{SXS}} = m_1/m_2 = 4.00002$ ($q_{\mathrm{Bilby}} = m_2/m_1 = 0.25000$) |
| **Spins** | Non-spinning: $`\chi_{\mathrm{eff}} = +7.19 \times 10^{-6}`$ ($`\lvert \chi_{1,2} \rvert \sim 10^{-6}`$) |
| **Network / PSD / Band** | H1 + L1, aLIGO design PSD, `[25.0, 512.0] Hz`, `2048 Hz` sample rate, `8.0 s` segment |
| **Fixed Sky & Time** | `ra = 1.375 rad`, `dec = -0.35 rad`, `psi = 0.4 rad`, `geocent_time = 1126259462.4 s` |
| **Frame Sign Alignment** | `POLARIZATION_SIGN = -1.0` ($\psi \to \psi + \pi/2$) |
| **Calibrated $d_L$ ($\iota = 0^\circ$)** | `962.05 Mpc` at $\rho_{\mathrm{net}} = 30$ (other inclinations scaled to fixed $\rho_{\mathrm{net}} = 30$ or `80`) |
| **Recovery Templates** | `IMRPhenomD`, `IMRPhenomXAS` (`phase_marg=True`), `IMRPhenomXHM` (`phase_marg=False`) |
| **Priors** | $`\mathcal{M}_c \in [16.5, 56.8]\,M_\odot`$, $`q \in [0.05, 1.0]`$, $`\chi_{1,2} \in [-0.99, 0.99]`$, $`\theta_{JN} \sim \mathrm{Sine}`$, $`d_L \sim d_L^2`$ ($`d_{L,\mathrm{min}} = 20\,\mathrm{Mpc}`$, $`d_{L,\mathrm{max}} \approx 2.7\,d_L(0^\circ)`$), $`\Delta t_c \in [-0.1, +0.1]\,\mathrm{s}`$ |
| **Sampler & Hardware** | `Bilby` + `dynesty < 3.0` (`numpy < 2.0`, Python 3.11), `nlive=500`, `dlogz=0.1`, `sample=act-walk`, `distance_marginalization=True`, M1 Mac (`osx-arm64`, `npool=4`, total Day 2 wall time: **465.2 min / ~7.75 hr**) |

---

## Quantitative Summary

### 1. Day 1 Linear Cutler–Vallisneri Forecast ($\rho_{\mathrm{net}} = 30$, except final row)

Finite-difference convergence check ($\epsilon$ vs $\epsilon/2$ on $\mathrm{diag}(\Gamma)$, $\iota = 60^\circ$ XAS): `max rel diff = 8.77e-05`. All 10 inversions passed (`inv_ok`). SNR-scaling check: `z_Mc(80)/z_Mc(30) = 2.6667` (exact: `2.6667`).

| $\iota$ [deg] | Model | $\rho_{\mathrm{net}}$ | Mismatch | $\Delta\mathcal{M}_c$ [$M_\odot$] (`z`) | $\Delta q_{\mathrm{Bilby}}$ (`z`) | $\Delta d_L$ [Mpc] (`z`) | $z_\iota$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `IMRPhenomD` | 30 | 0.001 | `-0.112` (`-0.041`) | `-0.002` (`-0.070`) | `-41.051` (`-0.342`) | — |
| 0 | `IMRPhenomXAS` | 30 | 0.000 | `+0.316` (`+0.108`) | `-0.004` (`-0.099`) | `-24.668` (`-0.193`) | — |
| 0 | `IMRPhenomXHM` | 30 | 0.000 | `+0.216` (`+0.080`) | `+0.001` (`+0.017`) | `+12.897` (`+0.110`) | — |
| 60 | `IMRPhenomD` | 30 | 0.076 | `-7.861` (`-2.839`) | `-0.091` (`-2.579`) | `-129.061` (`-1.136`) | `-0.362` |
| 60 | `IMRPhenomXAS` | 30 | 0.072 | `-7.970` (`-2.692`) | `-0.090` (`-2.426`) | `-132.795` (`-1.141`) | `-0.352` |
| 60 | `IMRPhenomXHM` | 30 | 0.000 | `+0.144` (`+0.188`) | `+0.002` (`+0.141`) | `-1.280` (`-0.017`) | `+0.054` |
| 80 | `IMRPhenomD` | 30 | 0.104 | `-9.759` (`-3.577`) | `-0.107` (`-3.070`) | `-62.360` (`-2.314`) | `-1.185` |
| 80 | `IMRPhenomXAS` | 30 | 0.098 | `-9.949` (`-3.410`) | `-0.105` (`-2.865`) | `-64.554` (`-2.267`) | `-1.156` |
| 80 | `IMRPhenomXHM` | 30 | 0.000 | `+0.207` (`+0.347`) | `+0.005` (`+0.387`) | `+5.141` (`+0.389`) | `-0.196` |
| 60 | `IMRPhenomXAS` | 80 | 0.072 | `-7.970` (`-7.177`) | `-0.090` (`-6.470`) | `-132.795` (`-3.042`) | `-0.939` |

### 2. Day 2 Full Bayesian Recovery (11 `Bilby` + `dynesty` Runs)

Standardized bias $z_\theta = (\theta_{\mathrm{med}} - \theta_{\mathrm{true}})/\sigma_\theta$. All runs recorded `clip_flags = none`.

| Run Label | Samples | Time (min) | $\mathcal{M}_c$ med (`z`, 90% CI) | $q_{\mathrm{Bilby}}$ med (`z`, 90% CI) | $d_L$ med (`z`, 90% CI) | $\chi_{\mathrm{eff}}$ med |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `inc0_IMRPhenomD_zn_rho30` | 2096 | 32.76 | `38.260` (`+0.556`, True) | `0.270` (`+0.477`, True) | `854.893` (`-0.670`, True) | `+0.017` |
| `inc0_IMRPhenomXAS_zn_rho30` | 2000 | 14.22 | `38.737` (`+0.693`, True) | `0.271` (`+0.477`, True) | `877.368` (`-0.524`, True) | `+0.069` |
| `inc0_IMRPhenomXHM_zn_rho30` | 2418 | 144.57 | `39.011` (`+0.775`, True) | `0.281` (`+0.696`, True) | `1068.882` (`+0.774`, True) | `+0.074` |
| `inc60_IMRPhenomD_zn_rho30` | 1967 | 25.74 | `29.275` (`-3.087`, False) | `0.183` (`-2.622`, False) | `535.362` (`+0.322`, True) | `-0.271` |
| `inc60_IMRPhenomXAS_zn_rho30` | 1867 | 12.44 | `28.683` (`-3.046`, False) | `0.183` (`-2.440`, False) | `528.062` (`+0.258`, True) | `-0.287` |
| `inc60_IMRPhenomXHM_zn_rho30` | 2319 | 78.76 | `36.845` (`+0.220`, True) | `0.251` (`+0.048`, True) | `544.901` (`+0.704`, True) | `+0.010` |
| `inc80_IMRPhenomD_zn_rho30` | 2078 | 32.60 | `27.489` (`-4.039`, False) | `0.173` (`-3.356`, False) | `145.370` (`-2.436`, False) | `-0.351` |
| `inc80_IMRPhenomXAS_zn_rho30` | 2115 | 16.22 | `26.335` (`-4.388`, False) | `0.171` (`-3.196`, False) | `135.805` (`-2.870`, False) | `-0.406` |
| `inc80_IMRPhenomXHM_zn_rho30` | 2345 | 80.17 | `37.038` (`+0.528`, True) | `0.258` (`+0.463`, True) | `213.110` (`+0.799`, True) | `+0.014` |
| `inc60_IMRPhenomXAS_noisy_rho30` | 2107 | 12.48 | `31.495` (`-1.845`, False) | `0.226` (`-0.683`, True) | `677.237` (`+1.311`, True) | `-0.218` |
| `inc60_IMRPhenomXAS_zn_rho80` | 2232 | 15.28 | `27.168` (`-10.676`, False) | `0.173` (`-8.205`, False) | `130.628` (`-2.977`, False) | `-0.326` |

*(Noisy realization check: `white_std = 1.009`, matched-filter fluctuation $\langle n \mid h \rangle / \Vert{}h\Vert{} = -1.21$, shifting $d_L$ upward and partly pulling masses back toward truth relative to zero-noise.)*

### 3. Log Bayes Factors (Zero-Noise, $\rho_{\mathrm{net}} = 30$) & Scaling Checks

| $\iota$ [deg] | `ln B(XHM / XAS)` | `ln B(XAS / D)` | `ln B(XHM / D)` | Fixed-Param $\rho^2 \mathcal{M}_{\mathrm{XAS}}$ | Absorbed by Shifts |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `-2.977 ± 0.321` | `-0.157 ± 0.291` | `-3.134` | `0.0` | Occam est.: `-2.483` ($\theta_{95}$: `14.5°` vs `51.8°`) |
| 60 | **`+51.338 ± 0.319`** | `-0.108 ± 0.292` | `+51.229` | `64.4` nats | `13.0` nats (`20.3%`) |
| 80 | **`+68.198 ± 0.338`** | `+1.271 ± 0.312` | `+69.468` | `88.0` nats | `19.8` nats (`22.5%`) |

*(Note: Allowing amplitude rescaling alone trims the theoretical mismatch ceiling slightly to $\rho^2 \mathcal{M}(1 - \mathcal{M}/2)$.)*

---

## Key Figures & Deliverables

- `figures/fig_corner_iota0.{pdf,png}` — Face-on null control (`IMRPhenomXHM` vs `XAS` vs `D`)
- `figures/fig_corner_iota60.{pdf,png}` — $\iota = 60^\circ$ overlaid 5D corner plot with truth and Day 1 CV vector
- `figures/fig_corner_iota80.{pdf,png}` — $\iota = 80^\circ$ overlaid 5D corner plot with truth and Day 1 CV vector
- `figures/fig_corner_iota60_stress_tests.{pdf,png}` — $\iota = 60^\circ$ noisy realization & $\rho = 80$ prior-release comparison
- `figures/fig_cv_vs_bilby_bias.{pdf,png}` — Standardized bias across all 11 runs: full Bayesian recovery vs linear CV
- `figures/fig_bayes_factors.{pdf,png}` — Log Bayes factors vs mismatch ceiling and face-on Occam penalty check
- `results/day3_summary_table.tex` & `results/day3_bayes_factors_table.tex` — Ready-to-`\input{}` LaTeX tables

---

## Repository Structure

```text
gw-hom-systematic-bias/
├── configs/                 # Locked Day 1/2 gate JSONs, run matrix, env YAMLs, SHA-256 manifest
├── data/                    # Cached verified_sxs_bundle.npz (modes, freq grid, PSD)
├── figures/                 # Vector PDF and 300 dpi PNG publication figures
├── notebooks/               # Day 1 (validation/CV), Day 2 (Bilby sweep), Day 3 (analysis/pack)
├── results/                 # Summary CSVs, health/CV tables, .tex exports, bilby/<run>/*.json
├── scripts/
│   ├── pe_worker.py         # Standalone Bilby + dynesty subprocess worker (resume=True)
│   └── run_all.sh           # End-to-end runner (smoke | pe | analysis | all)
├── Makefile                 # Convenience targets (smoke, pe, analysis, all, verify)
└── README.md
```

---

## Workflow Milestones

- **Day 1 (`M1`):** SXS ingestion, band-entry & HM monotonicity gates (`D1-M1`, `D1-M2`), wave-frame sign fix `POLARIZATION_SIGN = -1.0` (`D1-A1`), and Fisher / Cutler–Vallisneri predictions (`D1-A2`).
- **Day 2 (`M2`):** Standalone multiprocessing worker with `PriorDict` constraint-unwrapping & `dynesty < 3.0` pin (`D2-M1`), Gate 3 face-on null test (`D2-M2`), Phase A fast `(2,2)`-only sweep (`D2-A1`), and Phase B `IMRPhenomXHM` runs (`D2-B1`).
- **Day 3 (`M3`):** Likelihood & KDE bimodality audit (`D3-1`), overlaid corner & stress-test figures (`D3-2`), CV-vs-Bilby and Bayes-factor figures + LaTeX tables (`D3-3`), and reproducible bundle + `v1.0.0` SHA-256 manifest (`D3-4`).

---

## Reproducing From Scratch

```bash
# 1. Create and activate the locked environment (Apple Silicon / conda-forge)
conda env create -f configs/environment_full_osx_arm64.yml
conda activate gw_hom

# 2. Verify Bilby signal-path SNR, XHM match (~0.999), and priors (~15 s)
make smoke

# 3. Execute all 11 Bilby + dynesty runs (skips completed *_result.json files)
make pe

# 4. Regenerate Day 3 figures, LaTeX tables, and SHA-256 manifest
make analysis

# 5. Verify checksums of all tracked outputs
make verify
```

### Known Environment Note (`osx-arm64`)
Pin **`dynesty < 3.0`** alongside **`numpy < 2.0`**. In `gw_hom`, `dynesty 3.2.0` failed inside Bilby's `dynesty3_utils.py` import path (`ImportError: cannot import name 'apply_reflect' from 'dynesty.utils'`). `scripts/pe_worker.py` also sets `OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` before importing numerical libraries to prevent BLAS thread contention under macOS `spawn` multiprocessing.

---

## Credits & Attribution

Numerical relativity injection data from the Simulating eXtreme Spacetimes (SXS) collaboration catalog (`SXS:BBH:2499v3.0`). Analysis built with [`Bilby`](https://github.com/bilby-dev/bilby), [`dynesty`](https://github.com/joshspeagle/dynesty), [`LALSuite`](https://git.ligo.org/lscsoft/lalsuite), [`sxs`](https://github.com/sxs-collaboration/sxs), and [`corner`](https://github.com/dfm/corner.py).
