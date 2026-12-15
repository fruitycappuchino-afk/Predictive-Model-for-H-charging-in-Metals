# Predictive Modelling Framework & GUI for Electrochemical Hydrogen Charging in Metals

A physics-based modelling framework and interactive GUI developed to estimate electrochemical hydrogen charging parameters (**current density**, **total current**, and **charging duration**) required to achieve a target hydrogen concentration (`wppm` or `%` of practical saturation) in structural alloys.

Developed at the **Micro-Mechanics of Materials Lab**, Department of Metallurgical Engineering and Materials Science, **IIT Bombay** (Supervised by **Prof. Nagamani Jaya Balila**).

---

## Overview & Motivation

Standardizing electrochemical hydrogen charging experiments typically relies on manual trial-and-error to calibrate operating variables for different alloys and processing states. Because hydrogen uptake and diffusion are governed by both lattice solubility and microstructural trapping (at grain/cell boundaries, dislocations, and precipitates), charging protocols vary significantly between wrought and additively manufactured (AM) alloys.

This tool bridges quantitative microstructure characterization with coupled trapping–diffusion physics to generate reproducible charging protocols without relying solely on iterative Thermal Desorption Spectroscopy (TDS) calibration.

### Supported Alloy Systems
* **Inconel 718** (Wrought & Laser Powder Bed Fusion / DED)
* **Stainless Steel 316L** (Wrought & Additively Manufactured)
* **API 5L X65 Linepipe Steel** (Ferritic/HSLA)

---

## Modelling Framework

The backend solver couples **Oriani’s local equilibrium trapping model**, **Fick’s second law with effective diffusivity**, and an empirical **power-law surface charging relation**:

### 1. Microstructural Trap Site Densities ($N_T$)
Trap site densities are computed from user-supplied or image-extracted microstructural descriptors:
* **Grain / AM Cell Boundaries:**
  $$N_{T,\text{gb}} = \frac{2\Gamma}{L \cdot N_A}$$
  where $L$ is the mean linear intercept grain or cell size and $\Gamma$ is the areal trap site density ($1.47 \times 10^{19}\text{ sites/m}^2$ for FCC, $7.28 \times 10^{19}\text{ sites/m}^2$ for BCC).
* **Dislocations:**
  $$N_{T,\text{disl}} = \frac{\rho_d}{b \cdot N_A}$$
  where $\rho_d$ is dislocation density and $b$ is the Burgers vector magnitude.
* **Coherent Precipitates / Carbides (Interface Traps):**
  $$N_{T,\text{ppt}} = \frac{f_v \cdot A_p \cdot \Gamma}{V_p \cdot N_A}$$
  parameterized via precipitate volume fraction ($f_v$) and surface-to-volume ratio ($A_p / V_p$) obtained from ellipse-fitted TEM micrographs.
* **Incoherent Carbides (Volume Traps, X65):**
  $$N_{T,\text{inc}} = 1.179 \times 10^4 \cdot f_v$$

### 2. Oriani’s Equilibrium Trapping
Assuming instantaneous equilibrium between lattice hydrogen ($\theta_L = C_L / N_L$) and trap site occupancy ($\theta_{T,i}$):

$$K_i = \exp\left(\frac{E_{b,i}}{RT}\right)$$

$$C_{\text{target}} = C_L + \sum_i \frac{N_{T,i} K_i \theta_L}{1 + (K_i - 1)\theta_L}$$

Given a target total hydrogen concentration ($C_{\text{target}}$) and temperature ($T$), the solver numerically inverts this relation to determine the required subsurface lattice concentration ($C_L$) and calculates the equilibrium partitioning of hydrogen across the lattice and each trap family.

### 3. Surface Charging Law
The required cathodic current density ($i$) is estimated from the subsurface lattice concentration via a power-law charging relationship:

$$C_L = k \, i^m \implies i = \left(\frac{C_L}{k}\right)^{1/m}$$

$$\text{Total Current } (I) = i \times A_{\text{charged}}$$

### 4. Transient Diffusion & Charging Time
Charging duration is determined by solving Fick’s second law using a concentration-dependent effective diffusivity ($D_{\text{eff}}$):

$$D_{\text{eff}} = \frac{D_L}{1 + \sum_i \frac{\partial C_{T,i}}{\partial C_L}}, \qquad D_L = D_0 \exp\left(-\frac{E_L}{RT}\right)$$

The simulation integrates until the sample center reaches **95% of the target hydrogen concentration** for the specified sample geometry and exposed faces.

---

## Microstructure Characterization Workflow

To parameterize the material library and support user inputs, quantitative image analysis routines were established across multiple length scales:
* **Grain Size ($L$):** Linear intercept method on optical and low-magnification SEM micrographs (converted to ASTM $G$).
* **AM Cellular Structure:** Directed linear intercepts perpendicular to solidification cell walls in DED/LPBF microstructures.
* **Precipitate Dimensions:** Segmentation and ellipse fitting on TEM micrographs (e.g., $\gamma''$ precipitates in aged Inconel 718) to extract major/minor axes and aspect ratios.

---

## GUI Workflow

### Inputs
* **Material & Processing State:** Inconel 718, SS 316L, or X65 (Wrought / AM)
* **Experimental Conditions:** Electrolyte temperature ($^\circ\text{C}$), sample dimensions, and charged surface area/faces
* **Target Hydrogen Level:** Specified directly in `wppm` or as a `%` of practical saturation limit
* **Microstructural Data:** Direct user entry or image-derived values for grain/cell size, dislocation density ($\rho_d$), and precipitate size/volume fraction ($f_v$)

### Outputs
* Recommended **Current Density** ($\text{mA/cm}^2$) and **Total Applied Current** ($\text{mA}$)
* Estimated **Charging Duration** (to 95% centerline saturation)
* **Hydrogen Partitioning Breakdown** (percentage of total hydrogen residing in interstitial lattice sites vs. individual defect traps)

---

## Experimental Validation

Because Thermal Desorption Spectroscopy (TDS) was unavailable for direct bulk hydrogen quantification, spatial penetration predictions are benchmarked using mechanical and fractographic methods:
1. **Slow Strain Rate Testing (SSRT):** Samples charged for model-predicted durations (targeting 50% partial saturation vs. 100% full saturation) are strained to failure at a quasistatic rate of $10^{-3}\text{ s}^{-1}$.
2. **Macro-Fractography (Stereomicroscopy):** Fracture surfaces of partially charged samples are examined to verify the characteristic core–annulus transition (a brittle, hydrogen-penetrated outer ring surrounding a ductile uncharged core), while fully charged samples are checked for complete through-thickness embrittlement.

---

## Known Limitations & Future Work

* **Electrolyte-Specific Charging Constants ($k, m$):** Current power-law parameters are drawn from literature across varying alkaline/acidic media; conducting Devanathan–Stachurski dual-cell permeation experiments in our exact electrolyte ($0.1\text{ M NaOH} + \text{thiourea}$) will improve current density calibration.
* **Database Proxies:** Select diffusion and trapping parameters for API X65 rely on API X70 and pure $\alpha$-Fe literature benchmarks.
* **High-Resolution Fractography & TDS:** Incorporating SEM fractography and TDS measurements will enable direct quantitative validation of predicted `wppm` uptake and trap occupancy.

---

## Code Files

### Image analysis scripts

| File | Description |
|---|---|
| `grain_size.py` | Estimates grain size from etched micrographs using ASTM E112 linear intercept and watershed (planimetric) analysis. Includes boundary detection, spur pruning and twin-trace removal. |
| `intercept.py` | Simple ASTM E112 linear intercept tool. Draws numbered test lines for manual counting and computes mean intercept length and ASTM G. Also has an automatic counting mode. |
| `cell_size.py` | Measures cell / primary dendrite arm spacing in AM microstructures using directed intercepts perpendicular to cell walls, with an FFT-based cross-check. |
| `precipitate_size.py` | Measures precipitates in dark-field TEM images: major and minor axes, aspect ratio and areal number density. |
| `final_grain.py` | Batch grain size analysis of heat-treated stainless steel optical micrographs, summarised by heat-treatment temperature. |
| `grain_size_results.json` | Saved results from the grain size analysis. |

### Application

| Folder | Description |
|---|---|
| `h_charging_app/` | Streamlit app for predicting hydrogen charging parameters. See its [README](h_charging_app/README.md). |

## Authors & Acknowledgments

* **Riya Joglekar** - Department of Metallurgical Engineering and Materials Science, IIT Bombay
* **Mihir Gune** - Department of Metallurgical Engineering and Materials Science, IIT Bombay
* **Advisor** - Prof. Nagamani Jaya Balila, Micro-Mechanics of Materials Lab, Department of Metallurgical Engineering and Materials Science, IIT Bombay

---

## Key References

1. Oriani, R. A. (1970). *The diffusion and trapping of hydrogen in steel*. Acta Metallurgica, 18, 147–157.
2. García-Macías, E., Harris, Z. D., & Martínez-Pañeda, E. (2024). *TDS Simulator: A MATLAB App to model temperature-programmed hydrogen desorption*. Int. J. Hydrogen Energy, 94, 510–524.
3. Santos Maldonado, C.-T., et al. (2024). *Influence of dislocation cells on hydrogen embrittlement in wrought and additively manufactured Inconel 718*. Communications Materials, 5, 223.
4. Fallahmohammadi, E., Bolzoni, F., & Lazzari, L. (2013). *Measurement of lattice and apparent diffusion coefficient of hydrogen in X65 and F22 pipeline steels*. Int. J. Hydrogen Energy, 38, 2531–2543.
5. Wei, F. G., & Tsuzaki, K. (2006). *Quantitative analysis on hydrogen trapping of TiC particles in steel*. Metallurgical and Materials Transactions A, 37, 331–353.
