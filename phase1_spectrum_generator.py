"""
================================================================================
METHANE FORENSICS PROJECT — PHASE 1
Synthetic Exoplanet Atmosphere & Spectrum Generator
================================================================================

WHAT THIS FILE DOES:
    Generates a large labeled dataset of synthetic transmission spectra using
    a parametric molecular absorption model. Each spectrum represents one of
    four atmospheric scenarios:
        0 → Volcanic / Abiotic
        1 → Biotic (Earth-like, water-based life)
        2 → Titan-like (Cryo-biotic edge case)
        3 → Null / Cloudy / Featureless

    Our key scientific innovations:
        - Temperature-Pressure (T-P) profiles are varied realistically per class
        - Abiotic CH4 flux is modeled as LOW (matches real volcanology literature)
        - Methane Context Score (MCS) replaces simple biogenicity scores
        - Methane stability regimes are explicitly defined (our perspective)
        - Titan class handles the exotic cryo-biotic edge case

WHAT YOU NEED:
    pip install numpy scipy matplotlib

EXPECTED OUTPUT:
    - synthetic_dataset.npz   → numpy archive with:
          spectra  : shape (N_SPECTRA, N_WAVELENGTH_BINS) — the actual spectra
          labels   : shape (N_SPECTRA,)                  — class index 0-3
          params   : shape (N_SPECTRA, N_PARAMS)         — atmospheric parameters
          wavelengths: shape (N_WAVELENGTH_BINS,)        — shared wavelength grid
    - dataset_preview.png     → plot of one spectrum from each class
    - mcs_distribution.png    → MCS distribution per class

RUNTIME: ~2-5 minutes for 1000 spectra.
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import warnings
from scipy.ndimage import gaussian_filter1d
warnings.filterwarnings('ignore')

# ─── Reproducibility ─────────────────────────────────────────────────────────
np.random.seed(42)

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
N_SPECTRA     = 1000       # Total spectra to generate (increase to 3000+ later)

# Wavelength range — we generate the FULL range for training
# then can slice to Pandora (0.87–1.63 µm) or JWST (0.6–5.3 µm) subranges
WLEN_MIN      = 0.8        # microns
WLEN_MAX      = 5.5        # microns
N_WLEN_BINS   = 500        # Number of wavelength bins (R ~ 1000 equivalent)

# Class distribution (must sum to 1.0)
CLASS_WEIGHTS = {
    'volcanic': 0.30,
    'biotic_earth': 0.30,
    'biotic_titan': 0.20,
    'null': 0.20
}

CLASS_LABELS = {
    'volcanic': 0,
    'biotic_earth': 1,
    'biotic_titan': 2,
    'null': 3
}

CLASS_COLORS = {
    'volcanic': '#FF6B35',
    'biotic_earth': '#4CAF50',
    'biotic_titan': '#9C27B0',
    'null': '#607D8B'
}

CLASS_NAMES = ['Volcanic/Abiotic', 'Biotic (Earth-like)', 'Titan-like (Cryo)', 'Unclassified/Cloudy']

# Noise levels — realistic instrument floors
NOISE_JWST_PPM    = 50     # ~30-50 ppm for JWST NIRSpec
NOISE_PANDORA_PPM = 150    # ~100-200 ppm for Pandora SmallSat

# Planet/star reference values (Earth-Sun like system as baseline)
R_STAR    = 1.0   * 6.957e10    # cm — 1 solar radius
R_PLANET  = 1.0   * 6.371e8     # cm — 1 Earth radius (scale height reference)
GRAVITY   = 980.0               # cm/s² — Earth surface gravity
MMW_BASE  = 2.3                 # mean molecular weight (H2-He dominated, g/mol)

# ─── MOLECULAR ABSORPTION DATABASE ───────────────────────────────────────────
# Each molecule has absorption features at known wavelengths with relative
# cross-sections. These are from HITRAN/molecular spectroscopy literature.
# Format: (center_wavelength_µm, width_µm, relative_cross_section)

MOLECULAR_FEATURES = {
    'CH4': [
        (1.15,  0.04,  0.15),    # ν2 + 2ν3 combination band
        (1.38,  0.06,  0.35),    # 2ν3 overtone (overlaps H2O)
        (1.67,  0.05,  0.40),    # 2ν3 band
        (2.32,  0.08,  0.70),    # ν3 + ν4 combination (strong)
        (3.31,  0.12,  1.00),    # ν3 fundamental (strongest)
    ],
    'H2O': [
        (0.94,  0.03,  0.10),    # Weak overtone
        (1.14,  0.04,  0.15),    # 2ν1 + ν3
        (1.38,  0.07,  0.50),    # ν1 + ν3 combination (strong)
        (1.87,  0.08,  0.60),    # ν2 + ν3 / 2ν2
        (2.69,  0.12,  0.85),    # ν1 and ν3 fundamental (very strong)
    ],
    'CO2': [
        (1.43,  0.03,  0.08),    # Weak overtone
        (1.57,  0.03,  0.10),    # 3ν3 overtone
        (2.01,  0.04,  0.25),    # ν1 + ν3 combination
        (2.69,  0.05,  0.30),    # 2ν2 + ν3 (overlaps H2O)
        (4.26,  0.15,  1.00),    # ν3 asymmetric stretch (dominant)
    ],
    'CO': [
        (2.35,  0.04,  0.20),    # First overtone (weak)
        (4.60,  0.12,  1.00),    # ν1 fundamental (strong, abiotic marker)
    ],
    'SO2': [
        (4.00,  0.10,  0.60),    # ν3 asymmetric stretch
        (3.68,  0.06,  0.25),    # Combination band
        (5.35,  0.08,  0.30),    # Other feature near edge
    ],
    'O2': [
        (0.76,  0.02,  0.30),    # A-band (just outside our range but leaks in)
        (1.27,  0.03,  0.80),    # 1Δg singlet (key biosignature!)
    ],
    'O3': [
        (4.74,  0.15,  0.50),    # ν3 fundamental
    ],
}


# ─── ATMOSPHERIC PARAMETER RANGES PER CLASS ───────────────────────────────────
# These define the physically motivated parameter space for each scenario.
# Key science point: abiotic CH4 flux << biotic CH4 flux (from literature).
# Volcanic CH4 is typically < 10^-3 Tmol/yr vs biological 30 Tmol/yr on Earth.

PARAM_RANGES = {

    # ── VOLCANIC / ABIOTIC ────────────────────────────────────────────────────
    # High temperature (CH4 breaks down above ~400K without replenishment)
    # High CO (volcanoes are inefficient — leave CO behind)
    # Non-negligible SO2 (volcanic fingerprint)
    # LOW CH4 (key science insight: abiotic flux << biotic flux)
    # Essentially zero O2
    'volcanic': {
        'T_surface':    (400,  1200),    # K — hot planet
        'T_top':        (150,  400),     # K — upper atmosphere
        'P_surface':    (0.5,  8.0),     # bar
        'CH4':          (1e-6, 5e-5),    # LOW CH4 — abiotic flux is small!
        'CO':           (5e-3, 5e-2),    # HIGH CO — volcanic signature
        'SO2':          (1e-5, 1e-3),    # Volcanic marker
        'CO2':          (1e-3, 5e-2),    # Moderate CO2
        'H2O':          (1e-4, 5e-3),    # Low water (hot/dry)
        'O2':           (1e-12,1e-10),   # Essentially zero
        'O3':           (1e-12,1e-10),   # Essentially zero
    },

    # ── BIOTIC (EARTH-LIKE) ───────────────────────────────────────────────────
    # Temperate planet — CH4 is stable and biologically replenished
    # HIGH CH4 relative to volcanic (life produces 30 Tmol/yr vs < 0.01 abiotic)
    # VERY LOW CO (microbes consume it)
    # O2/O3 present — the chemical disequilibrium biosignature
    # CO2 + H2O present (hallmarks of carbon cycle + liquid water)
    'biotic_earth': {
        'T_surface':    (200,  350),     # K — temperate/habitable zone
        'T_top':        (100,  200),     # K
        'P_surface':    (0.5,  5.0),     # bar
        'CH4':          (5e-5, 5e-3),    # HIGHER CH4 — biological production!
        'CO':           (1e-7, 1e-5),    # VERY LOW — life consumed it
        'SO2':          (1e-9, 1e-7),    # Negligible
        'CO2':          (1e-4, 5e-2),    # Present (carbon cycle)
        'H2O':          (1e-3, 1e-1),    # HIGH water vapor (liquid water world)
        'O2':           (1e-3, 0.25),    # PRESENT — photosynthesis!
        'O3':           (1e-6, 1e-4),    # Present (derived from O2)
    },

    # ── TITAN-LIKE (CRYO-BIOTIC EDGE CASE) ───────────────────────────────────
    # Very cold — liquid methane instead of liquid water
    # CH4 is DOMINANT (not trace) — it IS the atmospheric solvent
    # N2 dominated atmosphere
    # Complex organics (HCN, C2H2) from photochemistry / possible exotic biology
    # NO oxygen, NO water vapour
    'biotic_titan': {
        'T_surface':    (70,   150),     # K — cryogenic!
        'T_top':        (50,   100),     # K
        'P_surface':    (0.5,  3.0),     # bar (Titan ~1.5 bar)
        'CH4':          (1e-2, 1e-1),    # DOMINANT gas (not trace)
        'CO':           (1e-5, 1e-3),    # Trace — photochemical
        'SO2':          (1e-9, 1e-7),    # Negligible
        'CO2':          (1e-6, 1e-4),    # Trace
        'H2O':          (1e-9, 1e-7),    # Essentially zero (frozen out)
        'O2':           (1e-12,1e-10),   # Zero — no photosynthesis
        'O3':           (1e-12,1e-10),   # Zero
    },

    # ── NULL / CLOUDY / FEATURELESS ───────────────────────────────────────────
    # Represents heavily clouded planets, or worlds with no useful signal
    # Flat or near-flat spectra — the "I can't tell" class
    # Important: model must learn to abstain, not force a wrong answer
    'null': {
        'T_surface':    (200,  600),     # K — any temperature
        'T_top':        (100,  300),     # K
        'P_surface':    (0.5,  10.0),   # bar
        'CH4':          (1e-8, 1e-6),   # Negligible gases (clouds block all)
        'CO':           (1e-8, 1e-6),
        'SO2':          (1e-9, 1e-8),
        'CO2':          (1e-6, 1e-4),
        'H2O':          (1e-6, 1e-4),
        'O2':           (1e-8, 1e-6),
        'O3':           (1e-9, 1e-7),
    }
}


# ─── METHANE CONTEXT SCORE (OUR INNOVATION) ───────────────────────────────────
def compute_methane_context_score(params: dict) -> float:
    """
    Computes our novel 'Methane Context Score' (MCS) — a float from 0 to 1.

    Unlike a simple biogenicity score, the MCS evaluates methane in its
    full chemical and thermodynamic context:

        MCS ≈ 0.0  →  Strongly Abiotic (volcanic/geological context)
        MCS ≈ 0.5  →  Ambiguous (cannot confidently assign source)
        MCS ≈ 1.0  →  Strongly Biotic (biological context)

    The score weights:
        (+) Methane abundance relative to CO (high CH4/CO ratio = biotic)
        (+) Presence of O2/O3 (chemical disequilibrium biosignature)
        (+) Presence of H2O (habitable conditions)
        (-) Presence of SO2 (volcanic marker)
        (-) High CO (abiotic/volcanic marker)
        (±) Temperature stability zone (methane is only stable <400K)

    This is our original perspective that extends beyond existing papers,
    which typically only use binary biogenicity scores or discuss flux
    theoretically. We test flux feasibility automatically via ML.
    """
    ch4  = params['CH4']
    co   = params['CO']
    so2  = params['SO2']
    co2  = params['CO2']
    h2o  = params['H2O']
    o2   = params['O2']
    o3   = params['O3']
    T    = params['T_surface']

    # ── Component 1: CH4/CO ratio ─────────────────────────────────────────
    # Higher ratio = more biotic (life consumes CO, elevates CH4 relative)
    ch4_co_ratio = np.log10(ch4 / (co + 1e-20))    # log scale
    c1 = np.clip((ch4_co_ratio + 2) / 8, 0, 1)     # normalise roughly -2 to +6

    # ── Component 2: Chemical disequilibrium (O2/O3 + CH4) ───────────────
    # The O2+CH4 combination is chemically impossible without active biology
    o_signal = np.log10(o2 + o3 + 1e-20)
    c2 = np.clip((o_signal + 12) / 8, 0, 1)        # normalise

    # ── Component 3: Water vapour (habitability proxy) ────────────────────
    h2o_signal = np.log10(h2o + 1e-20)
    c3 = np.clip((h2o_signal + 9) / 5, 0, 1)

    # ── Component 4: Volcanic penalty (SO2 + high CO) ─────────────────────
    volcanic_signal = so2 * 1e6 + co * 10           # scale to similar range
    c4_penalty = np.clip(np.log10(volcanic_signal + 1e-10) / 5, 0, 1)

    # ── Component 5: Temperature stability zone ───────────────────────────
    # Our novel addition: methane CANNOT persist abiotically above ~400K
    # So if T < 350K + CH4 is high → very likely biotic
    # If T > 500K + CH4 present → must be actively produced (very suspicious)
    if T < 350:
        c5 = 1.0   # Temperate: methane is chemically stable, biotic possible
    elif T < 500:
        c5 = 0.5   # Borderline: methane starting to break down
    else:
        c5 = 0.1   # Hot: any methane here must come from active source

    # ── Final MCS: weighted combination ──────────────────────────────────
    mcs = (0.35 * c1 + 0.25 * c2 + 0.15 * c3 + 0.15 * (1 - c4_penalty) + 0.10 * c5)
    return float(np.clip(mcs, 0.0, 1.0))


# ─── MEAN MOLECULAR WEIGHT ────────────────────────────────────────────────────
def compute_mmw(params: dict) -> float:
    """
    Computes the mean molecular weight of the atmosphere in g/mol.
    Dominated by H2 (2 g/mol) and He (4 g/mol).
    Trace gases contribute little but we include them for accuracy.
    """
    mol_weights = {
        'CH4': 16.04, 'CO': 28.01, 'SO2': 64.07,
        'CO2': 44.01, 'H2O': 18.02, 'O2': 32.00, 'O3': 48.00,
        'H2': 2.016,  'He': 4.003
    }
    gases_in_params = ['CH4', 'CO', 'SO2', 'CO2', 'H2O', 'O2', 'O3']
    total_trace = sum(params[g] for g in gases_in_params)
    he_frac = 0.24 * (1 - total_trace)
    h2_frac = (1 - total_trace) - he_frac

    mmw = sum(params[g] * mol_weights[g] for g in gases_in_params)
    mmw += h2_frac * mol_weights['H2'] + he_frac * mol_weights['He']
    return max(mmw, 2.0)


# ─── ADD REALISTIC TELESCOPE NOISE ────────────────────────────────────────────
def add_noise(spectrum: np.ndarray, instrument: str = 'jwst') -> np.ndarray:
    """
    Adds Gaussian noise to simulate real telescope observations.
    Noise is expressed in ppm (parts per million) of transit depth.
    """
    sigma_ppm = NOISE_JWST_PPM if instrument == 'jwst' else NOISE_PANDORA_PPM
    sigma = sigma_ppm * 1e-6
    return spectrum + np.random.normal(0, sigma, size=spectrum.shape)


# ─── SAMPLE RANDOM PARAMETERS FROM A CLASS ────────────────────────────────────
def sample_params(class_name: str) -> dict:
    """
    Randomly samples atmospheric parameters from within the physically
    motivated ranges for the given class.
    Uses log-uniform sampling for gas abundances (they span many orders of magnitude).
    Uses uniform sampling for temperatures and pressures.
    """
    ranges = PARAM_RANGES[class_name]
    params = {}

    # Temperatures and pressures: uniform sampling
    params['T_surface'] = np.random.uniform(*ranges['T_surface'])
    params['T_top']     = np.random.uniform(*ranges['T_top'])
    # Ensure T_top < T_surface (physically required)
    params['T_top']     = min(params['T_top'], params['T_surface'] - 20)
    params['P_surface'] = np.random.uniform(*ranges['P_surface'])

    # Gas abundances: log-uniform sampling (appropriate for orders-of-magnitude ranges)
    for gas in ['CH4', 'CO', 'SO2', 'CO2', 'H2O', 'O2', 'O3']:
        lo, hi = ranges[gas]
        params[gas] = 10 ** np.random.uniform(np.log10(lo), np.log10(hi))

    return params


# ─── PARAMETRIC SPECTRUM GENERATOR ─────────────────────────────────────────────
def generate_spectrum(wavelengths: np.ndarray, params: dict,
                      class_name: str = None) -> np.ndarray:
    """
    Generates one synthetic transmission spectrum using a parametric molecular
    absorption model based on known spectroscopic features.

    Physics model:
        Transit depth ≈ (R_p/R_s)² × [1 + Σ_molecules α_i × σ_i(λ) × H_scale]

    Where:
        α_i     = gas mixing ratio (abundance)
        σ_i(λ)  = absorption cross-section profile (Gaussian approximation)
        H_scale = atmospheric scale height ∝ T / (μ × g)

    The Gaussian profiles approximate the Voigt profiles used in full
    radiative transfer codes like petitRADTRANS, which is appropriate for
    the resolution (~R=1000) of our synthetic observations.

    Args:
        wavelengths: Wavelength grid in µm
        params:      Dictionary of atmospheric parameters
        class_name:  Optional class name for cloud effects

    Returns:
        transit_depth: Array of (Rp/Rs)² values at each wavelength
    """
    n_wlen = len(wavelengths)

    # ── Baseline transit depth ────────────────────────────────────────────
    # (R_planet / R_star)² — the geometric transit depth
    baseline = (R_PLANET / R_STAR) ** 2  # ~8.4e-5 for Earth/Sun

    # ── Atmospheric scale height ──────────────────────────────────────────
    # H = kT / (μ × g) — determines how thick the atmospheric annulus is
    k_B = 1.381e-16    # Boltzmann constant in cgs (erg/K)
    mmw = compute_mmw(params)
    mu = mmw * 1.661e-24   # mean molecular weight in grams
    T_eff = (params['T_surface'] + params['T_top']) / 2.0  # effective temperature
    scale_height = k_B * T_eff / (mu * GRAVITY)  # cm

    # Number of scale heights contributing to transit (typically 5-15)
    n_scale_heights = 7.0 + 3.0 * np.random.randn()
    n_scale_heights = np.clip(n_scale_heights, 3.0, 15.0)

    # Annulus contribution: δ = 2 × R_p × N_H × H / R_s²
    annulus_factor = 2.0 * R_PLANET * n_scale_heights * scale_height / R_STAR**2

    # ── Molecular absorption spectrum ─────────────────────────────────────
    absorption = np.zeros(n_wlen)

    gas_map = {
        'CH4': params['CH4'],
        'H2O': params['H2O'],
        'CO2': params['CO2'],
        'CO':  params['CO'],
        'SO2': params['SO2'],
        'O2':  params['O2'],
        'O3':  params['O3'],
    }

    for gas_name, abundance in gas_map.items():
        if gas_name not in MOLECULAR_FEATURES:
            continue
        for center, width, rel_strength in MOLECULAR_FEATURES[gas_name]:
            if WLEN_MIN - 0.5 < center < WLEN_MAX + 0.5:
                # Gaussian absorption profile (approximates Voigt at R~1000)
                # Add slight random jitter to width for realism
                jittered_width = width * (1.0 + 0.15 * np.random.randn())
                jittered_width = max(jittered_width, 0.01)

                profile = np.exp(-0.5 * ((wavelengths - center) / jittered_width) ** 2)

                # Absorption depth = abundance × cross-section × pressure broadening
                # Pressure broadening scales roughly with sqrt(P)
                pressure_factor = np.sqrt(params['P_surface'])
                absorption += abundance * rel_strength * pressure_factor * profile

    # ── Rayleigh scattering (blue slope) ──────────────────────────────────
    # σ_Rayleigh ∝ λ⁻⁴ — scatter more light at shorter wavelengths
    rayleigh = 0.1 * (wavelengths / 1.0) ** (-4) * 1e-3 * params['P_surface']

    # ── Cloud deck (for null class) ───────────────────────────────────────
    # Clouds flatten the spectrum by blocking the atmospheric annulus
    cloud_factor = 1.0
    if class_name == 'null':
        cloud_factor = np.random.uniform(0.01, 0.15)  # 1-15% of features visible
    elif class_name == 'volcanic':
        cloud_factor = np.random.uniform(0.5, 1.0)    # Some volcanic haze
    else:
        cloud_factor = np.random.uniform(0.7, 1.0)    # Clear to partly cloudy

    # ── Combine into transit depth ────────────────────────────────────────
    total_opacity = (absorption + rayleigh) * cloud_factor
    transit_depth = baseline + annulus_factor * total_opacity

    # ── Add correlated noise / continuum variation ────────────────────────
    # Real spectra have instrumental systematics (a smooth continuum offset)
    continuum_variation = gaussian_filter1d(
        np.random.randn(n_wlen) * 2e-6, sigma=50
    )
    transit_depth += continuum_variation

    return transit_depth.astype(np.float32)


# ─── GENERATE FULL DATASET ────────────────────────────────────────────────────
def generate_dataset(n_spectra: int = N_SPECTRA) -> tuple:
    """
    Main dataset generation loop.

    Generates n_spectra synthetic spectra across all four classes,
    with class proportions defined by CLASS_WEIGHTS.

    Returns:
        spectra:     (n_spectra, n_wlen) — the actual spectral data
        labels:      (n_spectra,)        — integer class labels
        params_arr:  (n_spectra, 11)     — atmospheric parameters per spectrum
        wavelengths: (n_wlen,)           — wavelength grid in µm
        mcs_scores:  (n_spectra,)        — Methane Context Scores
    """

    # ── Wavelength grid ───────────────────────────────────────────────────
    wavelengths = np.linspace(WLEN_MIN, WLEN_MAX, N_WLEN_BINS).astype(np.float32)
    n_wlen = len(wavelengths)
    print(f"✓ Wavelength grid: {n_wlen} bins from {wavelengths.min():.2f} to {wavelengths.max():.2f} µm\n")

    # ── Prepare storage ───────────────────────────────────────────────────
    spectra    = np.zeros((n_spectra, n_wlen))
    labels     = np.zeros(n_spectra, dtype=int)
    mcs_scores = np.zeros(n_spectra)

    # Store key parameters for feature augmentation in ML phase
    # [T_surface, T_top, P_surface, CH4, CO, SO2, CO2, H2O, O2, O3, MMW]
    params_arr = np.zeros((n_spectra, 11))

    # ── Determine class for each spectrum ─────────────────────────────────
    class_list = list(CLASS_WEIGHTS.keys())
    class_probs = [CLASS_WEIGHTS[c] for c in class_list]
    class_assignments = np.random.choice(class_list, size=n_spectra, p=class_probs)

    # ── Generation loop ───────────────────────────────────────────────────
    success_count = 0
    fail_count    = 0

    print(f"Generating {n_spectra} spectra...\n")
    for i, class_name in enumerate(class_assignments):

        if i % 100 == 0:
            print(f"  Progress: {i}/{n_spectra} | "
                  f"Successes: {success_count} | Failures: {fail_count}")

        try:
            # Sample random parameters for this class
            p = sample_params(class_name)

            # Generate clean spectrum
            spectrum = generate_spectrum(wavelengths, p, class_name=class_name)

            # Add realistic JWST noise
            noisy_spectrum = add_noise(spectrum, instrument='jwst')

            # Compute Methane Context Score (our novel innovation)
            mcs = compute_methane_context_score(p)

            # Store results
            spectra[i]     = noisy_spectrum
            labels[i]      = CLASS_LABELS[class_name]
            mcs_scores[i]  = mcs
            params_arr[i]  = [
                p['T_surface'], p['T_top'], p['P_surface'],
                p['CH4'], p['CO'], p['SO2'], p['CO2'],
                p['H2O'], p['O2'], p['O3'],
                compute_mmw(p)
            ]
            success_count += 1

        except Exception as e:
            # Some parameter combinations may be numerically unstable
            # Fill with zeros and mark as null class
            spectra[i]    = np.zeros(n_wlen)
            labels[i]     = CLASS_LABELS['null']
            mcs_scores[i] = 0.5
            fail_count    += 1
            if fail_count <= 5:   # Only print first few failures
                print(f"  Warning at index {i} (class={class_name}): {e}")

    print(f"\n✓ Generation complete!")
    print(f"  Successes: {success_count} / {n_spectra}")
    print(f"  Failures:  {fail_count} / {n_spectra}")
    print(f"\nClass distribution:")
    for cname, cidx in CLASS_LABELS.items():
        count = np.sum(labels == cidx)
        print(f"  {cname:20s} (label={cidx}): {count} spectra")

    return spectra, labels, params_arr, wavelengths, mcs_scores


# ─── SAVE DATASET ─────────────────────────────────────────────────────────────
def save_dataset(spectra, labels, params_arr, wavelengths, mcs_scores,
                 output_path: str = 'synthetic_dataset.npz'):
    """
    Saves the full dataset as a compressed numpy archive.

    Load with:
        data = np.load('synthetic_dataset.npz', allow_pickle=True)
        spectra     = data['spectra']
        labels      = data['labels']
        wavelengths = data['wavelengths']
        params      = data['params']
        mcs_scores  = data['mcs_scores']
    """
    np.savez_compressed(
        output_path,
        spectra     = spectra,
        labels      = labels,
        params      = params_arr,
        wavelengths = wavelengths,
        mcs_scores  = mcs_scores,
        class_names = np.array(CLASS_NAMES),
        param_names = np.array([
            'T_surface', 'T_top', 'P_surface',
            'CH4', 'CO', 'SO2', 'CO2',
            'H2O', 'O2', 'O3', 'MMW'
        ])
    )
    print(f"\n✓ Dataset saved to: {output_path}")
    print(f"  Array shapes:")
    print(f"    spectra:     {spectra.shape}")
    print(f"    labels:      {labels.shape}")
    print(f"    params:      {params_arr.shape}")
    print(f"    wavelengths: {wavelengths.shape}")
    print(f"    mcs_scores:  {mcs_scores.shape}")


# ─── VISUALIZATION ────────────────────────────────────────────────────────────
def plot_dataset_preview(spectra, labels, wavelengths,
                         output_path: str = 'dataset_preview.png'):
    """
    Creates a 4-panel figure showing one representative spectrum per class.
    Annotates key absorption features for presentation.
    """
    fig = plt.figure(figsize=(18, 12), facecolor='#0d0d1a')
    fig.suptitle('Synthetic Exoplanet Spectra — Methane Forensics Dataset',
                 color='white', fontsize=16, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35,
                           left=0.08, right=0.97, top=0.93, bottom=0.08)

    # Key absorption features to annotate
    features = {
        'CH₄\n(1.15µm)': 1.15, 'H₂O\n(1.4µm)': 1.40,
        'CH₄\n(1.7µm)': 1.70,  'CO₂\n(2.0µm)': 2.00,
        'CH₄\n(2.3µm)': 2.30,  'CO₂\n(4.3µm)': 4.30,
        'CO\n(4.6µm)':  4.60,
    }

    class_display = list(CLASS_LABELS.keys())
    color_list    = list(CLASS_COLORS.values())

    for idx, (cname, cidx) in enumerate(CLASS_LABELS.items()):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        ax.set_facecolor('#0d0d1a')

        # Find indices for this class
        class_indices = np.where(labels == cidx)[0]
        if len(class_indices) == 0:
            continue

        # Plot up to 10 semi-transparent spectra for context
        for j in class_indices[:min(10, len(class_indices))]:
            ax.plot(wavelengths, spectra[j] * 1e6, alpha=0.2,
                    color=color_list[idx], linewidth=0.7)

        # Plot mean spectrum prominently
        mean_spec = spectra[class_indices].mean(axis=0) * 1e6
        ax.plot(wavelengths, mean_spec, color=color_list[idx],
                linewidth=2.0, label='Mean spectrum', zorder=5)

        # Annotate key features
        for feat_name, feat_wlen in features.items():
            if WLEN_MIN < feat_wlen < WLEN_MAX:
                ax.axvline(x=feat_wlen, color='white', alpha=0.25,
                           linewidth=0.8, linestyle='--')
                ymin, ymax = ax.get_ylim()
                ax.text(feat_wlen + 0.02, ymax - (ymax - ymin) * 0.05,
                        feat_name, color='white', fontsize=6.5,
                        va='top', ha='left', alpha=0.7)

        # Pandora band shading
        ax.axvspan(0.87, 1.63, alpha=0.08, color='cyan', label='Pandora NIR band')

        # Formatting
        ax.set_xlabel('Wavelength (µm)', color='white', fontsize=10)
        ax.set_ylabel('Transit Depth (ppm)', color='white', fontsize=10)
        ax.set_title(f'{CLASS_NAMES[cidx]}', color=color_list[idx],
                     fontsize=12, fontweight='bold')
        ax.tick_params(colors='white', labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444466')
        ax.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='white',
                  loc='upper right')
        ax.set_xlim(WLEN_MIN, WLEN_MAX)

    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ Preview plot saved to: {output_path}")


# ─── DIAGNOSTIC PLOT: MCS vs CLASS ────────────────────────────────────────────
def plot_mcs_distribution(labels, mcs_scores,
                          output_path: str = 'mcs_distribution.png'):
    """
    Plots the distribution of Methane Context Scores per class.
    A well-calibrated MCS should show:
        Volcanic    → clustered near 0
        Biotic Earth→ clustered near 1
        Titan       → scattered (ambiguous signal type)
        Null        → clustered near 0.5 (no signal to classify)
    """
    fig, axes = plt.subplots(1, 4, figsize=(16, 5), facecolor='#0d0d1a')
    fig.suptitle('Methane Context Score (MCS) Distribution by Class',
                 color='white', fontsize=14, fontweight='bold')

    for idx, (cname, cidx) in enumerate(CLASS_LABELS.items()):
        ax = axes[idx]
        ax.set_facecolor('#0d0d1a')
        mask = labels == cidx
        ax.hist(mcs_scores[mask], bins=25, color=list(CLASS_COLORS.values())[idx],
                edgecolor='white', linewidth=0.5, alpha=0.85)
        ax.set_title(CLASS_NAMES[cidx], color=list(CLASS_COLORS.values())[idx],
                     fontsize=10, fontweight='bold')
        ax.set_xlabel('MCS', color='white', fontsize=9)
        ax.set_ylabel('Count', color='white', fontsize=9)
        ax.tick_params(colors='white', labelsize=8)
        ax.set_xlim(0, 1)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444466')
        ax.axvline(x=0.5, color='white', linestyle='--',
                   alpha=0.5, linewidth=1, label='MCS=0.5 (ambiguous)')
        mean_mcs = mcs_scores[mask].mean()
        ax.axvline(x=mean_mcs, color='yellow', linestyle='-',
                   alpha=0.9, linewidth=1.5, label=f'Mean={mean_mcs:.2f}')
        ax.legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ MCS distribution plot saved to: {output_path}")


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == '__main__':

    print("=" * 70)
    print("  METHANE FORENSICS PROJECT — PHASE 1: DATASET GENERATION")
    print("=" * 70)
    print(f"  Target: {N_SPECTRA} synthetic spectra across 4 atmospheric classes")
    print(f"  Wavelength range: {WLEN_MIN}–{WLEN_MAX} µm")
    print(f"  Noise model: JWST ~{NOISE_JWST_PPM} ppm, Pandora ~{NOISE_PANDORA_PPM} ppm")
    print("=" * 70 + "\n")

    # ── Step 1: Generate dataset
    spectra, labels, params_arr, wavelengths, mcs_scores = generate_dataset(N_SPECTRA)

    # ── Step 2: Save to file
    save_dataset(spectra, labels, params_arr, wavelengths, mcs_scores,
                 output_path='synthetic_dataset.npz')

    # ── Step 3: Visualise
    plot_dataset_preview(spectra, labels, wavelengths,
                         output_path='dataset_preview.png')

    plot_mcs_distribution(labels, mcs_scores,
                          output_path='mcs_distribution.png')

    print("\n" + "=" * 70)
    print("  PHASE 1 COMPLETE")
    print("  Next step: run  phase2_ml_classifier.py")
    print("=" * 70)
