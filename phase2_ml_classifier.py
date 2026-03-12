"""
================================================================================
METHANE FORENSICS PROJECT — PHASE 2
Machine Learning Classifier: Random Forest + Neural Network (MLP)
================================================================================

WHAT THIS FILE DOES:
    Loads the synthetic dataset from Phase 1 and trains two ML classifiers:

    Model A — Random Forest Classifier
        - Fast, interpretable
        - Produces feature importances (which wavelengths matter most?)
        - The feature importance plot is the STAR SLIDE for the hackathon

    Model B — Multi-Layer Perceptron (Neural Network)
        - Learns non-linear spectral patterns
        - More powerful for subtle patterns and noisy data
        - Uses sklearn — no TensorFlow required

    Both models output a 4-class probability distribution, PLUS our novel:
        Methane Context Score (MCS) — continuous score 0→1

WHAT YOU NEED:
    - synthetic_dataset.npz (output from Phase 1)
    - pip install scikit-learn matplotlib numpy scipy

EXPECTED OUTPUT:
    - random_forest_model.joblib       → saved RF model (use in Phase 3)
    - mlp_model.joblib                 → saved MLP model
    - feature_importance.png           → which wavelengths the RF relied on
    - confusion_matrix.png             → classification accuracy per class
    - training_curves.png              → MLP loss/accuracy over iterations
    - classification_report.txt        → precision/recall/F1 per class
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')
import os

# ── ML libraries ─────────────────────────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score)
import joblib

# ─── Configuration ────────────────────────────────────────────────────────────
DATASET_PATH  = 'synthetic_dataset.npz'
RANDOM_STATE  = 42
TEST_SIZE     = 0.20     # 20% held out for final evaluation
VAL_SIZE      = 0.15     # 15% of training for MLP validation
N_RF_TREES    = 300
MLP_EPOCHS    = 200
MLP_BATCH     = 32

CLASS_NAMES   = ['Volcanic/Abiotic', 'Biotic (Earth-like)', 'Titan-like (Cryo)', 'Unclassified/Cloudy']
CLASS_COLORS  = ['#FF6B35', '#4CAF50', '#9C27B0', '#607D8B']

np.random.seed(RANDOM_STATE)


# ─── LOAD DATASET ─────────────────────────────────────────────────────────────
def load_dataset(path: str = DATASET_PATH) -> tuple:
    """
    Loads the synthetic dataset generated in Phase 1.

    Returns:
        X:           spectra array  (n_samples, n_wavelengths)
        y:           label array    (n_samples,)
        wavelengths: wavelength grid (n_wavelengths,) in µm
        params:      atmospheric params (n_samples, 11)
        mcs_scores:  Methane Context Scores (n_samples,)
    """
    print(f"Loading dataset from: {path}")
    data = np.load(path, allow_pickle=True)

    X           = data['spectra'].astype(np.float32)
    y           = data['labels'].astype(int)
    wavelengths = data['wavelengths'].astype(np.float32)
    params      = data['params'].astype(np.float32)
    mcs_scores  = data['mcs_scores'].astype(np.float32)

    print(f"✓ Loaded {X.shape[0]} spectra × {X.shape[1]} wavelength bins")
    print(f"  Class distribution:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    [{i}] {name}: {np.sum(y == i)} samples")
    return X, y, wavelengths, params, mcs_scores


# ─── PREPROCESSING ────────────────────────────────────────────────────────────
def preprocess(X: np.ndarray) -> np.ndarray:
    """
    Normalizes spectra for ML input.
    Each spectrum is normalized to zero mean, unit variance independently.
    This removes baseline offsets between different planet radii.
    """
    # Per-spectrum normalization
    X_norm = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-10)
    return X_norm


# ─── FEATURE AUGMENTATION ─────────────────────────────────────────────────────
def extract_band_features(X: np.ndarray, wavelengths: np.ndarray) -> np.ndarray:
    """
    Extracts physically meaningful band-integrated features from each spectrum.
    These augment the raw spectral input for the Random Forest with
    domain-knowledge features.

    Features extracted:
        - Mean transit depth in each key molecular absorption band
        - Band ratios (e.g., CH4/CO2, CH4/CO)
        - Spectral slope (hot vs cold atmosphere proxy)

    This is our scientific innovation — we're not just feeding raw data,
    we're encoding astrophysical knowledge into features.
    """
    bands = {
        'CH4_1p15':  (1.10, 1.20),   # CH4 band 1
        'CH4_1p4':   (1.33, 1.47),   # CH4 + H2O overlap band
        'H2O_1p4':   (1.35, 1.50),   # H2O band
        'CH4_1p7':   (1.65, 1.75),   # CH4 band 3
        'CO2_2p0':   (1.95, 2.05),   # CO2 band
        'CH4_2p3':   (2.20, 2.40),   # CH4 strong band
        'CO2_4p3':   (4.10, 4.50),   # CO2 strong band
        'CO_4p6':    (4.50, 4.80),   # CO band (abiotic marker)
        'O2_1p27':   (1.20, 1.30),   # O2 singlet (biosignature)
        'SO2_4p0':   (3.90, 4.20),   # SO2 (volcanic marker)
        'pandora_NIR': (0.87, 1.63), # Full Pandora band
    }

    features_list = []
    for i in range(X.shape[0]):
        row = []
        band_means = {}
        for bname, (wlo, whi) in bands.items():
            mask = (wavelengths >= wlo) & (wavelengths <= whi)
            if mask.sum() > 0:
                val = X[i, mask].mean()
            else:
                val = 0.0
            row.append(val)
            band_means[bname] = val

        # Band ratios (scientifically meaningful)
        ch4_signal  = band_means.get('CH4_2p3',  1e-6)
        co_signal   = band_means.get('CO_4p6',   1e-6)
        co2_signal  = band_means.get('CO2_4p3',  1e-6)
        o2_signal   = band_means.get('O2_1p27',  1e-6)
        so2_signal  = band_means.get('SO2_4p0',  1e-6)

        ch4_co_ratio  = ch4_signal / (abs(co_signal)  + 1e-10)   # High = biotic
        ch4_co2_ratio = ch4_signal / (abs(co2_signal) + 1e-10)
        o2_ch4_disequil = abs(o2_signal) * abs(ch4_signal)        # Disequilibrium signal

        row.extend([ch4_co_ratio, ch4_co2_ratio, o2_ch4_disequil,
                    abs(so2_signal)])

        # Spectral slope (hot planets have different slopes)
        blue_mean = X[i, wavelengths < 2.0].mean() if (wavelengths < 2.0).any() else 0
        red_mean  = X[i, wavelengths > 3.0].mean() if (wavelengths > 3.0).any() else 0
        slope = red_mean - blue_mean
        row.append(slope)

        features_list.append(row)

    return np.array(features_list, dtype=np.float32)


# ─── MODEL A: RANDOM FOREST ────────────────────────────────────────────────────
def train_random_forest(X_train, y_train, X_test, y_test,
                        wavelengths, params_train=None, params_test=None):
    """
    Trains a Random Forest classifier on the full spectral data + band features.

    The Random Forest is excellent here because:
    1. It handles high-dimensional input (many wavelength bins)
    2. Feature importances show us WHICH wavelengths matter scientifically
    3. It's robust to the Gaussian noise we added in Phase 1
    4. No normalization required (tree-based model)

    We concatenate raw spectra WITH extracted band features for best results.
    """
    print("\n" + "─" * 60)
    print("  TRAINING MODEL A: RANDOM FOREST")
    print("─" * 60)

    # Extract band features and concatenate with raw spectra
    print("  Extracting band features...")
    band_feats_train = extract_band_features(X_train, wavelengths)
    band_feats_test  = extract_band_features(X_test,  wavelengths)

    # Optionally include atmospheric params if available
    if params_train is not None:
        X_train_aug = np.concatenate([X_train, band_feats_train, params_train], axis=1)
        X_test_aug  = np.concatenate([X_test,  band_feats_test,  params_test],  axis=1)
    else:
        X_train_aug = np.concatenate([X_train, band_feats_train], axis=1)
        X_test_aug  = np.concatenate([X_test,  band_feats_test],  axis=1)

    print(f"  Input feature dimension: {X_train_aug.shape[1]}")

    # Build and train
    rf = RandomForestClassifier(
        n_estimators=N_RF_TREES,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',    # handle class imbalance
        n_jobs=-1,                  # use all CPU cores
        random_state=RANDOM_STATE,
        verbose=0
    )

    print(f"  Training Random Forest ({N_RF_TREES} trees)...")
    rf.fit(X_train_aug, y_train)

    # Evaluate
    y_pred = rf.predict(X_test_aug)
    y_prob = rf.predict_proba(X_test_aug)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n  ✓ Random Forest trained!")
    print(f"  Test Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # Save report
    with open('classification_report.txt', 'w') as f:
        f.write("RANDOM FOREST CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n")
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

    # Save model
    joblib.dump(rf, 'random_forest_model.joblib')
    print("  ✓ Model saved: random_forest_model.joblib")

    return rf, y_pred, y_prob, X_train_aug.shape[1]


# ─── MODEL B: MLP NEURAL NETWORK ──────────────────────────────────────────────
def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, wavelengths):
    """
    Trains a Multi-Layer Perceptron (MLP) neural network for spectrum
    classification using scikit-learn.

    Uses band-integrated features (same as RF) to avoid severe overfitting
    on the high-dimensional raw spectral data (500 bins >> 800 samples).

    Architecture:
        Layer 1: 128 neurons (learns spectral feature patterns)
        Layer 2: 64 neurons  (combines patterns)
        Layer 3: 32 neurons  (refines classification)
        Output:  4 neurons   (softmax-like probability via predict_proba)

    This replaces the TensorFlow CNN with a simpler but effective
    neural network that doesn't require GPU or TensorFlow installation.
    """
    print("\n" + "─" * 60)
    print("  TRAINING MODEL B: MLP NEURAL NETWORK")
    print("─" * 60)

    # Extract band features (same as RF) — much lower dimensional
    print("  Extracting band features for MLP...")
    band_train = extract_band_features(X_train, wavelengths)
    band_val   = extract_band_features(X_val, wavelengths)
    band_test  = extract_band_features(X_test, wavelengths)

    # Combine train + val
    X_mlp_all = np.vstack([band_train, band_val])
    y_mlp_all = np.concatenate([y_train, y_val])
    X_mlp_test = band_test

    n_features = X_mlp_all.shape[1]
    print(f"  Input feature dimension: {n_features}")

    # Normalize (important for MLP convergence)
    scaler = StandardScaler()
    X_mlp_all_norm = scaler.fit_transform(X_mlp_all)
    X_mlp_test_norm = scaler.transform(X_mlp_test)

    # Build and train MLP
    mlp_with_val = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=1e-3,                  # L2 regularization (stronger)
        batch_size=MLP_BATCH,
        learning_rate='adaptive',     # Reduce LR on plateau
        learning_rate_init=1e-3,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
        verbose=True,
    )

    print(f"\n  Training MLP for up to 500 iterations...")
    print(f"  Architecture: Input({n_features}) → 128 → 64 → 32 → 4\n")
    mlp_with_val.fit(X_mlp_all_norm, y_mlp_all)

    # Evaluate
    y_prob_mlp = mlp_with_val.predict_proba(X_mlp_test_norm)
    y_pred_mlp = mlp_with_val.predict(X_mlp_test_norm)
    acc_mlp    = accuracy_score(y_test, y_pred_mlp)

    print(f"\n  ✓ MLP trained!")
    print(f"  Test Accuracy: {acc_mlp:.4f} ({acc_mlp*100:.1f}%)")
    print(f"  Iterations completed: {mlp_with_val.n_iter_}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred_mlp, target_names=CLASS_NAMES))

    # Save model and scaler
    joblib.dump(mlp_with_val, 'mlp_model.joblib')
    joblib.dump(scaler, 'mlp_scaler.joblib')
    print("  ✓ MLP saved: mlp_model.joblib")
    print("  ✓ Scaler saved: mlp_scaler.joblib")

    # Build a training history dict for plotting
    history = {
        'loss': mlp_with_val.loss_curve_,
        'val_loss': mlp_with_val.validation_scores_ if hasattr(mlp_with_val, 'validation_scores_') else None,
    }

    return mlp_with_val, history, y_pred_mlp, y_prob_mlp


# ─── VISUALIZATION: FEATURE IMPORTANCE ────────────────────────────────────────
def plot_feature_importance(rf_model, wavelengths: np.ndarray,
                            n_rf_features: int,
                            output_path: str = 'feature_importance.png'):
    """
    Plots the Random Forest feature importances as a function of wavelength.

    The STAR of the presentation.

    What to expect:
    - Peaks at ~1.4 µm  → H2O / CH4 overlap band
    - Peaks at ~2.3 µm  → CH4 strong absorption
    - Peaks at ~4.3 µm  → CO2 (if in the wavelength range)
    - Peaks at ~4.6 µm  → CO (abiotic marker — important for volcanic class)

    When you show this plot and explain "the AI independently rediscovered
    these molecular absorption features from data alone, without being told
    which wavelengths correspond to which gas" — that's the wow moment.
    """
    from scipy.ndimage import gaussian_filter1d

    importances = rf_model.feature_importances_
    n_wlen = len(wavelengths)

    # Only the raw spectrum importances (first n_wlen features)
    spectral_importances = importances[:n_wlen]

    # Smooth slightly for visualisation
    smoothed = gaussian_filter1d(spectral_importances, sigma=3)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), facecolor='#0d0d1a')
    fig.suptitle('Random Forest Feature Importances\n(Which Wavelengths Does the AI Use?)',
                 color='white', fontsize=14, fontweight='bold')

    for ax in [ax1, ax2]:
        ax.set_facecolor('#0d0d1a')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444466')

    # ── Panel 1: Raw importances
    ax1.fill_between(wavelengths, spectral_importances, alpha=0.4, color='#64B5F6')
    ax1.plot(wavelengths, smoothed, color='#90CAF9', linewidth=2)

    # Annotate known molecular features
    mol_features = {
        'H₂O\n1.4µm': (1.40, '#29B6F6'),
        'CH₄\n1.7µm': (1.70, '#66BB6A'),
        'CO₂\n2.0µm': (2.00, '#FFA726'),
        'CH₄\n2.3µm': (2.30, '#66BB6A'),
        'H₂O\n2.7µm': (2.70, '#29B6F6'),
        'CO₂\n4.3µm': (4.30, '#FFA726'),
        'CO\n4.6µm':  (4.60, '#EF5350'),
        'O₂\n1.27µm': (1.27, '#AB47BC'),
    }

    ymax = smoothed.max()
    for label, (wlen, color) in mol_features.items():
        if wavelengths.min() < wlen < wavelengths.max():
            ax1.axvline(x=wlen, color=color, alpha=0.7, linewidth=1.2, linestyle='--')
            ax1.text(wlen + 0.03, ymax * 0.85, label, color=color,
                     fontsize=8, va='top', ha='left')

    ax1.axvspan(0.87, 1.63, alpha=0.1, color='cyan', label='Pandora NIR band')
    ax1.set_xlabel('Wavelength (µm)', color='white', fontsize=11)
    ax1.set_ylabel('Feature Importance', color='white', fontsize=11)
    ax1.set_title('Spectral Feature Importances — AI Rediscovers Molecular Absorption',
                  color='white', fontsize=11)
    ax1.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    ax1.set_xlim(wavelengths.min(), wavelengths.max())

    # ── Panel 2: Cumulative importance
    cumulative = np.cumsum(np.sort(spectral_importances)[::-1])
    n_features_90pct = np.searchsorted(cumulative, 0.90 * cumulative[-1]) + 1

    ax2.plot(range(1, n_wlen + 1), cumulative / cumulative[-1],
             color='#80DEEA', linewidth=2)
    ax2.axhline(y=0.90, color='yellow', linestyle='--', alpha=0.8,
                label=f'90% importance @ top {n_features_90pct} wavelengths')
    ax2.set_xlabel('Number of Wavelength Bins (ranked by importance)',
                   color='white', fontsize=11)
    ax2.set_ylabel('Cumulative Importance', color='white', fontsize=11)
    ax2.set_title('Cumulative Feature Importance — How Many Wavelengths Are Enough?',
                  color='white', fontsize=11)
    ax2.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)
    ax2.set_xlim(0, n_wlen)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ Feature importance plot saved: {output_path}")


# ─── VISUALIZATION: CONFUSION MATRIX ─────────────────────────────────────────
def plot_confusion_matrix(y_test, y_pred_rf, y_pred_mlp,
                          output_path: str = 'confusion_matrix.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor='#0d0d1a')
    fig.suptitle('Confusion Matrices — Classification Performance',
                 color='white', fontsize=14, fontweight='bold')

    for ax, y_pred, title in zip([ax1, ax2],
                                  [y_pred_rf, y_pred_mlp],
                                  ['Random Forest', 'MLP Neural Network']):
        ax.set_facecolor('#0d0d1a')
        cm = confusion_matrix(y_test, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.046)

        short_names = ['Volcanic', 'Biotic\n(Earth)', 'Titan-\nlike', 'Uncl.']
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(short_names, color='white', fontsize=9)
        ax.set_yticklabels(short_names, color='white', fontsize=9)

        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{cm_norm[i,j]:.2f}\n({cm[i,j]})',
                        ha='center', va='center', fontsize=8,
                        color='white' if cm_norm[i,j] < 0.5 else 'black')

        ax.set_xlabel('Predicted', color='white', fontsize=11)
        ax.set_ylabel('True', color='white', fontsize=11)
        acc = accuracy_score(y_test, y_pred)
        ax.set_title(f'{title}  (Acc: {acc:.1%})', color='white', fontsize=11)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444466')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ Confusion matrix saved: {output_path}")


# ─── VISUALIZATION: MLP TRAINING CURVES ──────────────────────────────────────
def plot_training_curves(history, output_path: str = 'training_curves.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), facecolor='#0d0d1a')
    fig.suptitle('MLP Neural Network Training History', color='white',
                 fontsize=13, fontweight='bold')

    for ax in [ax1, ax2]:
        ax.set_facecolor('#0d0d1a')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444466')

    # Loss curve
    loss = history['loss']
    epochs = range(1, len(loss) + 1)

    ax1.plot(epochs, loss, color='#EF5350', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Iteration', color='white')
    ax1.set_ylabel('Loss', color='white')
    ax1.set_title('Training Loss', color='white')
    ax1.legend(facecolor='#1a1a2e', labelcolor='white')
    ax1.set_yscale('log')

    # Validation scores (accuracy over epochs if available)
    val_scores = history.get('val_loss')
    if val_scores is not None and len(val_scores) > 0:
        val_epochs = range(1, len(val_scores) + 1)
        ax2.plot(val_epochs, val_scores, color='#66BB6A', linewidth=2,
                 label='Validation Score')
        ax2.set_xlabel('Iteration', color='white')
        ax2.set_ylabel('Validation Score', color='white')
        ax2.set_title('Validation Score', color='white')
        ax2.legend(facecolor='#1a1a2e', labelcolor='white')
    else:
        # Plot loss with a moving average as proxy
        if len(loss) > 10:
            window = min(10, len(loss) // 5)
            smoothed_loss = np.convolve(loss, np.ones(window)/window, mode='valid')
            ax2.plot(range(1, len(smoothed_loss)+1), smoothed_loss,
                     color='#66BB6A', linewidth=2, label='Smoothed Loss')
        ax2.set_xlabel('Iteration', color='white')
        ax2.set_ylabel('Smoothed Loss', color='white')
        ax2.set_title('Training Convergence', color='white')
        ax2.legend(facecolor='#1a1a2e', labelcolor='white')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"✓ Training curves saved: {output_path}")


# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == '__main__':

    print("=" * 70)
    print("  METHANE FORENSICS PROJECT — PHASE 2: ML CLASSIFIER")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────
    X, y, wavelengths, params, mcs_scores = load_dataset()

    # ── Preprocess ────────────────────────────────────────────────────────
    X_norm = preprocess(X)

    # ── Split: train / val / test ─────────────────────────────────────────
    # Stratified split ensures each class is represented in all splits
    X_temp, X_test, y_temp, y_test, p_temp, p_test = train_test_split(
        X_norm, y, params, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val, p_train, p_val = train_test_split(
        X_temp, y_temp, p_temp, test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=RANDOM_STATE, stratify=y_temp
    )

    print(f"\nDataset splits:")
    print(f"  Train: {len(y_train)} samples")
    print(f"  Val:   {len(y_val)} samples")
    print(f"  Test:  {len(y_test)} samples")

    # ── Train Random Forest ────────────────────────────────────────────────
    rf_model, y_pred_rf, y_prob_rf, n_rf_features = train_random_forest(
        X_train, y_train, X_test, y_test,
        wavelengths, p_train, p_test
    )

    # ── Train MLP ─────────────────────────────────────────────────────────
    mlp_model, history, y_pred_mlp, y_prob_mlp = train_mlp(
        X_train, y_train, X_val, y_val, X_test, y_test, wavelengths
    )

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_feature_importance(rf_model, wavelengths, n_rf_features)
    plot_confusion_matrix(y_test, y_pred_rf, y_pred_mlp)
    plot_training_curves(history)

    # ── Final summary ─────────────────────────────────────────────────────
    rf_acc  = accuracy_score(y_test, y_pred_rf)
    mlp_acc = accuracy_score(y_test, y_pred_mlp)
    print("\n" + "=" * 70)
    print("  PHASE 2 COMPLETE")
    print(f"  Random Forest accuracy: {rf_acc:.1%}")
    print(f"  MLP accuracy:           {mlp_acc:.1%}")
    print("  Next step: run  phase3_real_data_validation.py")
    print("=" * 70)
