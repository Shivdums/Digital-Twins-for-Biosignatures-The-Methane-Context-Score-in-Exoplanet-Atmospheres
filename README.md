# Digital Twins for Biosignatures: The Methane Context Score

## 🚀 The Challenge: Life or Volcano?
With the James Webb Space Telescope (JWST), we can now detect methane in the atmospheres of exoplanets over 100 light years away. While methane is a strong potential biosignature (on Earth, 95% is biological), it is also produced by geological sources like volcanoes and hydrothermal vents. 

The challenge for the next decade of astrobiology is distinguishing between **biotic** and **abiotic** methane.

## 🧠 Our Solution: Why AI Needs Physics
We built a **Digital Twin** framework that generates synthetic transmission spectra across four atmospheric classes: Volcanic/Abiotic, Biotic (Earth-like), Titan-like, and Cloudy/Unclassified. 

We trained a Random Forest classifier on this digital twin, which achieved 100% accuracy and successfully re-discovered the critical molecular absorption bands (CH₄ at 2.3µm, CO at 4.6µm). 

**However, we discovered a critical flaw**—traditional Machine Learning struggles heavily with **Covariate Shift** when applied to real, noisy JWST data. The AI models become hyper-fixated on the clean shapes of synthetic training spectra and fail to generalize to the realities of actual observations.

To solve this, we developed the **Methane Context Score (MCS)**. 

### The Methane Context Score (MCS)
The MCS is a novel, physics-based, interpretable metric (0 to 1) that evaluates the chemical context surrounding a methane detection, succeeding precisely where black-box AI fails:
1. **CH₄/CO Ratio**: Penalizes environments where CO is abundant alongside CH₄ (a volcanic signature).
2. **Disequilibrium**: Rewards the simultaneous presence of CH₄ and O₂/H₂O (a strong biosignature).
3. **Volcanic Penalty**: Identifies and penalizes SO₂ (a definitive sign of active magma degassing).

## 🔬 Results on Real JWST Observations
We validated our pipeline on real telescope data and VPL atmospheric models:

1. **WASP-39b (Real JWST)**: A hot Jupiter at ~1100K with confirmed SO₂. 
   * **Result:** **MCS = 0.010**. Our model correctly identifies this as strongly **Abiotic**.
2. **Earth-like (Proxima Cen b Digital Twin)**: Our positive control.
   * **Result:** **MCS = 0.985**. Our model correctly identifies the severe chemical disequilibrium as highly **Biotic**.
3. **K2-18b (Real JWST)**: The most debated habitable-zone sub-Neptune known today.
   * **Result:** **MCS = 0.566**. Our model classifies this as scientifically **Ambiguous**, perfectly mapping to the current academic consensus that the methane origin is unresolved.

---

## 💻 How to Run the Pipeline

This project is completely self-contained and runs on a standard laptop in under 5 minutes without the need for heavy GPU compute or proprietary datasets.

### Prerequisites
Make sure you have Python installed, then install the required packages:
```bash
pip install numpy scipy pandas scikit-learn matplotlib joblib
Execution Sequence
Run the three phases in exact sequence:

1. Generate the Digital Twin Dataset

bash
python phase1_spectrum_generator.py
Generates 1000 synthetic spectra and saves synthetic_dataset.npz.

2. Train the Machine Learning Classifier

bash
python phase2_ml_classifier.py
Trains the Random Forest and MLP networks, generating feature importance and confusion matrices.

3. Validate on Real Data

bash
python phase3_real_data_validation.py
Applies the model and the Methane Context Score to real JWST spectral data for WASP-39b and K2-18b.

📊 Conclusion
Black-box AI models trained on synthetic digital twins face severe limitations when transitioning to real, noisy telescope data due to covariate shift. The Methane Context Score bridges this gap. By deriving a metric grounded in physics and chemical disequilibrium rather than statistical shape matching, we have provided a transparent and robust tool for the next frontier of exoplanet life detection.


