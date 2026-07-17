**Predicting Electron Repulsion Integrals with PCA + Neural Networks**

A machine learning pipeline that learns to approximate two-electron quantum chemistry calculations (ERIs) from molecular orbital descriptors — trained on methane and ethane, evaluated on unseen propane.

Built as part of an MSc internship project in computational chemistry.


**What this project does**

Electron Repulsion Integrals (ERIs) are a bottleneck in quantum chemistry: the number of integrals scales as O(N⁴) with basis set size. This project asks whether a neural network can learn a fast approximation from structural descriptors, bypassing expensive numerical integration.

Training data: CH₄ and C₂H₆ (methane + ethane), STO-3G basis set — 195,625 ERI records
Test data: C₃H₈ (propane, unseen molecule) — 140,185 ERI records
Target: eri_value — the two-electron repulsion integral (μν|λσ)


**Results**

MetricValueMAE0.0126 HartreeRMSE0.0254 HartreeR²0.384 (cross-molecule)PCA components19 (from 29 features, retaining 95.1% variance)

The model generalises meaningfully to propane — a molecule not seen during training — with an MAE of ~0.3% of the full ERI value range.


Pipeline overview

Raw CSV descriptors
      │
      ▼
Label encoding (atom symbols)
      │
      ▼
StandardScaler normalisation
      │
      ▼
PCA — 29 features → 19 components (95% variance)
      │
      ▼
Feed-forward neural network (19 → 128 → 64 → 32 → 1)
      │
      ▼
ERI prediction

All components (scaler, PCA, encoders, model weights) are serialised after training. Predicting on new molecules requires a single function call:

pythonfrom eri_nn_pipeline import predict_new
predictions = predict_new(new_dataframe)


**Repository contents**

FileDescriptioneri_nn_pipeline.pyFull end-to-end pipeline — preprocessing, PCA, model, training, evaluation, save/loadERI_Neural_Network_Report.docxMSc internship project report (10 sections, with figures)pipeline.pklSerialised scaler + PCA + encoders (generated on first run)eri_model.ptTrained PyTorch model weights (generated on first run)
<img width="920" height="539" alt="Capture" src="https://github.com/user-attachments/assets/d037d594-2d0a-4af9-baec-47eb543cbe40" />


Quickstart

bashpip install pandas numpy scikit-learn torch matplotlib

python# Train and evaluate
python eri_nn_pipeline.py

# Predict on new data
from eri_nn_pipeline import predict_new
import pandas as pd

df = pd.read_csv("new_molecule_descriptors.csv")
predictions = predict_new(df)



**Model architecture**

Input (19 PCA components)
  → Linear(128) + BatchNorm + ReLU + Dropout(0.2)
  → Linear(64)  + BatchNorm + ReLU + Dropout(0.2)
  → Linear(32)  + ReLU
  → Linear(1)   — scalar ERI output

Trained with Adam (lr=1e-3, weight decay=1e-5) and ReduceLROnPlateau scheduling over 40 epochs.

<img width="952" height="280" alt="Capture" src="https://github.com/user-attachments/assets/14c959c8-420e-4194-b048-cdcc606788d2" />

**Tech stack**


Python 3.10+
PyTorch — neural network
scikit-learn — PCA, StandardScaler, metrics
pandas / numpy — data processing
matplotlib — visualisations
PySCF — source of ERI ground-truth calculations (not included)



**Future directions**


Parse atomic coordinate columns (x, y, z) currently dropped as strings
Exploit the 8-fold permutation symmetry of ERIs for free data augmentation
Extend training to larger molecules and additional basis sets (6-31G, cc-pVDZ)
Replace tabular descriptors with graph neural network inputs
Add uncertainty quantification via MC dropout or deep ensembles



Author

MSc Computational Chemistry Internship Project
Basis set: STO-3G · Molecules: CH₄, C₂H₆, C₃H₈
