# Model card — MedPredict AI risk models

Each registered version also has a machine-generated card (`artifacts/models/<disease>/v<N>/card.json`,
shown on the **MLOps** page) with the exact metrics of that run. This document describes the family.

## Intended use

- **Users:** data scientists, students, researchers evaluating clinical-AI methodology.
- **Use:** demonstration of risk stratification for type 2 diabetes, cardiovascular disease,
  chronic kidney disease, hypertension and cancer from routine clinical variables.
- **Out of scope:** any diagnostic or therapeutic decision on real patients. Not CE/FDA cleared.

## Data

- Synthetic cohort (`medpredict.data.synthetic.generate_cohort`, default 8 000 patients) generated
  from latent risk equations inspired by published risk factors (age, BMI, HbA1c, blood pressure,
  lipids, eGFR via CKD-EPI 2021, smoking, family history, activity…), with MCAR missingness (~4 %)
  and injected measurement errors (~1 %), plus Weibull survival times for CVD events.
- 21 input features with LOINC codes (`medpredict/data/schema.py`).
- Split: 64 % train / 16 % calibration-validation / 20 % test, stratified on the outcome.

## Models

Candidates: Logistic Regression (elastic-net), Random Forest, XGBoost, LightGBM, CatBoost, SVM,
MLP, PyTorch tabular network. Selection by stratified k-fold AUROC; preprocessing (imputation,
scaling, encoding) is fitted inside each fold. The winner is calibrated (isotonic if ≥ 1 000
validation samples, else sigmoid).

## Metrics reported

AUROC with 95 % bootstrap CI · AUPRC · Brier score · sensitivity, specificity, PPV, NPV and F1 at
the Youden threshold · calibration curve · decision-curve net benefit · subgroup AUROC and
positive rate by sex and age group (fairness audit).

## Explainability

Global: SHAP mean |value| and permutation importance. Local: SHAP waterfall and LIME, mapped back
to clinical variables (one-hot columns aggregated).

## Imaging models

LesionNet CNN (nodule present / absent) and U-Net (lesion mask) trained on procedurally generated
CT-like phantoms with low-contrast nodules, noise and vessel confounders. Metrics: accuracy, AUROC,
Dice, IoU. Grad-CAM heat-maps for localisation. Retrain on a real public dataset before drawing
any conclusion.

## Limitations & risks

- Synthetic data cannot capture real clinical heterogeneity, measurement practices or dataset shift.
- Fairness audit limited to sex and age bands available in the data.
- Probabilities are calibrated on the synthetic distribution only; recalibrate on local data.
- Drift is monitored with PSI; retraining is weekly, promotion is manual.
