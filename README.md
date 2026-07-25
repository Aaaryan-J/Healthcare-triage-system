# Healthcare-triage-system
A multimodal machine learning triage model for emergency department patients across 5 acuity tiers, focusing on catching all high risk critical cases. Dataset contained 44636 patient records mixing structured vitals, patient history, and unstructured chief complaint text.

Created domain specific medical ratios including Shock Index, Pulse Pressure, Oxygenation Index, and a critical NEWS2 score flag.

Used SMOTE oversampling combined with balanced class weights strictly inside an imblearn pipeline. This guaranteed synthetic data was created only on training folds during cross validation, completely avoiding data leakage into validation or test sets.

Tested Random Forest, Logistic Regression, XGBoost, and LightGBM models on identical 5 fold splits. LightGBM won overall with 97.86% Macro Recall and 97.98% Macro F1 score while training in under 33 seconds.

### Custom Thresholding for Patient Safety
- Replaced default argmax decisions with custom safety threshold rules.
- Setting a 20% probability trigger for Level 1 critical risk drove high risk recall near 100%, completely eliminating catastrophic under triage errors.

### SHAP Model Interpretability
- Used TreeSHAP to convert the LightGBM model from a black box into an explainable system.
- Global analysis showed Glasgow Coma Scale, NEWS2 score, pain score, and mental status were the strongest drivers of acuity.

### Data Cleaning and Preprocessing
- Removed duplicate records and uninformative system ID columns.
- Handled missing data using median imputation for numerical vitals and placeholder text for notes.
- Bounded extreme physiological values to eliminate sensor noise and typos.
- Used ColumnTransformer to combine numerical scaling, categorical one hot encoding, and TFIDF text vectorization into a single automated pipeline.
