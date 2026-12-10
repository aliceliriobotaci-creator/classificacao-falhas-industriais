# Industrial Failure Classification with Machine Learning

[Versão em português](README.md)

Data Science project applied to Mechanical Engineering: classification of operating conditions associated with machine failures, using the **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository).

**Important:** the dataset is **synthetic**, created to simulate industrial conditions. The results do not represent real measurements from a factory. The model **classifies** operating conditions; it does not predict failures in advance.

**Note:** the notebooks, code and comments are written in Portuguese.

## Context
In industrial maintenance, an undetected failure can cause unplanned downtime and equipment damage, while a false alarm leads to an unnecessary inspection. The challenge is to detect as many failures as possible while keeping false alarms under control, in a scenario where failures are rare (3.39% of the conditions).

## Objectives
- Classify failure occurrence (`Machine failure`) from operating variables.
- Compare Logistic Regression, Decision Tree and Random Forest against a minimum baseline (DummyClassifier).
- Interpret the most important variables from a Mechanical Engineering perspective.

## Data
- **Source:** [AI4I 2020 Predictive Maintenance Dataset (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Size:** 10,000 conditions, 14 columns, no missing values or duplicates.
- **Features:** product type (L, M, H), air temperature [K], process temperature [K], rotational speed [rpm], torque [N·m] and tool wear [min].
- **Physics-based derived features:** temperature difference [K], power [W] and strain = tool wear × torque [min·N·m].
- **Target:** `Machine failure` (339 failures, 3.39%).
- **Excluded from the model:** `UDI` and `Product ID` (identifiers), and TWF, HDF, PWF, OSF and RNF (failure modes that make up the target and would cause data leakage).

![Class distribution](figuras/distribuicao_classes.png)

## Technologies
Python 3.15 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · JupyterLab · Git/GitHub

## Methodology
The project follows **CRISP-DM**:

1. **Business understanding:** an undetected failure is worse than a false alarm. Success criterion defined before the experiments: compare models by PR-AUC and choose the threshold with the highest recall that keeps precision ≥ 0.5.
2. **Data understanding:** exploratory analysis. Failures follow physical thresholds (heat dissipation, power and overstrain zones), not linear relationships.
3. **Preparation:** stratified 80/20 split before any fitting; preprocessing (one-hot encoding of `Type`, standardization of numeric features) inside a `Pipeline` to prevent leakage.
4. **Modeling:** stratified cross-validation (5 folds) on the training set; hyperparameter tuning with `GridSearchCV` for all models; comparison by **nested** cross-validation to avoid selection bias.
5. **Evaluation:** threshold chosen with out-of-fold predictions on the training set; test set used only once.
6. **Deployment:** limited to this documentation.

## Results

**Nested cross-validation (training set):**

| Model | PR-AUC (mean ± std) |
|---|---|
| Dummy | 0.034 ± 0.000 |
| Logistic Regression | 0.501 ± 0.031 |
| Decision Tree | 0.892 ± 0.028 |
| Random Forest | 0.901 ± 0.022 |

**Test set (2,000 conditions, 68 failures):**

| Model | Accuracy | Precision | Recall | F1 | PR-AUC | Failures detected | False alarms |
|---|---|---|---|---|---|---|---|
| Dummy | 0.966 | 0.000 | 0.000 | 0.000 | 0.034 | 0 | 0 |
| Logistic Regression | 0.966 | 0.508 | 0.485 | 0.496 | 0.464 | 33 | 32 |
| Decision Tree | 0.934 | 0.333 | 0.941 | 0.492 | 0.871 | 64 | 128 |
| **Random Forest** | 0.966 | 0.500 | 0.882 | **0.638** | **0.896** | 60 | 60 |

Accuracy is the same (0.966) for the Dummy, which detects no failures, and for the Random Forest, which detects 88% of them. With rare failures, accuracy does not distinguish between models.

![Precision-Recall curve](figuras/curva_precision_recall.png)

![Confusion matrices](figuras/matrizes_confusao.png)

**Classification of each test condition (tool wear × torque):**

![Classification by model](figuras/classificacao_desgaste_torque.png)

**Feature importance (Random Forest):**

![Feature importance](figuras/importancia_variaveis.png)

## Conclusions
- **Best performance:** Random Forest, with the highest F1 (0.638) and the highest test PR-AUC (0.896), meeting the minimum precision of 0.5.
- **Most failures detected:** Decision Tree (64 of 68), at the cost of 128 false alarms and a precision of 0.333.
- **Most important features (permutation importance):** rotational speed, temperature difference, strain and power, associated with the heat dissipation, overstrain and power failure modes.
- **Failures missed by the Random Forest:** 8, of which 6 are tool wear failures (TWF) and 2 have no failure mode recorded. Heat dissipation, power and overstrain failures were 100% detected on the test set.
- **Association is not causation:** the important features match the rules of the synthetic data generator; this does not prove physical mechanisms.

## Limitations
- Synthetic dataset with exact failure rules: performance on real data would be lower.
- No time dimension: failures cannot be predicted in advance.
- Inconsistent labels in the dataset (18 conditions with RNF but no failure; 9 failures with no failure mode recorded).
- TWF failures are hard to detect: they occur at a random point between 200 and 240 min of tool wear.
- Test set with 68 failures: each failure more or less changes recall by about 1.5 percentage points.
- The minimum precision of 0.5 is a qualitative criterion, without real costs.

## What a real deployment would require
- Real sensor data, with time history of the same machine, to predict failures in advance.
- Real costs of downtime, inspection and tool replacement, to choose the threshold by cost.
- Continuous performance monitoring after deployment.
- For tool wear failures, a preventive replacement policy would be more suitable than a classifier.

## Repository structure
```
├── data/            # dataset downloaded by the script (not versioned)
├── figuras/         # figures used in this README
├── notebooks/       # one notebook per stage
│   ├── 01_compreensao_dados.ipynb      # data understanding
│   ├── 02_analise_exploratoria.ipynb   # exploratory analysis
│   ├── 03_preparacao.ipynb             # data preparation
│   ├── 04_modelagem.ipynb              # modeling
│   ├── 05_avaliacao.ipynb              # evaluation
│   ├── 06_interpretacao.ipynb          # interpretation
│   └── 07_conclusao.ipynb              # conclusion
├── src/             # reusable code
│   ├── carregar_dados.py               # downloads the dataset
│   ├── preparacao.py                   # split, preprocessing and pipeline
│   ├── modelos.py                      # final models
│   ├── avaliacao.py                    # threshold selection
│   └── verificar_ambiente.py           # environment check
└── requirements.txt
```

## Installation and usage
Requirements: Python 3.15 and Git.

```powershell
git clone https://github.com/aliceliriobotaci-creator/classificacao-falhas-industriais.git
cd classificacao-falhas-industriais
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\verificar_ambiente.py
python src\carregar_dados.py
```

Then open the notebooks in order (01 to 07) in VS Code or JupyterLab, using the `.venv` environment as the kernel. The commands above are for Windows (PowerShell); on Linux/macOS, activate the environment with `source .venv/bin/activate`.

## Author
**Alice Lirio Botaci**: Mechanical Engineering student focused on Data Science.

[LinkedIn](https://www.linkedin.com/in/alice-l-509a372a7) · [GitHub](https://github.com/aliceliriobotaci-creator)
