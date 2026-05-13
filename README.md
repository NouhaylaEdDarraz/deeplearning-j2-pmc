# Deep Learning - Jour 2 : Donnees Structurees

Projet PMC - Partie 2 : pipelines complets sur 3 datasets tabulaires.

## Datasets
| Dataset | Tache | Lignes | Features |
|---|---|---|---|
| California Housing | Regression | 20640 | 8 |
| Pima Diabetes | Classification binaire | 768 | 8 |
| Wine Quality | Classification multiclasse | 178 | 13 |

## Phases

| Phase | Fichier | Description |
|---|---|---|
| 1 | `phase1_pipeline_california.py` | Pipeline preprocessing California Housing |
| 2 | `phase2_baseline_regression.py` | Modele baseline regression (MAE ~0.30) |
| 3 | `phase3_tensorboard_california.py` | TensorBoard : normalise vs brut |
| 4 | `phase4_regularisation_california.py` | L2 + EarlyStopping comparaison |
| 5 | `phase5_pipeline_pima.py` | Pipeline Pima Diabetes, AUC metric |
| 6 | `phase6_kerastuner_pima.py` | Keras-Tuner RandomSearch hyperparametres |
| 7 | `phase7_batchnorm_wine.py` | Wine Quality + BatchNormalization |
| 8 | `phase8_regularisation_wine.py` | Regularisation complete Wine Quality |
| 9 | `phase9_bilan.py` | Bilan comparatif 3 datasets |

## Resultats

| Dataset | Baseline | Meilleur modele |
|---|---|---|
| California Housing | MAE ~0.30 | MAE ~0.28 (L2+ES) |
| Pima Diabetes | AUC ~0.83 | AUC ~0.85 (Dropout) |
| Wine Quality | Acc ~0.97 | Acc ~1.00 (BN+Dropout+ES) |

## Concepts cles

- **Normalisation** : prerequis indispensable (ratio MSE x165 sans normalisation)
- **Regularisation L2 + EarlyStopping** : reduit overfitting en regression
- **AUC** : metrique adaptee aux datasets desequilibres (Pima 65/35)
- **BatchNorm** : accelere la convergence, generalisation sur Wine
- **Keras-Tuner** : optimisation automatique des hyperparametres

## Installation

```bash
pip install tensorflow keras-tuner scikit-learn pandas matplotlib
```

## Usage

```bash
python phase1_pipeline_california.py
python phase2_baseline_regression.py
# ...
python phase9_bilan.py
```

> Note : si `fetch_california_housing()` echoue (pas de reseau),
> le dataset est charge depuis `california_housing.csv` (fourni dans ce repo).
