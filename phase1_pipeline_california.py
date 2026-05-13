import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Scaler doit etre fitte sur X_train UNIQUEMENT (option b : split PUIS fit).
# Si on fitte sur X entier avant le split, les stats du test "contaminent"
# la normalisation -> data leakage -> resultats trop optimistes.

CAL_FEATURES = ['MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude']
try:
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    feature_names = list(housing.feature_names)
except Exception:
    df_cal = pd.read_csv("california_housing.csv")
    X = df_cal[CAL_FEATURES].values
    y = df_cal['MedHouseVal'].values
    feature_names = CAL_FEATURES

print(f"Dataset : California Housing")
print(f"Shape X : {X.shape} | Shape y : {y.shape}")
print(f"Features ({len(feature_names)}) : {feature_names}")

# Split 1 : train+val / test (80/20)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Split 2 : train / val (80/20 du trainval => 64/16/20 global)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.2, random_state=42
)

print(f"\nX_train shape : {X_train.shape}")
print(f"X_val shape   : {X_val.shape}")
print(f"X_test shape  : {X_test.shape}")

# Normalisation : fit UNIQUEMENT sur X_train
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)

print(f"\nX_train_norm mean (par feature) : {X_train_norm.mean(axis=0).round(3)}")
print(f"X_train_norm std  (par feature) : {X_train_norm.std(axis=0).round(3)}")
print(f"\nX_test_norm  mean (par feature) : {X_test_norm.mean(axis=0).round(3)}")
print("=> X_test mean != 0 : preuve d'absence de data leakage (si on fittait sur X entier, ce serait proche de 0)")

# Adversarial : donnees aberrantes
X_extreme = np.array([[99999, -99999, 0, 0, 0, 0, 37.0, -120.0]])
X_extreme_norm = scaler.transform(X_extreme)
print(f"\n[Adversarial] X_extreme normalise :")
for fname, val in zip(feature_names, X_extreme_norm[0]):
    print(f"  {fname:20s} : {val:.2f}")
print("=> Valeurs extremes = inputs hors distribution -> le modele sera confiant mais faux en prod")
