import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("=" * 65)
print("  BILAN GENERAL - JOUR 2 : DONNEES STRUCTUREES")
print("=" * 65)

# ============================================================
# 1. CALIFORNIA HOUSING (Regression)
# ============================================================
print("\n[1/3] California Housing - Regression")
CAL_FEATURES = ['MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude']
try:
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing()
    X_h, y_h = housing.data, housing.target
except Exception:
    df_cal = pd.read_csv("california_housing.csv")
    X_h = df_cal[CAL_FEATURES].values
    y_h = df_cal['MedHouseVal'].values
Xtr_h, Xte_h, ytr_h, yte_h = train_test_split(X_h, y_h, test_size=0.2, random_state=42)
Xtr_h, Xv_h, ytr_h, yv_h   = train_test_split(Xtr_h, ytr_h, test_size=0.2, random_state=42)
sc_h = StandardScaler()
Xtr_h_n = sc_h.fit_transform(Xtr_h)
Xv_h_n  = sc_h.transform(Xv_h)
Xte_h_n = sc_h.transform(Xte_h)

def build_cal_baseline():
    m = keras.Sequential([
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1),
    ])
    m.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return m

def build_cal_l2():
    m = keras.Sequential([
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01)),
        keras.layers.Dense(1),
    ])
    m.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return m

es_cal = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
cal_results = {}

for label, fn, cbs in [
    ('Baseline', build_cal_baseline, []),
    ('L2+EarlyStopping', build_cal_l2, [es_cal]),
]:
    tf.random.set_seed(42)
    m = fn()
    m.fit(Xtr_h_n, ytr_h, epochs=200, batch_size=32,
          validation_data=(Xv_h_n, yv_h), callbacks=cbs, verbose=0)
    _, mae = m.evaluate(Xte_h_n, yte_h, verbose=0)
    cal_results[label] = mae
    print(f"  {label:20s} | MAE test: {mae:.4f} (~{mae*100:.0f}k$ erreur moyenne)")

# ============================================================
# 2. PIMA DIABETES (Classification binaire)
# ============================================================
print("\n[2/3] Pima Diabetes - Classification binaire")
import pandas as pd
PIMA_COLS = ['Pregnancies','Glucose','BloodPressure','SkinThickness',
             'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']
pima_local = "diabetes.csv"
if os.path.exists(pima_local):
    df = pd.read_csv(pima_local)
    if 'Outcome' not in df.columns:
        df.columns = PIMA_COLS
else:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    df = pd.read_csv(url, header=None, names=PIMA_COLS)

Xp = df.drop('Outcome', axis=1).values
yp = df['Outcome'].values
Xtr_p, Xte_p, ytr_p, yte_p = train_test_split(Xp, yp, test_size=0.2, random_state=42)
Xtr_p, Xv_p, ytr_p, yv_p   = train_test_split(Xtr_p, ytr_p, test_size=0.2, random_state=42)
sc_p = StandardScaler()
Xtr_p_n = sc_p.fit_transform(Xtr_p)
Xv_p_n  = sc_p.transform(Xv_p)
Xte_p_n = sc_p.transform(Xte_p)

def build_pima_baseline():
    m = keras.Sequential([
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    m.compile(optimizer='adam', loss='binary_crossentropy',
              metrics=['accuracy', keras.metrics.AUC(name='auc')])
    return m

def build_pima_best():
    m = keras.Sequential([
        keras.layers.Input(shape=(8,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss='binary_crossentropy',
              metrics=['accuracy', keras.metrics.AUC(name='auc')])
    return m

pima_results = {}
for label, fn in [('Baseline', build_pima_baseline), ('Best (Dropout)', build_pima_best)]:
    tf.random.set_seed(42)
    m = fn()
    m.fit(Xtr_p_n, ytr_p, epochs=100, batch_size=32,
          validation_data=(Xv_p_n, yv_p), verbose=0)
    _, acc, auc = m.evaluate(Xte_p_n, yte_p, verbose=0)
    pima_results[label] = {'acc': acc, 'auc': auc}
    print(f"  {label:20s} | Accuracy: {acc:.4f} | AUC: {auc:.4f}")

# ============================================================
# 3. WINE QUALITY (Classification multiclasse)
# ============================================================
print("\n[3/3] Wine Quality - Classification multiclasse (3 classes)")
wine = load_wine()
Xw, yw = wine.data, wine.target
Xtr_w, Xte_w, ytr_w, yte_w = train_test_split(Xw, yw, test_size=0.2, random_state=42, stratify=yw)
Xtr_w, Xv_w, ytr_w, yv_w   = train_test_split(Xtr_w, ytr_w, test_size=0.2, random_state=42, stratify=ytr_w)
sc_w = StandardScaler()
Xtr_w_n = sc_w.fit_transform(Xtr_w)
Xv_w_n  = sc_w.transform(Xv_w)
Xte_w_n = sc_w.transform(Xte_w)

def build_wine_baseline():
    m = keras.Sequential([
        keras.layers.Input(shape=(13,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(3, activation='softmax'),
    ])
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

def build_wine_best():
    m = keras.Sequential([
        keras.layers.Input(shape=(13,)),
        keras.layers.Dense(128),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dense(3, activation='softmax'),
    ])
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m

es_wine = keras.callbacks.EarlyStopping(monitor='val_loss', patience=25, restore_best_weights=True)
wine_results = {}
for label, fn, cbs in [
    ('Baseline', build_wine_baseline, []),
    ('BN+Dropout+ES', build_wine_best, [es_wine]),
]:
    tf.random.set_seed(42)
    m = fn()
    m.fit(Xtr_w_n, ytr_w, epochs=200, batch_size=16,
          validation_data=(Xv_w_n, yv_w), callbacks=cbs, verbose=0)
    _, acc = m.evaluate(Xte_w_n, yte_w, verbose=0)
    wine_results[label] = acc
    print(f"  {label:20s} | Accuracy: {acc:.4f}")

# ============================================================
# TABLEAU BILAN
# ============================================================
print("\n" + "=" * 65)
print("  TABLEAU RECAPITULATIF - JOUR 2")
print("=" * 65)
print(f"\n{'Dataset':20s} | {'Tache':15s} | {'Baseline':15s} | {'Meilleur':15s}")
print("-" * 70)

cal_base = cal_results['Baseline']
cal_best = cal_results['L2+EarlyStopping']
print(f"{'California Housing':20s} | {'Regression':15s} | MAE {cal_base:.4f}      | MAE {cal_best:.4f}")

p_base_acc = pima_results['Baseline']['acc']
p_base_auc = pima_results['Baseline']['auc']
p_best_acc = pima_results['Best (Dropout)']['acc']
p_best_auc = pima_results['Best (Dropout)']['auc']
print(f"{'Pima Diabetes':20s} | {'Binaire':15s} | AUC {p_base_auc:.4f}      | AUC {p_best_auc:.4f}")

w_base = wine_results['Baseline']
w_best = wine_results['BN+Dropout+ES']
print(f"{'Wine Quality':20s} | {'Multiclasse':15s} | Acc {w_base:.4f}      | Acc {w_best:.4f}")

print("\n=== CONCLUSIONS ===")
print("1. Normalisation : indispensable (ratio MSE x100 sans normalisation California)")
print("2. Regularisation L2 + EarlyStopping : reduit overfitting sur California")
print("3. AUC > Accuracy sur Pima (dataset desequilibre 65%/35%)")
print("4. BatchNorm + Dropout : meilleure generalisation sur Wine Quality")
print("5. Keras-Tuner : automatise la recherche des hyperparametres optimaux")

# Graphe bilan
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# California MAE
cal_labels = list(cal_results.keys())
cal_maes = list(cal_results.values())
axes[0].bar(cal_labels, cal_maes, color=['steelblue', 'green'])
axes[0].set_title('California Housing\nMAE test (regression)')
axes[0].set_ylabel('MAE (centaines de milliers $)')
for i, v in enumerate(cal_maes):
    axes[0].text(i, v + 0.002, f'{v:.4f}', ha='center', fontsize=9)

# Pima AUC
pima_labels = ['Baseline', 'Best (Dropout)']
pima_aucs = [pima_results[l]['auc'] for l in pima_labels]
axes[1].bar(pima_labels, pima_aucs, color=['steelblue', 'green'])
axes[1].set_title('Pima Diabetes\nAUC test (classification binaire)')
axes[1].set_ylabel('AUC')
axes[1].set_ylim(0.5, 1.0)
for i, v in enumerate(pima_aucs):
    axes[1].text(i, v + 0.005, f'{v:.4f}', ha='center', fontsize=9)

# Wine Accuracy
wine_labels = list(wine_results.keys())
wine_accs = list(wine_results.values())
axes[2].bar(wine_labels, wine_accs, color=['steelblue', 'green'])
axes[2].set_title('Wine Quality\nAccuracy test (multiclasse)')
axes[2].set_ylabel('Accuracy')
axes[2].set_ylim(0.5, 1.0)
for i, v in enumerate(wine_accs):
    axes[2].text(i, v + 0.005, f'{v:.4f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig("phase9_bilan.png", dpi=100, bbox_inches='tight')
print("\nGraphe bilan : phase9_bilan.png")
print("\n=> Projet Jour 2 termine. Tous les concepts cles sont valides.")
