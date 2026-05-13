import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Preprocessing ----
CAL_FEATURES = ['MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude']
try:
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
except Exception:
    df_cal = pd.read_csv("california_housing.csv")
    X = df_cal[CAL_FEATURES].values
    y = df_cal['MedHouseVal'].values
X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)


def build_baseline(input_dim=8):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def build_l2(input_dim=8, lam=0.01):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(lam)),
        keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(lam)),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=20, restore_best_weights=True
)

configs = [
    ('Baseline',             build_baseline, []),
    ('L2 lambda=0.01',       lambda: build_l2(lam=0.01), []),
    ('L2 + EarlyStopping',   lambda: build_l2(lam=0.01), [early_stopping]),
]

results = {}
histories = {}
print("Entrainement des 3 configurations (200 epochs max)...")

for name, model_fn, callbacks in configs:
    tf.random.set_seed(42)
    model = model_fn()
    log_dir = f"logs/fit/cal_{name.replace(' ', '_').replace('=', '')}_{datetime.datetime.now().strftime('%H%M%S')}"
    tb = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=0)
    h = model.fit(
        X_train_norm, y_train,
        epochs=200, batch_size=32,
        validation_data=(X_val_norm, y_val),
        callbacks=[tb] + callbacks, verbose=0
    )
    _, test_mae = model.evaluate(X_test_norm, y_test, verbose=0)
    best_val = min(h.history['val_loss'])
    n_epochs = len(h.history['loss'])
    train_loss_final = h.history['loss'][-1]
    val_loss_final   = h.history['val_loss'][-1]
    gap = train_loss_final - val_loss_final
    results[name] = {'test_mae': test_mae, 'best_val': best_val, 'epochs': n_epochs, 'gap': gap}
    histories[name] = h.history
    print(f"{name:25s} | MAE test: {test_mae:.4f} | val_loss min: {best_val:.4f} | epochs: {n_epochs} | gap: {gap:.4f}")

print("\n=== BILAN REGULARISATION CALIFORNIA HOUSING ===")
print(f"{'Config':25s} | {'MAE test':10s} | {'Val loss min':12s} | {'Epochs':8s} | {'Overfitting gap'}")
print("-" * 80)
for name, r in results.items():
    print(f"{name:25s} | {r['test_mae']:.4f}     | {r['best_val']:.4f}       | {r['epochs']:5d}   | {r['gap']:.4f}")

# Graphe comparatif
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, h in histories.items():
    axes[0].plot(h['loss'], label=f'{name} (train)', alpha=0.7)
    axes[0].plot(h['val_loss'], label=f'{name} (val)', linestyle='--', alpha=0.7)
axes[0].set_title('MSE Loss - comparaison regularisation')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=7); axes[0].set_ylim(0, 2)

names = list(results.keys())
maes = [results[n]['test_mae'] for n in names]
axes[1].bar(names, maes, color=['steelblue', 'orange', 'green'])
axes[1].set_title('MAE test par configuration')
axes[1].set_ylabel('MAE (centaines de milliers $)')
for i, v in enumerate(maes):
    axes[1].text(i, v + 0.005, f'{v:.4f}', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig("phase4_regularisation_california.png", dpi=100, bbox_inches='tight')
print("\nGraphe : phase4_regularisation_california.png")
