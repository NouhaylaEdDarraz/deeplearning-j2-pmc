import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
import time
import tensorflow as tf
from tensorflow import keras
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

def build_regression_model(input_dim):
    # Pas d'activation sur la couche de sortie : sigmoid bornerait les sorties entre 0 et 1
    # or les prix peuvent depasser 5 (unites : centaines de milliers de $).
    # La regression exige une sortie lineaire non bornee.
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

tf.random.set_seed(42)
model = build_regression_model(input_dim=8)
model.summary()

t0 = time.time()
history = model.fit(
    X_train_norm, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val_norm, y_val),
    verbose=0
)
elapsed = time.time() - t0

test_loss, test_mae = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\nMAE test  : {test_mae:.4f} (soit ~{test_mae*100:.0f} 000 $ d'erreur moyenne)")
print(f"Temps     : {elapsed:.1f}s")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='train_loss')
axes[0].plot(history.history['val_loss'], label='val_loss')
axes[0].set_title('MSE Loss'); axes[0].legend()
axes[1].plot(history.history['mae'], label='train_mae')
axes[1].plot(history.history['val_mae'], label='val_mae')
axes[1].set_title('MAE'); axes[1].legend()
plt.tight_layout()
plt.savefig("phase2_regression_curves.png", dpi=100, bbox_inches='tight')
print("Courbes : phase2_regression_curves.png")

# Edge case : batch_size=1 vs batch_size=full
print("\n[Edge case] batch_size=1 vs batch_size=full (5 epochs, 500 exemples) :")
for bs, name in [(1, 'bs=1 (SGD pur)'), (len(X_train_norm), 'bs=full (Batch GD)')]:
    tf.random.set_seed(42)
    m = build_regression_model(8)
    t0 = time.time()
    h = m.fit(X_train_norm[:500], y_train[:500], epochs=5, batch_size=min(bs, 500), verbose=0)
    print(f"  {name:22s} | loss ep.5 : {h.history['loss'][-1]:.4f} | temps : {time.time()-t0:.1f}s")

# Adversarial : sans normalisation
print("\n[Adversarial] Premier epoch sans normalisation vs avec :")
tf.random.set_seed(42)
m_raw = build_regression_model(8)
h_raw = m_raw.fit(X_train, y_train, epochs=3, batch_size=32, verbose=0)
print(f"  MSE ep.1 sans norm : {h_raw.history['loss'][0]:.2f}")
print(f"  MSE ep.1 avec norm : {history.history['loss'][0]:.4f}")
print(f"  => Ratio : {h_raw.history['loss'][0]/history.history['loss'][0]:.0f}x plus eleve sans normalisation")
