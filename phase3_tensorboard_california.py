import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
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


def build_regression_model(input_dim=8):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def train_with_tensorboard(X_tr, y_tr, X_v, y_v, run_name, epochs=80):
    # Horodatage : garantit que chaque run a son propre dossier de logs
    log_dir = f"logs/fit/{run_name}_" + datetime.datetime.now().strftime("%H%M%S")
    tb_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    tf.random.set_seed(42)
    model = build_regression_model(input_dim=8)
    model.fit(X_tr, y_tr,
              validation_data=(X_v, y_v),
              epochs=epochs, batch_size=32,
              callbacks=[tb_callback], verbose=0)
    final_val_loss = model.evaluate(X_v, y_v, verbose=0)[0]
    print(f"Run '{run_name}' termine. Val loss finale : {final_val_loss:.4f} | Logs : {log_dir}")
    return model


# Run 1 : donnees normalisees (convergence attendue)
model_norm = train_with_tensorboard(
    X_train_norm, y_train, X_val_norm, y_val,
    run_name="california_norm"
)

# Run 2 : donnees brutes (gradients desequilibres, divergence attendue)
model_raw = train_with_tensorboard(
    X_train, y_train, X_val, y_val,
    run_name="california_raw"
)

print("\nPour visualiser dans TensorBoard :")
print("  tensorboard --logdir=logs/fit")
print("  Puis ouvrir http://localhost:6006")
print("\nObservation attendue dans l'onglet Scalars :")
print("  - california_norm  : val_loss descend proprement (convergence)")
print("  - california_raw   : val_loss explose ou oscille (gradients desequilibres)")
print("  => Meme architecture, meme optimiseur, seule la normalisation change")
# Conclusion : on tombe en scenario (a) pour norm, scenario (d) pour raw
# => La normalisation est un prerequis indispensable, pas une option
