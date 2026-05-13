import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import keras_tuner as kt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Chargement Pima ----
PIMA_COLS = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
pima_local = "diabetes.csv"
if os.path.exists(pima_local):
    df = pd.read_csv(pima_local)
    if 'Outcome' not in df.columns:
        df.columns = PIMA_COLS
else:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    df = pd.read_csv(url, header=None, names=PIMA_COLS)

X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)

# ---- HyperModel ----
def build_pima_model(hp):
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(8,)))
    model.add(keras.layers.Dense(
        units=hp.Int('units', min_value=32, max_value=256, step=32),
        activation='relu'
    ))
    if hp.Boolean('second_layer'):
        model.add(keras.layers.Dense(
            units=hp.Int('units_2', min_value=16, max_value=128, step=16),
            activation='relu'
        ))
    if hp.Boolean('dropout'):
        model.add(keras.layers.Dropout(rate=hp.Float('dropout_rate', 0.1, 0.5, step=0.1)))
    model.add(keras.layers.Dense(1, activation='sigmoid'))
    lr = hp.Choice('learning_rate', values=[1e-4, 5e-4, 1e-3, 5e-3])
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    return model

# ---- RandomSearch ----
print("Lancement du tuning (15 trials, 40 epochs chacun)...")
tuner = kt.RandomSearch(
    build_pima_model,
    objective='val_auc',
    max_trials=15,
    seed=42,
    directory='tuning_logs',
    project_name='pima_tuning',
    overwrite=True
)

tuner.search(
    X_train_norm, y_train,
    epochs=40,
    validation_data=(X_val_norm, y_val),
    verbose=0
)

# ---- Resultats ----
best_hp = tuner.get_best_hyperparameters()[0]
print("\n=== MEILLEURE CONFIGURATION ===")
print(f"  units          : {best_hp.get('units')}")
print(f"  second_layer   : {best_hp.get('second_layer')}")
if best_hp.get('second_layer'):
    print(f"  units_2        : {best_hp.get('units_2')}")
print(f"  dropout        : {best_hp.get('dropout')}")
print(f"  learning_rate  : {best_hp.get('learning_rate')}")

best_model = tuner.get_best_models(num_models=1)[0]
best_model.build(input_shape=(None, 8))
_, test_acc, test_auc = best_model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\nTest accuracy (best model) : {test_acc:.4f}")
print(f"Test AUC     (best model) : {test_auc:.4f}")

# Top 3 trials
print("\nTop 3 trials :")
for i, trial in enumerate(tuner.oracle.get_best_trials(num_trials=3)):
    score = trial.score
    print(f"  Trial {i+1} : val_auc = {score:.4f} | {trial.hyperparameters.values}")

# Retrain best config avec plus d'epochs pour evaluation finale
print("\nReentrainement du meilleur modele (100 epochs)...")
tf.random.set_seed(42)
final_model = build_pima_model(best_hp)
final_model.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_data=(X_val_norm, y_val),
    verbose=0
)
_, final_acc, final_auc = final_model.evaluate(X_test_norm, y_test, verbose=0)
print(f"Test accuracy (final) : {final_acc:.4f}")
print(f"Test AUC     (final) : {final_auc:.4f}")
