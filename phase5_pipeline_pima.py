import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import datetime
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Chargement Pima Diabetes ----
PIMA_COLS = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
             'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

pima_local = "diabetes.csv"
if os.path.exists(pima_local):
    df = pd.read_csv(pima_local)
    if 'Outcome' not in df.columns and len(df.columns) == 9:
        df.columns = PIMA_COLS
else:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    df = pd.read_csv(url, header=None, names=PIMA_COLS)

print(f"Dataset : Pima Diabetes")
print(f"Shape : {df.shape}")
print(f"Distribution classes : {df['Outcome'].value_counts().to_dict()}")
print(f"Desequilibre : {df['Outcome'].value_counts(normalize=True).round(2).to_dict()}")
print("=> Dataset desequilibre : utiliser AUC en plus de l'accuracy")

X = df.drop('Outcome', axis=1).values
y = df['Outcome'].values

X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)

print(f"\nX_train : {X_train_norm.shape} | X_val : {X_val_norm.shape} | X_test : {X_test_norm.shape}")

# ---- Modele baseline ----
def build_pima_baseline(input_dim=8):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    return model

tf.random.set_seed(42)
model = build_pima_baseline()
model.summary()

log_dir = "logs/fit/pima_baseline_" + datetime.datetime.now().strftime("%H%M%S")
tb = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

history = model.fit(
    X_train_norm, y_train,
    epochs=100, batch_size=32,
    validation_data=(X_val_norm, y_val),
    callbacks=[tb], verbose=0
)

_, test_acc, test_auc = model.evaluate(X_test_norm, y_test, verbose=0)
print(f"\nTest accuracy : {test_acc:.4f} | Test AUC : {test_auc:.4f}")
print(f"(Baseline aleatoire serait ~65% accuracy, ~0.5 AUC sur ce dataset desequilibre)")

# Diagnostic overfitting
train_acc_final = history.history['accuracy'][-1]
val_acc_final   = history.history['val_accuracy'][-1]
gap = train_acc_final - val_acc_final
print(f"\nTrain acc : {train_acc_final:.4f} | Val acc : {val_acc_final:.4f} | Gap : {gap:.4f}")
if gap > 0.05:
    print("=> Overfitting detecte -> regularisation necessaire (phase6)")
else:
    print("=> Pas d'overfitting significatif")

# Graphes
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(history.history['loss'], label='train')
axes[0].plot(history.history['val_loss'], label='val')
axes[0].set_title('Loss (Pima Baseline)'); axes[0].legend()
axes[1].plot(history.history['accuracy'], label='train')
axes[1].plot(history.history['val_accuracy'], label='val')
axes[1].set_title('Accuracy (Pima Baseline)'); axes[1].legend()
axes[2].plot(history.history['auc'], label='train')
axes[2].plot(history.history['val_auc'], label='val')
axes[2].set_title('AUC (Pima Baseline)'); axes[2].legend()
plt.tight_layout()
plt.savefig("phase5_pima_baseline.png", dpi=100, bbox_inches='tight')
print("Courbes : phase5_pima_baseline.png")
