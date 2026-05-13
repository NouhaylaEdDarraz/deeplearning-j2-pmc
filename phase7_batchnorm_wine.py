import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Chargement Wine ----
wine = load_wine()
X, y = wine.data, wine.target
print(f"Dataset : Wine Quality (sklearn)")
print(f"Shape : {X.shape} | Classes : {np.unique(y)} ({len(np.unique(y))} classes)")
print(f"Distribution : {dict(zip(*np.unique(y, return_counts=True)))}")

X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)

print(f"X_train : {X_train_norm.shape} | X_val : {X_val_norm.shape} | X_test : {X_test_norm.shape}")

# ---- Modeles ----
def build_without_bn(input_dim=13, n_classes=3):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_with_bn(input_dim=13, n_classes=3):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dense(64),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dense(32),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


configs = [
    ('Sans BatchNorm', build_without_bn),
    ('Avec BatchNorm', build_with_bn),
]

results = {}
histories = {}
EPOCHS = 150

print(f"\nEntrainement des 2 configurations ({EPOCHS} epochs)...")
for name, model_fn in configs:
    tf.random.set_seed(42)
    model = model_fn()
    h = model.fit(
        X_train_norm, y_train,
        epochs=EPOCHS, batch_size=16,
        validation_data=(X_val_norm, y_val),
        verbose=0
    )
    _, test_acc = model.evaluate(X_test_norm, y_test, verbose=0)
    best_val = max(h.history['val_accuracy'])
    results[name] = {'test_acc': test_acc, 'best_val': best_val}
    histories[name] = h.history
    print(f"  {name:20s} | Test acc: {test_acc:.4f} | Best val acc: {best_val:.4f}")

print("\n=== BILAN BATCHNORM WINE ===")
for name, r in results.items():
    print(f"  {name:20s} | Test acc: {r['test_acc']:.4f} | Best val acc: {r['best_val']:.4f}")

# Observation
if results['Avec BatchNorm']['best_val'] > results['Sans BatchNorm']['best_val']:
    print("=> BatchNorm ameliore la convergence et la validation accuracy")
else:
    print("=> Dataset trop petit : BatchNorm n'apporte pas de gain significatif")

# Graphe
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, h in histories.items():
    axes[0].plot(h['loss'], label=f'{name} (train)', alpha=0.8)
    axes[0].plot(h['val_loss'], label=f'{name} (val)', linestyle='--', alpha=0.8)
axes[0].set_title('Loss - Sans vs Avec BatchNorm (Wine)')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=8)

for name, h in histories.items():
    axes[1].plot(h['accuracy'], label=f'{name} (train)', alpha=0.8)
    axes[1].plot(h['val_accuracy'], label=f'{name} (val)', linestyle='--', alpha=0.8)
axes[1].set_title('Accuracy - Sans vs Avec BatchNorm (Wine)')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("phase7_batchnorm_wine.png", dpi=100, bbox_inches='tight')
print("Courbes : phase7_batchnorm_wine.png")
