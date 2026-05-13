import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---- Chargement Wine ----
wine = load_wine()
X, y = wine.data, wine.target

X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.2, random_state=42, stratify=y_trainval)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_val_norm   = scaler.transform(X_val)
X_test_norm  = scaler.transform(X_test)

print(f"Wine Quality | X_train: {X_train_norm.shape} | X_val: {X_val_norm.shape} | X_test: {X_test_norm.shape}")

# ---- Modeles ----
def build_baseline(input_dim=13, n_classes=3):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def build_l2(input_dim=13, n_classes=3, lam=0.01):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(lam)),
        keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(lam)),
        keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(lam)),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def build_dropout(input_dim=13, n_classes=3):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def build_bn_dropout(input_dim=13, n_classes=3):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(64),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=25, restore_best_weights=True
)

configs = [
    ('Baseline',             build_baseline,    []),
    ('L2 lambda=0.01',       build_l2,          []),
    ('Dropout 0.3',          build_dropout,     []),
    ('BN + Dropout + ES',    build_bn_dropout,  [early_stopping]),
]

results = {}
histories = {}
EPOCHS = 200

print(f"\nEntrainement des {len(configs)} configurations ({EPOCHS} epochs max)...")
for name, model_fn, callbacks in configs:
    tf.random.set_seed(42)
    model = model_fn()
    h = model.fit(
        X_train_norm, y_train,
        epochs=EPOCHS, batch_size=16,
        validation_data=(X_val_norm, y_val),
        callbacks=callbacks, verbose=0
    )
    _, test_acc = model.evaluate(X_test_norm, y_test, verbose=0)
    best_val = max(h.history['val_accuracy'])
    n_epochs = len(h.history['loss'])
    train_acc_final = h.history['accuracy'][-1]
    val_acc_final   = h.history['val_accuracy'][-1]
    gap = train_acc_final - val_acc_final
    results[name] = {
        'test_acc': test_acc,
        'best_val': best_val,
        'epochs': n_epochs,
        'gap': gap
    }
    histories[name] = h.history
    print(f"  {name:22s} | Test: {test_acc:.4f} | Best val: {best_val:.4f} | Epochs: {n_epochs:3d} | Gap: {gap:.4f}")

print("\n=== BILAN REGULARISATION WINE QUALITY ===")
print(f"{'Config':22s} | {'Test acc':10s} | {'Best val':10s} | {'Epochs':8s} | {'Overfitting gap'}")
print("-" * 75)
for name, r in results.items():
    print(f"{name:22s} | {r['test_acc']:.4f}     | {r['best_val']:.4f}     | {r['epochs']:5d}   | {r['gap']:.4f}")

best_config = max(results, key=lambda k: results[k]['test_acc'])
print(f"\nMeilleure configuration : {best_config} (test acc = {results[best_config]['test_acc']:.4f})")

# Graphe
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for name, h in histories.items():
    axes[0].plot(h['loss'], label=f'{name} train', alpha=0.7)
    axes[0].plot(h['val_loss'], label=f'{name} val', linestyle='--', alpha=0.7)
axes[0].set_title('Loss - Comparaison regularisation (Wine)')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].legend(fontsize=7)

names = list(results.keys())
test_accs = [results[n]['test_acc'] for n in names]
bars = axes[1].bar(range(len(names)), test_accs,
                   color=['steelblue', 'orange', 'green', 'purple'])
axes[1].set_xticks(range(len(names)))
axes[1].set_xticklabels(names, rotation=15, ha='right', fontsize=8)
axes[1].set_title('Test Accuracy par configuration (Wine)')
axes[1].set_ylabel('Accuracy')
axes[1].set_ylim(0.5, 1.0)
for i, v in enumerate(test_accs):
    axes[1].text(i, v + 0.005, f'{v:.3f}', ha='center', fontsize=8)

plt.tight_layout()
plt.savefig("phase8_regularisation_wine.png", dpi=100, bbox_inches='tight')
print("Courbes : phase8_regularisation_wine.png")
