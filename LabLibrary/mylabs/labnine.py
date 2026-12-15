#Implementation of a Restricted Boltzmann Machine (RBM)that demonstrates stacking.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import BernoulliRBM

np.random.seed(42)
X = (np.random.rand(1000, 50) > 0.5).astype(int)
y = (X.sum(axis=1) > 25).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rbms = [BernoulliRBM(n_components=n, learning_rate=0.05,
        n_iter=15, random_state=42) for n in [128, 64]]

print("Starting unsupervised pretraining with RBMs...")
for i, rbm in enumerate(rbms):
    print(f"Training RBM layer {i+1}/{len(rbms)}...")
    rbm.fit(X_train)
    X_train = rbm.transform(X_train)
    X_test = rbm.transform(X_test)

print("Starting supervised fine-tuning with Logistic Regression...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}")
