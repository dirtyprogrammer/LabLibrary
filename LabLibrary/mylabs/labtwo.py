#Design a deep NN, optimize the network with GradientDescent, and optimize the same with Stochastic gradient descent(SGD).
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, optimizers

np.random.seed(42)
tf.random.set_seed(42)

X = np.random.randn(1000, 10)
y = np.random.randn(1000, 1)

def create_model():
    return tf.keras.Sequential([
        tf.keras.layers.Dense(50, activation='relu', input_shape=(10,)),
        tf.keras.layers.Dense(20, activation='relu'),
        tf.keras.layers.Dense(1)
    ])

def train(model, optimizer, name):
    model.compile(optimizer=optimizer, loss='mean_squared_error')
    history = []
    for i in range(50):
        h = model.fit(X, y, batch_size=32, epochs=1, verbose=0, shuffle=True)
        loss = h.history['loss'][0]
        history.append(loss)
        print(f"Epoch {i+1}/50 - {name} - Loss: {loss:.4f}")
    return history

sgd = train(create_model(), tf.keras.optimizers.SGD(0.01), 'SGD')
adam = train(create_model(), tf.keras.optimizers.Adam(0.001), 'Adam')

plt.figure(figsize=(8, 5))
plt.plot(range(1, 51), sgd, label='SGD', color='blue')
plt.plot(range(1, 51), adam, label='Adam', color='orange')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('SGD vs Adam Optimizer: Loss Comparison')
plt.legend()
plt.grid(True)
plt.show()
