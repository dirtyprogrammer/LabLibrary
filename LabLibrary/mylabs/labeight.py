#Implement Variational Autoencoders for image-denoising.
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense
from keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

num_pixels = 784
X_train = X_train.reshape(-1, num_pixels).astype('float32') / 255
X_test = X_test.reshape(-1, num_pixels).astype('float32') / 255

X_train_noisy = np.clip(X_train + 0.2 * np.random.normal(0, 1, X_train.shape), 0, 1)
X_test_noisy = np.clip(X_test + 0.2 * np.random.normal(0, 1, X_test.shape), 0, 1)

model = Sequential([
    Dense(500, input_dim=784, activation='relu'),
    Dense(300, activation='relu'),
    Dense(100, activation='relu'),
    Dense(300, activation='relu'),
    Dense(500, activation='relu'),
    Dense(784, activation='sigmoid')
])

model.compile(loss='mean_squared_error', optimizer='adam')

model.fit(X_train_noisy, X_train,
          validation_data=(X_test_noisy, X_test),
          epochs=2, batch_size=200)

pred = model.predict(X_test_noisy)

X_test = X_test.reshape(-1, 28, 28) * 255
noisy = X_test_noisy.reshape(-1, 28, 28) * 255
pred = pred.reshape(-1, 28, 28) * 255

for title, data in [('Original Images', X_test),
                    ('Noisy Images', noisy),
                    ('Reconstructed Images', pred)]:
    plt.figure(figsize=(20, 4))
    print(title)
    for i in range(10, 20):
        plt.subplot(2, 10, i - 9)
        plt.imshow(data[i], cmap='gray')
        if title == 'Original Images':
            plt.title(f"Label: {y_test[i]}")
    plt.show()
