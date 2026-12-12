import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM, Bidirectional
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import imdb

num_words = 1000
maxlen = 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=num_words)

x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42
)

model = Sequential()
model.add(Embedding(input_dim=num_words, output_dim=128, input_length=maxlen))
model.add(Bidirectional(LSTM(64, return_sequences=False)))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_data=(x_val, y_val)
)

loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

word_index = imdb.get_word_index()
reverse_word_index = {value + 3: key for key, value in word_index.items()}

def decode_review(encoded_review):
    decoded_review = " ".join([
        reverse_word_index.get(i, "?")
        for i in encoded_review if i > 3
    ])
    return decoded_review

def predict_sentiment(review):
    encoded_review = [1] + [
        word_index.get(word.lower(), 0) + 3
        for word in review.split()
    ]
    encoded_review = [
        i if i < num_words else 2
        for i in encoded_review
    ]
    padded_review = pad_sequences([encoded_review], maxlen=maxlen)
    prediction = model.predict(padded_review, verbose=0)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    return sentiment

print("\nSample Sentiments:")
for i in range(5):
    review = decode_review(x_test[i])
    sentiment = predict_sentiment(review)
    print(f"Review: {review}\nPredicted Sentiment: {sentiment}\n")
    print("-" * 50)
    print(f"Actual Sentiment: {'Positive' if y_test[i] == 1 else 'Negative'}\n")