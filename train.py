# ============================================================
# train.py - imdb movie review sentiment classification (topic 1)
# deep learning course design
# 深度学习课程设计
# ============================================================
# source & reference:
# - dataset: imdb movie reviews, built-in in keras
#   original paper: maas et al. (2011), learning word vectors for sentiment analysis, acl 2011
#   dataset page: https://ai.stanford.edu/~amaas/data/sentiment/
#   keras docs: https://keras.io/api/datasets/imdb/
# - code pattern: based on official tensorflow tutorial "text classification with keras"
#   https://www.tensorflow.org/tutorials/keras/text_classification
# ============================================================

import sys
import tensorflow as tf
import numpy as np
import matplotlib
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt

# print library versions so the environment is recorded for the report
print("Python:", sys.version)
print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)

# load imdb dataset from keras, built-in so no manual download needed
# 50,000 reviews total (25,000 train + 25,000 test), label 1 = positive, 0 = negative
# why num_words=10000: full vocab is 88k, keeping all would make embedding too big and slow on cpu
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=10000)

# check size and shape first before building the model
print("Train data count :", len(x_train))
print("Test data count  :", len(x_test))
print("Shape x_train    :", x_train.shape)
print("Shape x_test     :", x_test.shape)
print("First 10 labels  :", y_train[:10])

# reviews have different lengths, so pad or cut to 200 tokens for uniform input shape
# why 200: main sentiment is usually in first 200 words and training stays fast on cpu
MAXLEN = 200
x_train = pad_sequences(x_train, maxlen=MAXLEN)
x_test  = pad_sequences(x_test,  maxlen=MAXLEN)

print("After padding:")
print("x_train shape:", x_train.shape)
print("x_test shape :", x_test.shape)

# build sequential model for binary text classification
# why Input with shape MAXLEN: needed in tf 2.21 and keras 3, otherwise summary shows 0 params
model = tf.keras.Sequential([
    tf.keras.Input(shape=(MAXLEN,)),

    # embedding turns word id into 64-dim dense vector to capture word meaning
    tf.keras.layers.Embedding(10000, 64),

    # average all word vectors into one vector, faster than lstm on cpu
    tf.keras.layers.GlobalAveragePooling1D(),

    # dense 32 with relu to learn non-linear patterns
    tf.keras.layers.Dense(32, activation='relu'),

    # dropout 30% to reduce overfitting
    tf.keras.layers.Dropout(0.3),

    # sigmoid output probability 0-1, >=0.5 positive, <0.5 negative
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# compile with adam + binary crossentropy because this is a 2-class problem
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# train 10 epochs with batch 128, hold out 20% of train data (5,000 reviews) for validation
# why batch 128: practical on cpu, fast enough and not too heavy on ram
history = model.fit(x_train, y_train,
                    epochs=10, batch_size=128, validation_split=0.2)

# evaluate on 25,000 unseen test reviews to get final accuracy
loss, acc = model.evaluate(x_test, y_test)
print(f"\nTest Loss: {loss:.4f} | Test Accuracy: {acc:.4f}")

# plot accuracy curve to check when validation accuracy stops improving (overfitting sign)
plt.figure()
plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.title('Training vs Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_curve.png', dpi=150)
plt.close()

# plot loss curve: if val loss rises while train loss drops, overfitting is happening
plt.figure()
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_curve.png', dpi=150)
plt.close()

print("Curves saved: accuracy_curve.png, loss_curve.png")

# save model in native .keras format
model.save('model.keras')
print("Model saved as model.keras")
print("DONE.")