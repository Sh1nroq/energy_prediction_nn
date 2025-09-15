import tensorflow as tf
import tensorflow.keras.layers as layers
from tensorflow.keras.optimizers import SGD

from tensorflow.keras.models import Sequential
from sklearn.preprocessing import RobustScaler

import matplotlib.pyplot as plt

import pandas as pd
import numpy as np

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

plt.rc('figure', autolayout=True)
plt.rc('axes', labelweight='bold', labelsize='large',
       titleweight='bold', titlesize=18, titlepad=10)

energy_data = pd.read_csv('/mnt/c/Users/dorov/neyronnetworkenergyvenv/data/data_energy_train.csv')

df = pd.DataFrame(energy_data)
df.dropna()
values = df['AEP_MW'].values.reshape(-1, 1)

scaler = RobustScaler()
values = scaler.fit_transform(values)

def create_sequences(values, window_size):
    X, y = [], []
    for i in range(len(values) - window_size):
        X.append(values[i:i+window_size])
        y.append(values[i+window_size])
    return np.array(X), np.array(y)

window_size = 24

X, y = create_sequences(values, window_size)

print("Форма X:", X.shape)
print("Форма y:", y.shape)

split = int(len(X) * 0.75)
train_X, test_X = X[:split], X[split:]
train_y, test_y = y[:split], y[split:]

model = Sequential([
    layers.Input(shape=(window_size, 1)),
    layers.BatchNormalization(),
    layers.LSTM(64,activation = 'relu', kernel_regularizer=tf.keras.regularizers.l2(0.001), return_sequences=True),
    layers.Dropout(0.4),
    layers.LSTM(32, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    layers.Dropout(0.4),
    layers.Dense(1)
])


model.compile(
    optimizer ='adam',
    loss = 'mse',
    metrics = ['mae']
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    patience=10,
    min_delta=0.001,
    restore_best_weights=True,
)

history = model.fit(
    train_X, train_y,
    validation_data=(test_X, test_y),
    batch_size = 64,
    epochs = 250,
    callbacks = [early_stopping]
)

model.save('/mnt/c/Users/dorov/neyronnetworkenergyvenv/data.keras')

dates = pd.to_datetime(df["Datetime"])

dates = dates[window_size:]

y_predicted = model.predict(test_X)

predicted_rescaled = scaler.inverse_transform(y_predicted)
test_y_rescaled = scaler.inverse_transform(test_y)

test_y_rescaled = test_y_rescaled.reshape(-1, 1)

test_dates = dates[split:]

plt.figure(figsize=(15,6))
plt.plot(test_dates[:200], test_y_rescaled[:200], label="Истинные значения", color="blue")
plt.plot(test_dates[:200], predicted_rescaled[:200], label="Предсказания модели", color="red")
plt.legend()
plt.title("Приближённый участок предсказаний (200 точек)")
plt.xlabel("Дата")
plt.ylabel("AEP_MW")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('comparasion_between_true_and_predicted.png')
plt.show()

history_df = pd.DataFrame(history.history)
history_df.loc[:, ['loss', 'val_loss']].plot(title="MSE")
plt.savefig('mse.png')
plt.show()

history_df.loc[:, ['mae', 'val_mae']].plot(title = 'MAE')
plt.savefig('mae.png')
plt.show()

true_values = pd.DataFrame({'test_dates':[test_dates],
                            'test_y_rescaled':[test_y_rescaled]
})

true_values.to_csv('true_values.csv', index = False)

pred_values = pd.DataFrame({'test_dates':[test_dates],
                            'predicted_rescaled':[predicted_rescaled]
})

pred_values.to_csv('predicted_values.csv', index = False)