import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
cols = ['id','cycle'] + \
       [f'op{i}' for i in range(1,4)] + \
       [f'sensor{i}' for i in range(1,22)]

train = pd.read_csv(
    'data/train_FD001.txt',
    sep=r'\s+',
    header=None
)

train = train.iloc[:, :26]
train.columns = cols

print(train.head())
max_cycle = train.groupby('id')['cycle'].max()

train['max_cycle'] = train['id'].map(max_cycle)

train['RUL'] = train['max_cycle'] - train['cycle']

print(train[['id','cycle','RUL']].head())
from sklearn.preprocessing import MinMaxScaler

features = train.columns.difference(
    ['id', 'cycle', 'max_cycle', 'RUL']
)

scaler = MinMaxScaler()

train[features] = scaler.fit_transform(train[features])
sequence_length = 30

X = []
y = []

for engine in train['id'].unique():

    engine_data = train[train['id'] == engine]

    for i in range(len(engine_data) - sequence_length):

        X.append(
            engine_data.iloc[
                i:i+sequence_length
            ][features].values
        )

        y.append(
            engine_data.iloc[
                i+sequence_length
            ]['RUL']
        )

X = np.array(X)
y = np.array(y)

print(X.shape)
print(y.shape)
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_val.shape)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

from tensorflow.keras import Input

model = Sequential()

model.add(
    Input(shape=(X_train.shape[1], X_train.shape[2]))
)

model.add(LSTM(100))

model.add(Dropout(0.2))

model.add(Dense(50, activation='relu'))

model.add(Dense(1))

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_data=(X_val, y_val)
)
import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend(["Training", "Validation"])

plt.savefig("training_validation_loss.png", dpi=300)
plt.close()

predictions = model.predict(X_val)

predictions = predictions.flatten()

print(predictions.shape)
print(y_val.shape)

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

mae = mean_absolute_error(
    y_val,
    predictions
)

mse = mean_squared_error(
    y_val,
    predictions
)

rmse = np.sqrt(mse)

print("MAE:", mae)
print("RMSE:", rmse)

plt.figure(figsize=(10,5))

plt.plot(
    y_val[:200],
    label="Actual"
)

plt.plot(
    predictions[:200],
    label="Predicted"
)

plt.xlabel("Samples")
plt.ylabel("RUL")
plt.title("Actual vs Predicted RUL")
plt.legend()

plt.savefig("actual_vs_predicted.png", dpi=300)
plt.close()

from sklearn.ensemble import IsolationForest

iso = IsolationForest(
    contamination=0.05,
    random_state=42
)

train['anomaly'] = iso.fit_predict(
    train[features]
)

print(train['anomaly'].value_counts())

normal = train[
    train['anomaly'] == 1
]

anomaly = train[
    train['anomaly'] == -1
]

plt.figure(figsize=(10,5))

plt.scatter(
    normal.index,
    normal['sensor2'],
    color='blue',
    s=5,
    label='Normal'
)

plt.scatter(
    anomaly.index,
    anomaly['sensor2'],
    color='red',
    s=20,
    label='Anomaly'
)

plt.xlabel("Samples")
plt.ylabel("Sensor 2")
plt.title("Isolation Forest Anomaly Detection")
plt.legend()

plt.savefig("anomaly_detection.png", dpi=300)
plt.close()

train['risk_level'] = train['RUL'].apply(
    lambda x: 'High'
    if x < 30
    else 'Medium'
    if x < 80
    else 'Low'
)

print(train['risk_level'].value_counts())

risk_counts = train['risk_level'].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    risk_counts,
    labels=risk_counts.index,
    autopct='%1.1f%%'
)

plt.title("Risk Level Distribution")

plt.savefig("risk_distribution.png", dpi=300)
plt.close()

latest_rul = train['RUL'].iloc[-1]

if latest_rul < 30:
    recommendation = "Immediate maintenance required"
elif latest_rul < 80:
    recommendation = "Schedule maintenance"
else:
    recommendation = "Normal operation"

print("Recommendation:", recommendation)
latest_rul = train['RUL'].iloc[-1]