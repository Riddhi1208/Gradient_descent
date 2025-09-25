lsimport numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout
from keras.utils import to_categorical
from keras.optimizers import SGD
import matplotlib.pyplot as plt
df = pd.read_csv("loan_approval_dataset.csv")

# data preprocessing #
df.columns = df.columns.str.strip().str.lower()

columns_to_fill = {
    'no_of_dependents': 'median',
    'education': 'mode',
    'self_employed': 'mode',
    'income_annum': 'median',
    'loan_amount': 'median',
    'loan_term': 'median',
    'cibil_score': 'median',
    'residential_assets_value': 'median',
    'commercial_assets_value': 'median',
    'luxury_assets_value': 'median',
    'bank_asset_value': 'median',
}
for col, method in columns_to_fill.items():
    if method == 'median':
        df[col].fillna(df[col].median(), inplace=True)
    elif method == 'mode':
        df[col].fillna(df[col].mode()[0], inplace=True)

label_encoder = preprocessing.LabelEncoder()
df['education'] = label_encoder.fit_transform(df['education'])
df['self_employed'] = label_encoder.fit_transform(df['self_employed'])
df['loan_status'] = label_encoder.fit_transform(df['loan_status'])


X = df.drop(columns=['loan_id', 'loan_status'])
y = df['loan_status']

# Train-test split #
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

num_labels = len(np.unique(y))
y_train = to_categorical(y_train, num_labels)
y_test = to_categorical(y_test, num_labels)


X_train = X_train.astype('float32') / X_train.max()
X_test = X_test.astype('float32') / X_test.max()

# Designing model #
hidden_units = 128
dropout = 0.3
input_size = X_train.shape[1]

sgd_optimizer = SGD(learning_rate=0.01) # using stochastic gradient descent

model = Sequential()
model.add(Dense(hidden_units, input_dim=input_size, activation='relu'))
model.add(Dropout(dropout))
model.add(Dense(hidden_units, activation='relu'))
model.add(Dropout(dropout))
model.add(Dense(num_labels, activation='softmax'))

# Compiling  model #
model.compile(loss='categorical_crossentropy', optimizer=sgd_optimizer, metrics=['accuracy'])

# Training the model and capturing history #
history = model.fit(X_train, y_train, epochs=200, batch_size=10, validation_data=(X_test, y_test))
# evaluating accuracy #
loss, acc = model.evaluate(X_test, y_test, batch_size=len(X_train))
print(f"\nTest accuracy: {acc * 100:.1f}%")

# testing sample # 
label_mapping = {0: "Not Approved", 1: "Approved"}
sample = X_test.iloc[0]  # Get the first sample 
sample = sample.astype('float32') / X_train.max()  # Normalize data


sample = np.reshape(sample.values, (1, -1))  

predicted_probabilities = model.predict(sample)
predicted_label = np.argmax(predicted_probabilities[0])

actual_label = np.argmax(y_test[0])

predicted_label_text = label_mapping[predicted_label]
actual_label_text = label_mapping[actual_label]

# Output results
print("Predicted probabilities:", predicted_probabilities)
print("sample:")
print(f"Actual Label: {actual_label_text}, Predicted Label: {predicted_label_text}")



# Plotting the loss function #
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss During Training')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
