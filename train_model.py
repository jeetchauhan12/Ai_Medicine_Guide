import pandas as pd
import pickle
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

# Determine the base path
base_path = os.path.dirname(os.path.abspath(__file__))

# Load dataset
print("Loading dataset...")
dataset_path = os.path.join(base_path, 'datasets/Training.csv')
dataset = pd.read_csv(dataset_path)

# Prepare data
X = dataset.drop('prognosis', axis=1)
y = dataset['prognosis']

# Encoding prognosis
print("Encoding labels...")
le = LabelEncoder()
le.fit(y)
Y = le.transform(y)

# Verify mapping consistency
print("Mapping check:")
print(f"0: {le.inverse_transform([0])[0]}")
print(f"1: {le.inverse_transform([1])[0]}")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=20)

# Train SVC
print("Training SVC model...")
svc = SVC(kernel='linear')
svc.fit(X_train, y_train)

# Save model
models_dir = os.path.join(base_path, 'models')
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

model_save_path = os.path.join(models_dir, 'svc.pkl')
print(f"Saving model to {model_save_path}...")
pickle.dump(svc, open(model_save_path, 'wb'))

print("Model trained and saved successfully.")
