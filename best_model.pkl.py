# train_model.py (run once)
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pickle

# Example training data (replace with real WSN dataset)
X_train = np.random.rand(1000, 3)  # 3 features
y_train = np.random.choice(["Normal", "Sinkhole Attack", "Sybil Attack", "Blackhole Attack"], 1000)

model = RandomForestClassifier()
model.fit(X_train, y_train)

with open('best_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model saved as best_model.pkl")