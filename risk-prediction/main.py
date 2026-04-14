import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

# Load dataset
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"]
df = pd.read_csv("diabetes.csv")

# Split data
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)
probs = model.predict_proba(X_test)

# Show results
print("\n--- Predictions ---")
for i in range(5):
    prob = probs[i][1] # probability of disease

    if prob < 0.3:
        risk = "LOW"
    elif prob < 0.7:
        risk = "MODERATE"
    else:
        risk = "HIGH"

    score = round(prob * 100, 2)

    print(f"Patient {i+1}: {risk} risk ({score}%)")
    score = round(probs[i][1]*100,2)
    print(f"Patient {i+1}: {risk} risk ({score}%)")

# Feature importance
importance = model.feature_importances_

plt.barh(X.columns, importance)
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.show()