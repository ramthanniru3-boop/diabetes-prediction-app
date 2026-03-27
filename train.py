 # ==========================
# IMPORTS
# ==========================
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, roc_curve

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv("diabetes.csv")

# 🚨 FIX: Handle invalid zeros
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols] = df[cols].replace(0, np.nan)
df.fillna(df.median(), inplace=True)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# ==========================
# SPLIT
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# SCALING
# ==========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================
# MODELS
# ==========================
models = {
    "Logistic": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True),
    "Naive Bayes": GaussianNB()
}

# ==========================
# TRAIN + COMPARE
# ==========================
best_model = None
best_score = 0

names = []
scores = []

print("Model Comparison:\n")

plt.figure()

for name, model in models.items():

    if name in ["KNN", "Logistic", "SVM"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    print(f"{name}: {acc:.4f}")

    names.append(name)
    scores.append(acc)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    plt.plot(fpr, tpr, label=name)

    if acc > best_score:
        best_score = acc
        best_model = model
        best_name = name

# ==========================
# SAVE GRAPHS
# ==========================
plt.plot([0, 1], [0, 1])
plt.legend()
plt.savefig("roc.png")
plt.close()

plt.figure()
plt.bar(names, scores)
plt.xticks(rotation=30)
plt.savefig("accuracy.png")
plt.close()

# ==========================
# FEATURE IMPORTANCE MODEL
# ==========================
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

# ==========================
# SAVE FILES
# ==========================
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("rf_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

print("\n✅ Saved successfully!")
print("Best Model:", best_name)
print("Accuracy:", best_score)