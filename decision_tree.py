# ==========================================
# OBESITY LEVEL PREDICTION — DECISION TREE
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score

# Class label names
LABEL_MAP = {
    0: "Insufficient Weight",
    1: "Normal Weight",
    2: "Overweight L1",
    3: "Overweight L2",
    4: "Obesity T1",
    5: "Obesity T2",
    6: "Obesity T3",
}
CLASS_NAMES = [LABEL_MAP[i] for i in sorted(LABEL_MAP)]

# 1️⃣ Load Data
train = pd.read_csv("/content/drive/MyDrive/Data Science Project/train.csv")
test  = pd.read_csv("/content/drive/MyDrive/Data Science Project/test.csv")

# Convert boolean to int
bool_cols = train.select_dtypes(include="bool").columns
train[bool_cols] = train[bool_cols].astype(int)
test[bool_cols]  = test[bool_cols].astype(int)

X_train = train.drop("NObeyesdad_enc", axis=1)
y_train = train["NObeyesdad_enc"]
X_test  = test.drop("NObeyesdad_enc", axis=1)
y_test  = test["NObeyesdad_enc"]

# 2️⃣ Train Model
dt = DecisionTreeClassifier(max_depth=8, random_state=42)
dt.fit(X_train, y_train)

# 3️⃣ Evaluate
y_pred   = dt.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
cv_score = cross_val_score(dt, X_train, y_train, cv=5).mean()
# Add results similar to KNN format
print("=" * 50)
print("         Decision Tree — Results")
print("=" * 50)
print(f"  Overall Accuracy : {accuracy * 100:.2f}%")
print(f"  Training samples : {len(train)}")
print(f"  Test samples     : {len(test)}")
print("=" * 50)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("CV Accuracy:",  round(cv_score * 100, 2),  "%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

# 4️⃣ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(9, 7))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(ticks=range(7), labels=CLASS_NAMES, rotation=35, ha="right")
plt.yticks(ticks=range(7), labels=CLASS_NAMES)
plt.colorbar()
plt.tight_layout()
plt.show()
# 5️⃣ Feature Importance (For All Features)
importances = pd.Series(dt.feature_importances_, index=X_train.columns)

# Display feature importance for all features
print("Feature Importances:")
print(importances.sort_values(ascending=False))

# Plot the top 10 most important features
importances.sort_values(ascending=False).head(10).plot(kind="bar")
plt.title("Top 10 Feature Importances")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()