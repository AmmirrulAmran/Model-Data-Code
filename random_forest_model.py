import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ── Load Data ──────────────────────────────────────────────────────────────────
# Edit the filepath to your personal need so that the algorithm can actually find it
train = pd.read_excel("C:/Users/User/Desktop/UTP/UG/2nd Year/2nd Semester/Data Sceince/Project/train.csv.xlsx")
test  = pd.read_excel("C:/Users/User/Desktop/UTP/UG/2nd Year/2nd Semester/Data Sceince/Project/test.csv.xlsx")


TARGET = 'NObeyesdad_enc'

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]
X_test  = test.drop(columns=[TARGET])
y_test  = test[TARGET]

# ── Train Model ────────────────────────────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────────────────────────
predictions = model.predict(X_test)
accuracy    = accuracy_score(y_test, predictions)

print("=" * 50)
print("        RANDOM FOREST — Results")
print("=" * 50)
print(f"  Overall Accuracy : {accuracy:.2%}")
print(f"  n_estimators     : 100")
print(f"  Training samples : {len(train)}")
print(f"  Test samples     : {len(test)}")
print("=" * 50)
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))
