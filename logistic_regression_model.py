import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── Load Data ──────────────────────────────────────────────────────────────────
# Edit the filepath to your personal need so that the algorithm can actually find it
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

TARGET = 'NObeyesdad_enc'

# ── Full train.csv features & labels ──────────────────────────────────────────
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

# ── Full test.csv features & labels ───────────────────────────────────────────
X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

# ── Train Model ────────────────────────────────────────────────────────────────
model = LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')
model.fit(X_train, y_train)

# ── Final Test on test.csv ─────────────────────────────────────────────────────
test_predictions = model.predict(X_test)
test_accuracy    = accuracy_score(y_test, test_predictions)

print("=" * 55)
print("     LOGISTIC REGRESSION — Final Test (test.csv)")
print("=" * 55)
print(f"  Overall Accuracy  : {test_accuracy:.2%}")
print(f"  solver            : lbfgs")
print(f"  max_iter          : 1000")
print(f"  Training samples  : {len(X_train)}")
print(f"  Test samples      : {len(X_test)}")
print("=" * 55)
print("\nClassification Report (test.csv):\n")
print(classification_report(y_test, test_predictions))