import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("student-mat.csv", sep=';')

# Create Pass column first
df["Pass"] = df["G3"].apply(lambda x: 1 if x >= 10 else 0)

# Convert categorical to numeric
df = pd.get_dummies(df, drop_first=True)

# Remove leakage columns
X = df.drop(["G1", "G2", "G3", "Pass"], axis=1)
y = df["Pass"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Evaluate
print("Accuracy:", accuracy_score(y_test, pred))

# from sklearn.ensemble import RandomForestClassifier

# rf = RandomForestClassifier(random_state=42)
# rf.fit(X_train, y_train)

# rf_pred = rf.predict(X_test)

# print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
