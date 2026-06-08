import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("transactions.csv")

# Convert text to numbers
encoder = LabelEncoder()

data["Location"] = encoder.fit_transform(data["Location"])
data["Online"] = encoder.fit_transform(data["Online"])
data["TransactionType"] = encoder.fit_transform(data["TransactionType"])
data["Fraud"] = encoder.fit_transform(data["Fraud"])

# Features and target
X = data.drop("Fraud", axis=1)
y = data["Fraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# New transaction prediction
new_transaction = [[9000, 0, 1, 2]]

result = model.predict(new_transaction)

if result[0] == 1:
    print("Fraudulent Transaction")
else:
    print("Legitimate Transaction")