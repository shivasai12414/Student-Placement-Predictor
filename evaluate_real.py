import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier

data = pd.read_csv("cleaned_data.csv")

features = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]

X = data[features]
y = data["placed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

print(f"Model accuracy: {model.score(X_test, y_test) * 100:.2f}%")
print(f"Baseline accuracy: {baseline.score(X_test, y_test) * 100:.2f}%")
from sklearn.metrics import confusion_matrix, classification_report

predictions = model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("Classification Report:")
print(classification_report(y_test, predictions, zero_division=0))