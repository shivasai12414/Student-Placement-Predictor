import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

data = pd.read_csv("cleaned_data.csv")

features = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]

X = data[features]
y = data["placed"]

model = DecisionTreeClassifier(max_depth=4, random_state=42)

scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

print("Fold accuracies:", scores)
print(f"Average accuracy: {scores.mean() * 100:.2f}%")