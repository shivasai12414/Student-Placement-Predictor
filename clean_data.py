import pandas as pd

data = pd.read_csv("Placement_Data_Full_Class.csv")

data = data.drop(columns=["sl_no", "salary"])

data["placed"] = data["status"].map({
    "Placed": 1,
    "Not Placed": 0
})

data = data.drop(columns=["status"])

data.to_csv("cleaned_data.csv", index=False)

print("Cleaned dataset saved!")
print(data.head())