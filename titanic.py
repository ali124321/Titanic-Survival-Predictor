import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("titanic.csv")

# Data cleaning
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna("S")

# Convert categorical data to 0 and 1
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

X = df[[
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]]

y = df["Survived"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Random Forest 
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


def predict_survival():
    try:
        age = float(age_entry.get())
        fare = float(fare_entry.get())
        sibsp = int(sibsp_entry.get())
        parch = int(parch_entry.get())

        sex = 0 if gender_var.get() == "male" else 1

        embarked = {
            "S": 0,
            "C": 1,
            "Q": 2
        }[embarked_var.get()]

        pclass = int(pclass_var.get())

        passenger = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Embarked": [embarked]
        })

        prediction = model.predict(passenger)
        probability = model.predict_proba(passenger)

        if prediction[0] == 1:
            result_label.config(
                text=f"SURVIVED\nProbability: {probability[0][1] * 100:.2f}%"
            )
        else:
            result_label.config(
                text=f"DID NOT SURVIVE\nProbability: {probability[0][0] * 100:.2f}%"
            )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Please enter valid values."
        )


# GUI 
root = tk.Tk()
root.title("Titanic Survival Predictor")
root.geometry("500x750")

title = tk.Label(
    root,
    text="Titanic Survival Predictor",
    font=("Arial", 16, "bold")
)
title.pack(pady=20)

accuracy_label = tk.Label(
    root,
    text=f"Model Accuracy: {accuracy * 100:.2f}%"
)
accuracy_label.pack(pady=10)

tk.Label(root, text="Gender", font=("Arial", 11)).pack(pady=(15, 5))
gender_var = tk.StringVar(value="male")

gender_menu = ttk.Combobox(
    root,
    textvariable=gender_var,
    values=["male", "female"],
    state="readonly",
    font=("Arial", 10),
    width=30
)
gender_menu.pack(pady=(0, 10))

tk.Label(root, text="Passenger Class", font=("Arial", 11)).pack(pady=(15, 5))
pclass_var = tk.StringVar(value="3")

pclass_menu = ttk.Combobox(
    root,
    textvariable=pclass_var,
    values=["1", "2", "3"],
    state="readonly",
    font=("Arial", 10),
    width=30
)
pclass_menu.pack(pady=(0, 10))

tk.Label(root, text="Age", font=("Arial", 11)).pack(pady=(15, 5))
age_entry = tk.Entry(root, font=("Arial", 10), width=30)
age_entry.pack(pady=(0, 10))

tk.Label(root, text="Fare", font=("Arial", 11)).pack(pady=(15, 5))
fare_entry = tk.Entry(root, font=("Arial", 10), width=30)
fare_entry.pack(pady=(0, 10))

tk.Label(root, text="Siblings/Spouses (SibSp)", font=("Arial", 11)).pack(pady=(15, 5))
sibsp_entry = tk.Entry(root, font=("Arial", 10), width=30)
sibsp_entry.pack(pady=(0, 10))

tk.Label(root, text="Parents/Children (Parch)", font=("Arial", 11)).pack(pady=(15, 5))
parch_entry = tk.Entry(root, font=("Arial", 10), width=30)
parch_entry.pack(pady=(0, 10))

tk.Label(root, text="Embarked", font=("Arial", 11)).pack(pady=(15, 5))

embarked_var = tk.StringVar(value="S")

embarked_menu = ttk.Combobox(
    root,
    textvariable=embarked_var,
    values=["S", "C", "Q"],
    state="readonly",
    font=("Arial", 10),
    width=30
)
embarked_menu.pack(pady=(0, 10))

predict_button = tk.Button(
    root,
    text="Predict Survival",
    command=predict_survival,
    font=("Arial", 12, "bold"),
    padx=20,
    pady=10
)
predict_button.pack(pady=25)

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 12, "bold")
)
result_label.pack(pady=20)

root.mainloop()
