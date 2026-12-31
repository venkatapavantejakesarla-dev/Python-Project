import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

np.random.seed(42)

n = 500
study_hours = np.random.randint(1, 13, n)
attendance = np.random.randint(40, 101, n)
previous_marks = np.random.randint(30, 101, n)
assignments = np.random.randint(0, 11, n)
sleep_hours = np.random.randint(4, 11, n)

final_marks = (
    study_hours * 2.5
    + attendance * 0.25
    + previous_marks * 0.35
    + assignments * 1.5
    + sleep_hours * 0.5
    - 25
    + np.random.normal(0, 8, n)
)
result = (final_marks >= 50).astype(int)

data = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignments": assignments,
    "Sleep_Hours": sleep_hours,
    "Result": result
})
print("\nStudent Dataset:")
print(data.head())

X = data.drop("Result", axis=1)
y = data["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nEnter Student Details")
study = float(input("Enter Study Hours (1-12): "))
att = float(input("Enter Attendance Percentage (40-100): "))
marks = float(input("Enter Previous Marks (30-100): "))
assign = int(input("Enter Assignments Completed (0-10): "))
sleep = float(input("Enter Sleep Hours (4-10): "))

student = pd.DataFrame(
    [[study, att, marks, assign, sleep]],
    columns=X.columns
)
student_scaled = scaler.transform(student)
prediction = model.predict(student_scaled)[0]
probability = model.predict_proba(student_scaled)[0]

print("\n===== STUDENT RESULT =====")
if prediction == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

confidence = probability[prediction] * 100
print("Prediction Confidence:", round(confidence, 2), "%")
print("==========================")