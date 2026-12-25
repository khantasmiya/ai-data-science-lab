"""Decision tree classification, with a check for target leakage."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

data = {
    "Experience_Years": [2, 5, 3, 8, 1, 6, 4, 10, 7, 2, 9, 3, 5, 1, 6, 8, 4, 7, 2, 11, 5, 3, 9, 4, 1, 7, 6, 2, 8, 5, 10, 3, 4, 6, 2, 9, 7, 1, 5, 8, 3, 6, 11, 4, 7, 2, 9, 5, 1, 8, 6, 3, 10, 4, 7, 2, 5, 9, 6],
    "Training_Hours": [20, 35, 28, 45, 15, 40, 30, 50, 38, 18, 48, 25, 32, 12, 42, 46, 27, 36, 16, 52, 34, 22, 44, 29, 14, 39, 41, 19, 47, 31, 50, 24, 28, 37, 17, 45, 40, 13, 33, 43, 26, 38, 55, 30, 35, 21, 49, 32, 11, 44, 36, 23, 51, 29, 41, 18, 34, 46, 39],
    "Attendance": [82, 91, 87, 95, 68, 93, 85, 97, 90, 74, 96, 80, 89, 65, 92, 94, 84, 88, 70, 98, 91, 78, 95, 86, 63, 90, 93, 72, 97, 85, 96, 79, 83, 91, 69, 94, 89, 61, 87, 92, 81, 90, 99, 84, 88, 76, 95, 86, 64, 93, 89, 77, 98, 82, 91, 73, 85, 96, 90],
    "Projects_Completed": [4, 8, 6, 12, 2, 10, 7, 15, 9, 3, 14, 5, 8, 2, 11, 13, 6, 10, 3, 16, 9, 4, 13, 7, 2, 10, 12, 3, 14, 8, 15, 5, 6, 11, 3, 13, 9, 1, 7, 12, 6, 10, 17, 8, 11, 4, 14, 9, 2, 13, 10, 5, 16, 7, 12, 3, 8, 15, 11],
    "Performance_Score": [68, 82, 75, 91, 52, 88, 79, 95, 85, 61, 93, 70, 81, 48, 89, 92, 73, 84, 57, 97, 86, 65, 94, 77, 45, 83, 90, 59, 96, 80, 92, 69, 74, 87, 54, 91, 85, 42, 76, 88, 72, 86, 98, 79, 83, 63, 95, 81, 47, 90, 84, 67, 96, 75, 89, 55, 78, 93, 87],
    "Performance": ['Good', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good', 'Poor', 'Good', 'Good', 'Good'],
}
df = pd.DataFrame(data)
y = df["Performance"].map({"Poor": 0, "Good": 1})


def evaluate(X, label):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)
    print(label, "accuracy:", round(accuracy_score(y_test, pred), 3))
    print(classification_report(y_test, pred, target_names=["Poor", "Good"]))


# Check whether one column is driving the perfect score
print(df.groupby("Performance")["Performance_Score"].agg(["min", "max"]))
evaluate(df.drop(columns="Performance"), "With Performance_Score")
evaluate(df.drop(columns=["Performance", "Performance_Score"]), "Without Performance_Score")
