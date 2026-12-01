import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


data = pd.read_csv("model_comparison_students.csv")

print("Loaded dataset shape:", data.shape)

print("\nFirst five students:")
print(data.head())

print("\nMissing values:")
print(data.isna().sum())

print("\nDuplicate rows:", data.duplicated().sum())

print("\nResult distribution:")
print(data["Result"].value_counts())

features = [
    "Study_Hours",
    "Attendance_Percentage",
    "Assignment_Score",
    "Previous_Exam_Score"
]

X = data[features]
y = data["Result"].map({"Fail": 0, "Pass": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nFeatures:", features)
print("Target: Result")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nClass distribution:")
print(pd.DataFrame({
    "Train": y_train.value_counts().sort_index(),
    "Test": y_test.value_counts().sort_index()
}))


logistic_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

tree_pipeline = Pipeline([
    ("model", DecisionTreeClassifier(random_state=42))
])

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", KNeighborsClassifier(metric="euclidean"))
])

logistic_search = GridSearchCV(
    logistic_pipeline,
    {
        "model__C": [0.1, 1, 10]
    },
    cv=5,
    scoring="accuracy"
)

tree_search = GridSearchCV(
    tree_pipeline,
    {
        "model__max_depth": [3, 5, 8, None],
        "model__min_samples_leaf": [1, 3, 5]
    },
    cv=5,
    scoring="accuracy"
)

knn_search = GridSearchCV(
    knn_pipeline,
    {
        "model__n_neighbors": [3, 5, 7, 9, 11]
    },
    cv=5,
    scoring="accuracy"
)

logistic_search.fit(X_train, y_train)
tree_search.fit(X_train, y_train)
knn_search.fit(X_train, y_train)

print("\nBest model settings:")
print("Logistic Regression:", logistic_search.best_params_)
print("Logistic CV accuracy:",
      round(logistic_search.best_score_ * 100, 2), "%")

print("Decision Tree:", tree_search.best_params_)
print("Decision Tree CV accuracy:",
      round(tree_search.best_score_ * 100, 2), "%")

print("KNN:", knn_search.best_params_)
print("KNN CV accuracy:",
      round(knn_search.best_score_ * 100, 2), "%")


search_models = {
    "Logistic Regression": logistic_search,
    "Decision Tree": tree_search,
    "KNN": knn_search
}

comparison_results = []

for model_name, search_model in search_models.items():
    predictions = search_model.predict(X_test)

    comparison_results.append({
        "Model": model_name,
        "Accuracy (%)": round(
            accuracy_score(y_test, predictions) * 100, 2
        ),
        "Precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "Recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "F1-score": round(
            f1_score(y_test, predictions, zero_division=0), 3
        )
    })

    print(f"\n{model_name} confusion matrix:")
    print(confusion_matrix(y_test, predictions))

comparison_table = pd.DataFrame(comparison_results)

print("\nFinal model comparison:")
print(comparison_table.to_string(index=False))


plt.figure(figsize=(8, 5))

plt.bar(
    comparison_table["Model"],
    comparison_table["Accuracy (%)"],
    color=["steelblue", "darkorange", "seagreen"]
)

plt.title("Final Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()