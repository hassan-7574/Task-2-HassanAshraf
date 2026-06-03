"""
Project 2 - Data Classification Using AI
Iris flower classification with K-Nearest Neighbors.

Pipeline (IPO):
    Input   -> load the Iris dataset, scale the features
    Process -> split into train/test, train a KNN model
    Output  -> confusion matrix + precision/recall/F1
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
    f1_score,
)

# save figures to files instead of opening a window
plt.switch_backend("Agg")


# ---------------------------------------------------------------------------
# 1. Load and understand the dataset
# ---------------------------------------------------------------------------
# X = the 4 measurements, y = the species (0=setosa, 1=versicolor, 2=virginica)
X, y = load_iris(return_X_y=True)

feature_names = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
target_names = ["setosa", "versicolor", "virginica"]

# put it in a DataFrame so it is easier to read / explore
df = pd.DataFrame(X, columns=feature_names)
df["species"] = [target_names[i] for i in y]

print("Dataset shape:", df.shape)            # 150 rows, 4 features + label
print("\nFirst 5 rows:")
print(df.head())

print("\nSamples per class:")
print(df["species"].value_counts())          # should be 50 / 50 / 50 (balanced)

print("\nSummary statistics:")
print(df.describe())


# ---------------------------------------------------------------------------
# 2. Split into training and testing sets  (80% / 20%)
# ---------------------------------------------------------------------------
# shuffle + stratify so every class is represented fairly in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain size:", X_train.shape[0], " Test size:", X_test.shape[0])


# ---------------------------------------------------------------------------
# 3. Feature scaling
# ---------------------------------------------------------------------------
# KNN measures distance, so features need to be on the same scale.
# Fit the scaler on the training data only, then apply to both.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# 4. Find a good value of K (elbow method)
# ---------------------------------------------------------------------------
k_range = range(1, 21)
error_rate = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    error_rate.append(np.mean(pred != y_test))

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), error_rate, marker="o")
plt.title("Choosing K - Error Rate vs K")
plt.xlabel("K value")
plt.ylabel("Error rate")
plt.xticks(list(k_range))
plt.grid(True, alpha=0.3)
plt.savefig("elbow_plot.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved elbow_plot.png")


# ---------------------------------------------------------------------------
# 5. Train the model  (K = 5, like in the slides)
# ---------------------------------------------------------------------------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)              # FIT  - memorize the map
predictions = model.predict(X_test)      # PREDICT - apply the logic


# ---------------------------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------------------------
acc = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="weighted")

print("\n================ RESULTS ================")
print(f"Accuracy : {acc:.2f}")
print(f"F1 score : {f1:.2f}")

print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification report (precision / recall / f1):")
print(classification_report(y_test, predictions, target_names=target_names))

# save the confusion matrix as a picture too
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix - KNN (K=5)")
plt.savefig("confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved confusion_matrix.png")
