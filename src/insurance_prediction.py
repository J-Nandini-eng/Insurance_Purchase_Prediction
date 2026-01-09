# ================================
# Customer Insurance Purchase Prediction
# Final Year Project
# ================================

import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# 0. Ensure results folder exists
# -------------------------------
if not os.path.exists('../results'):
    os.makedirs('../results')

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("../data/Social_Network_Ads.csv")

# Features and target
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# -------------------------------
# 2. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# -------------------------------
# 3. Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 4. Define ML Models
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel='rbf'),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

accuracy_results = {}

# -------------------------------
# 5. Train & Evaluate Models
# -------------------------------
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    accuracy_results[name] = acc
    
    print("\n-------------------------------")
    print(f"Model: {name}")
    print("Accuracy:", round(acc, 4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save confusion matrix as image
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"../results/{name.replace(' ','_')}_confusion_matrix.png")
    plt.close()

# -------------------------------
# 6. Accuracy Comparison Graph
# -------------------------------
plt.figure(figsize=(8,6))
plt.bar(accuracy_results.keys(), accuracy_results.values(), color='skyblue')
plt.xticks(rotation=45)
plt.title("Accuracy Comparison of ML Models")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig('../results/accuracy_comparison.png')
plt.show()
plt.close()

# -------------------------------
# 7. Age vs Salary Scatter Plot
# -------------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(x='Age', y='EstimatedSalary', hue='Purchased', data=df, palette='Set1')
plt.title("Age vs Estimated Salary (Insurance Purchase)")
plt.savefig('../results/age_salary_scatter.png')
plt.show()
plt.close()

# -------------------------------
# 8. Best Model (Random Forest)
# -------------------------------
best_model = RandomForestClassifier(n_estimators=100)
best_model.fit(X_train, y_train)

# -------------------------------
# 9. Predictions for Given Scenarios
# -------------------------------
test_cases = np.array([
    [30, 87000],
    [40, 0],
    [40, 100000],
    [50, 0],
    [18, 0],
    [22, 600000],
    [35, 2500000],
    [60, 100000000]
])

test_cases_scaled = scaler.transform(test_cases)
predictions = best_model.predict(test_cases_scaled)

# Save predictions to CSV
pred_df = pd.DataFrame(test_cases, columns=['Age','EstimatedSalary'])
pred_df['Prediction'] = ["Will Purchase Insurance" if p==1 else "Will NOT Purchase Insurance" for p in predictions]
pred_df.to_csv("../results/predictions.csv", index=False)

print("\n--- Prediction Results ---")
print(pred_df)
print("\nPredictions saved to ../results/predictions.csv")


