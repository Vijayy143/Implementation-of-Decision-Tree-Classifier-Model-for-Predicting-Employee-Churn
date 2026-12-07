# Implementation-of-Decision-Tree-Classifier-Model-for-Predicting-Employee-Churn

## AIM:
To write a program to implement the Decision Tree Classifier Model for Predicting Employee Churn.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Import the required libraries (pandas, scikit-learn) and load the `Employee.csv` dataset.
2. Preprocess the data: check for null values and encode the categorical column `salary` using `LabelEncoder`.
3. Select the features (x) and the target `left` (y), then split the data into training and testing sets.
4. Train a `DecisionTreeClassifier` on the training data, predict on the test data, and evaluate the model using accuracy (and predict churn for a new employee).

## Program:

```python
"""
Program to implement the Decision Tree Classifier Model for Predicting Employee Churn.
Developed by: VIJAY ANAND P
RegisterNumber: 212224250021
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv("Employee.csv")
print(data.head())
data.info()
print(data.isnull().sum())
print(data["left"].value_counts())

# Encode the categorical column
le = LabelEncoder()
data["salary"] = le.fit_transform(data["salary"])
print(data.head())

# Features and target
x = data[["satisfaction_level", "last_evaluation", "number_project",
          "average_montly_hours", "time_spend_company", "Work_accident",
          "promotion_last_5years", "salary"]]
y = data["left"]

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=100)

# Train the model
dt = DecisionTreeClassifier(criterion="entropy")
dt.fit(x_train, y_train)

# Predict and evaluate
y_pred = dt.predict(x_test)
accuracy = metrics.accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Predict for a new employee
print("Prediction:", dt.predict([[0.5, 0.8, 9, 260, 6, 0, 1, 2]]))

# Visualize the tree
plt.figure(figsize=(18, 10))
plot_tree(dt, feature_names=x.columns, class_names=["Stayed", "Left"], filled=True)
plt.show()
```

## Output:
<img width="1043" height="570" alt="image" src="https://github.com/user-attachments/assets/4fc598b2-d7ee-44d6-8aa1-2ebf30e5c7d6" />

## Result:
Thus the program to implement the Decision Tree Classifier Model for Predicting Employee Churn is written and verified using python programming.
