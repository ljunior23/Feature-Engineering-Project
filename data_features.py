"""
    Objective
        Perform end-to-end feature engineering, model evaluation and hyperparameter tuning on dataset
    Task
        1. Perform Feature Engineering
        2. Train and Evaluate Models
        3. Apply Grid Search for Hyperparameter Tuining
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# Load Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Display datasets information
print("Dataset Information")
print(df.info())
print(df.head())

# Select relevant features
df = df[['Pclass', 'Sex', 'Age', 'Fare','Embarked', 'Survived']]

# Check missing values
print(df.isnull().sum())

# Handle missing values
df.fillna({'Age':df['Age'].median()}, inplace=True)
df.fillna({'Embarked': df['Embarked'].mode()[0]}, inplace=True)


# Dfine features and Target 
X = df.drop(columns=['Survived'])
y = df['Survived']

# Apply feature scaling and encoding
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Age', 'Fare']),
        ('cat', OneHotEncoder(), ['Pclass', 'Sex', 'Embarked'])
    ]
)

X_preprocessed = preprocessor.fit_transform(X)

# Train and Evalute Logistic Regression
log_model = LogisticRegression()
log_scores = cross_val_score(log_model, X_preprocessed, y, cv=5, scoring='accuracy')
print(f"Logistic Regression Accuracy: {log_scores.mean():.2f}")

# Train and Evaluate Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_scores = cross_val_score(rf_model, X_preprocessed, y, cv=5, scoring='accuracy')
print(f"Random Forest Accuracy {rf_scores.mean():.2f}")

# Define Hyperparameter Grid
param_grid = {
    'n_estimators' : [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 20]
}

# Perform Grid Search
grid_search = GridSearchCV(
    estimator = RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs = -1
)

grid_search.fit(X_preprocessed, y)

# Display the best hyperparameter and score
print(f"Best hyperparameters: {grid_search.best_params_}")
print(f"Best Accuracy: {grid_search.best_score_:.2f}")