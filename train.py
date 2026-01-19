#!/usr/bin/env python

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# print versions of libraries
print(f'pandas=={pd.__version__}')
print(f'numpy=={np.__version__}')
print(f'sklearn=={sklearn.__version__}')

# load data
def load_data():
    data_file = "employee_attrition.csv"
    df = pd.read_csv(data_file)
    return df


def train_model(df):
    # Define features and target
    feature_cols = ['Age', 'Department', 'JobLevel', 'YearsAtCompany', 'MonthlyIncome',
                    'JobSatisfaction', 'WorkLifeBalance', 'OverTime', 'DistanceFromHome',
                    'PromotionLast5Years', 'PerformanceRating', 'TrainingHoursLastYear']

    # Define numerical and categorical columns
    numerical_features = ['Age', 'JobLevel', 'YearsAtCompany', 'MonthlyIncome', 'JobSatisfaction',
                          'WorkLifeBalance', 'DistanceFromHome', 'PerformanceRating', 'TrainingHoursLastYear']
    categorical_features = ['Department', 'OverTime', 'PromotionLast5Years']

    # Prepare X and y
    X_train = df[feature_cols]
    y_train = (df['Attrition'] == 'Yes').astype(int)  # Convert to binary: Yes=1, No=0

    # Create preprocessing pipeline
    preprocess = make_column_transformer(
        (OneHotEncoder(drop='first', sparse_output=False), categorical_features),
        remainder='passthrough'  # Keep numerical features as is
    )

    # Create the base Random Forest classifier model
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    # Make pipeline using the preprocess and rf base model
    rf_pipeline = make_pipeline(preprocess, rf)

    # Declare the param grid with hyperparameter combinations
    param_grid = {
        "randomforestclassifier__n_estimators": [200, 400],
        "randomforestclassifier__max_depth": [None, 10],
        "randomforestclassifier__min_samples_split": [2, 3, 5],
        "randomforestclassifier__min_samples_leaf": [1, 2, 4],
        "randomforestclassifier__max_features": ["sqrt", "log2", None],
        "randomforestclassifier__class_weight": [None, "balanced"]
    }

    # GridSearchCV with 5-fold cross-validation
    model_grid = GridSearchCV(
        rf_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1
    )

    # Fit the grid search on the training data
    model_grid.fit(X_train, y_train)
    return model_grid

# Load data
data_frame = load_data()
print("Data loaded successfully.")

# Train the model
trained_model_grid = train_model(data_frame)
print("Model trained successfully.")

# Save the model
final_model = trained_model_grid.best_estimator_
print("Model best estimator extracted.")

# Define the file path to save (serialize) the trained model along with the data preprocessing steps
saved_model_path = "employee_attrition_prediction_model_v1_0.joblib"
joblib.dump(final_model, saved_model_path)
print(f'Model saved to {saved_model_path} successfully.')
