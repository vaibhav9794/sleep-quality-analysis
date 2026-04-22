import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import json

def train_and_evaluate():
    # Load data
    try:
        df = pd.read_csv('sleep_data.csv')
    except FileNotFoundError:
        print("Data file not found. Please run data_generator.py first.")
        return

    # Separate features and target
    X = df.drop('Sleep Quality Score', axis=1)
    y = df['Sleep Quality Score']

    # Define categorical and numerical columns
    categorical_cols = ['Gender', 'Physical Activity Level', 'BMI Category']
    numerical_cols = ['Age', 'Sleep Duration', 'Stress Level', 'Heart Rate', 'Daily Steps']

    # Preprocessing pipelines for both numerical and categorical data
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize models
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    best_r2 = -float('inf')
    best_model_name = ""
    best_pipeline = None

    print("Training and evaluating models...\n")
    
    # Train and evaluate each model
    for name, model in models.items():
        # Create pipeline with preprocessor and model
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('model', model)])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Evaluate
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'R2': round(r2, 4)}
        print(f"{name}:")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R2 Score: {r2:.4f}\n")

        # Keep track of the best model (using R2 Score)
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline

    print(f"Best Model: {best_model_name} with R2 Score: {best_r2:.4f}")

    # Save the best model pipeline
    joblib.dump(best_pipeline, 'best_model.pkl')
    print("\nSaved best model pipeline to 'best_model.pkl'.")
    
    # Save the results for Streamlit to read later
    with open('model_metrics.json', 'w') as f:
        json.dump(results, f)

if __name__ == "__main__":
    train_and_evaluate()
