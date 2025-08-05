import os
import argparse
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from azureml.core import Run, Dataset, Model
from azureml.core.model import InferenceConfig
from azureml.core.webservice import AciWebservice
import mlflow
import mlflow.sklearn

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, help='Path to training data')
    parser.add_argument('--model-name', type=str, default='fraud-detection-model')
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=10)
    args = parser.parse_args()
    
    # Get the experiment run context
    run = Run.get_context()
    
    # Start MLflow tracking
    mlflow.start_run()
    
    try:
        # Load and prepare data
        print("Loading training data...")
        data = pd.read_csv(args.data_path)
        
        # Feature engineering
        X, y = prepare_features(data)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        print("Training model...")
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model accuracy: {accuracy:.4f}")
        
        # Log metrics
        run.log('accuracy', accuracy)
        run.log('n_estimators', args.n_estimators)
        run.log('max_depth', args.max_depth)
        
        mlflow.log_param('n_estimators', args.n_estimators)
        mlflow.log_param('max_depth', args.max_depth)
        mlflow.log_metric('accuracy', accuracy)
        
        # Save model
        model_path = 'outputs/model.pkl'
        os.makedirs('outputs', exist_ok=True)
        joblib.dump(model, model_path)
        
        # Log model with MLflow
        mlflow.sklearn.log_model(model, "model")
        
        # Register model in Azure ML
        model = Model.register(
            workspace=run.experiment.workspace,
            model_path=model_path,
            model_name=args.model_name,
            description=f"Fraud detection model with accuracy: {accuracy:.4f}",
            tags={'accuracy': accuracy, 'framework': 'sklearn'}
        )
        
        print(f"Model registered: {model.name} version {model.version}")
        
        # Generate classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Log detailed metrics
        for label, metrics in report.items():
            if isinstance(metrics, dict):
                for metric_name, value in metrics.items():
                    run.log(f"{label}_{metric_name}", value)
        
    except Exception as e:
        print(f"Error during training: {str(e)}")
        raise
    
    finally:
        mlflow.end_run()

def prepare_features(data):
    """Prepare features for training"""
    # Example feature engineering for fraud detection
    
    # Handle missing values
    data = data.fillna(data.median())
    
    # Create derived features
    data['amount_log'] = np.log1p(data['amount'])
    data['hour'] = pd.to_datetime(data['timestamp']).dt.hour
    data['day_of_week'] = pd.to_datetime(data['timestamp']).dt.dayofweek
    
    # Select features
    feature_columns = [
        'amount', 'amount_log', 'hour', 'day_of_week',
        'merchant_category', 'transaction_type'
    ]
    
    X = data[feature_columns]
    y = data['is_fraud']
    
    # Encode categorical variables
    X = pd.get_dummies(X, columns=['merchant_category', 'transaction_type'])
    
    return X, y

def validate_model(model, X_test, y_test):
    """Validate model performance"""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    # Additional validation checks
    if accuracy < 0.85:
        raise ValueError(f"Model accuracy {accuracy:.4f} below threshold 0.85")
    
    return accuracy

if __name__ == '__main__':
    main()