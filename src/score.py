import json
import joblib
import numpy as np
import pandas as pd
from azureml.core.model import Model
from azureml.monitoring import ModelDataCollector

def init():
    """Initialize the model and data collector"""
    global model, data_collector
    
    # Load the model
    model_path = Model.get_model_path('fraud-detection-model')
    model = joblib.load(model_path)
    
    # Initialize data collector for monitoring
    data_collector = ModelDataCollector(
        model_name='fraud-detection-model',
        identifier='default',
        feature_names=['amount', 'amount_log', 'hour', 'day_of_week', 'merchant_category', 'transaction_type']
    )

def run(raw_data):
    """Score the model"""
    try:
        # Parse input data
        data = json.loads(raw_data)['data']
        df = pd.DataFrame(data)
        
        # Feature engineering (same as training)
        df = prepare_features_for_scoring(df)
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)
        
        # Collect data for monitoring
        data_collector.collect(df.values)
        
        # Prepare response
        result = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            result.append({
                'prediction': int(pred),
                'probability': {
                    'not_fraud': float(prob[0]),
                    'fraud': float(prob[1])
                },
                'confidence': float(max(prob))
            })
        
        return json.dumps(result)
        
    except Exception as e:
        error_msg = f"Error during scoring: {str(e)}"
        return json.dumps({'error': error_msg})

def prepare_features_for_scoring(data):
    """Prepare features for scoring (same as training)"""
    # Handle missing values
    data = data.fillna(data.median())
    
    # Create derived features
    data['amount_log'] = np.log1p(data['amount'])
    
    if 'timestamp' in data.columns:
        data['hour'] = pd.to_datetime(data['timestamp']).dt.hour
        data['day_of_week'] = pd.to_datetime(data['timestamp']).dt.dayofweek
    
    # Select and encode features
    feature_columns = [
        'amount', 'amount_log', 'hour', 'day_of_week',
        'merchant_category', 'transaction_type'
    ]
    
    # Ensure all required columns exist
    for col in feature_columns:
        if col not in data.columns:
            data[col] = 0
    
    X = data[feature_columns]
    
    # Encode categorical variables
    X = pd.get_dummies(X, columns=['merchant_category', 'transaction_type'])
    
    return X