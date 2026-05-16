import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.metrics import mean_absolute_error, r2_score

def evaluate_model():
    X_test = pd.read_csv('data/X_test.csv')
    y_test = pd.read_csv('data/y_test.csv').squeeze()
    model = joblib.load('models/model.pkl')

    y_pred = model.predict(X_test)
    
    metrics = {
        "test_r2": float(r2_score(y_test, y_pred)),
        "test_mae": float(mean_absolute_error(y_test, y_pred))
    }

    os.makedirs('metrics', exist_ok=True)
    with open('metrics/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print("✅ Этап 4: Оценка завершена.")
    print(f"📊 Метрики: {metrics}")

if __name__ == "__main__":
    evaluate_model()