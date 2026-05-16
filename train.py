import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
import os

def train_model():
    X_train = pd.read_csv('data/X_train.csv')
    y_train = pd.read_csv('data/y_train.csv').squeeze()

    # Используем ту же конфигурацию, что в ноутбуке
    model = RandomForestRegressor(n_estimators=500, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/model.pkl')
    print("✅ Этап 3: Модель обучена и сохранена в models/model.pkl")

if __name__ == "__main__":
    train_model()