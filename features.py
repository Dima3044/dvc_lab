import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

def engineer_features():
    df = pd.read_csv('data/cleaned.csv')

    # Feature Engineering
    df['shell ratio'] = df['shell weight'] / (df['whole weight'] + 1e-6)
    df['volume'] = df['length'] * df['diameter'] * df['height']
    
    weight_cols = [col for col in df.columns if 'weight' in col]
    for col in weight_cols:
        df[col] = np.sqrt(df[col])
    df['volume'] = np.sqrt(df['volume'])

    # One-Hot Encoding
    df = pd.get_dummies(df, columns=['sex'], drop_first=True, dtype=int)

    y = df['rings']
    X = df.drop(columns=['rings'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.3)

    # Масштабирование только числовых признаков (исключаем dummy-переменные)
    numeric_features = ['length', 'diameter', 'height', 'whole weight', 'shucked weight', 
                        'viscera weight', 'shell weight', 'shell ratio', 'volume']
    
    sc = StandardScaler()
    X_train[numeric_features] = sc.fit_transform(X_train[numeric_features])
    X_test[numeric_features] = sc.transform(X_test[numeric_features])

    os.makedirs('data', exist_ok=True)
    X_train.to_csv('data/X_train.csv', index=False)
    X_test.to_csv('data/X_test.csv', index=False)
    pd.DataFrame(y_train).to_csv('data/y_train.csv', index=False)
    pd.DataFrame(y_test).to_csv('data/y_test.csv', index=False)
    joblib.dump(sc, 'data/scaler.pkl')
    
    print("✅ Этап 2: Признаки сгенерированы, данные разделены и отмасштабированы.")

if __name__ == "__main__":
    engineer_features()