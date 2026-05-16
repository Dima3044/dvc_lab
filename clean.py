import pandas as pd
import numpy as np
import os

def download_and_clean():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    column_names = ["sex", "length", "diameter", "height", "whole weight", 
                    "shucked weight", "viscera weight", "shell weight", "rings"]
    
    try:
        df = pd.read_csv(url, names=column_names)
    except Exception:
        df = pd.read_csv('abalone.csv', names=column_names)

    # Очистка выбросов (как в ноутбуке)
    Q1 = df['height'].quantile(0.25)
    Q3 = df['height'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    
    df = df[(df['height'] <= 0.250) & (df['height'] >= lower_bound) & (df['rings'] <= 22)]

    os.makedirs('data', exist_ok=True)
    df.to_csv('data/cleaned.csv', index=False)
    print("✅ Этап 1: Данные очищены и сохранены в data/cleaned.csv")

if __name__ == "__main__":
    download_and_clean()