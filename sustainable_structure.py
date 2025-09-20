import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

df = pd.read_csv('data/structural.csv')  # includes features, cost, co2, strength
X = df.drop(columns=['strength','cost','co2'])
y_strength = df['strength']
y_cost = df['cost']
y_co2 = df['co2']

X_train, X_test, ys_train, ys_test = train_test_split(X, y_strength, test_size=0.2, random_state=42)
# train a model for strength; repeat for cost/co2 as needed

pipeline = Pipeline([('scaler', StandardScaler()), ('rf', RandomForestRegressor(n_estimators=200))])
pipeline.fit(X_train, ys_train)

# Multi-objective: score = w1*(strength_norm) - w2*(cost_norm) - w3*(co2_norm)
# For demo, predict strength and compute simple cost/co2 formulas or other models.

def evaluate_design(x):
    s = pipeline.predict([x])[0]
    # stub cost/co2 (replace with real models)
    cost = 1000 + 0.5 * x[0]
    co2 = 200 + 0.2 * x[1]
    # normalize: here just crude scaling
    score = s / 100.0 - cost/10000.0 - co2/1000.0
    return {'strength': s, 'cost': cost, 'co2': co2, 'score': score}
