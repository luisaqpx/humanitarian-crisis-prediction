#tests the bandit against baseline models 

import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

from contextual_bandit import ContextualBandit
from reward import calculate_reward

np.random.seed(42)

#load prediction dataset
df=pd.read_csv("data/processed/prediction_dataset.csv", parse_dates=["month", "target_month"])

#Define input features and target
features=["severity_score", "severity_category"] 
target="target_severity"

#Chronological data split
train=df[df["target_month"]<"2026-07-01"]
validation=df[df["target_month"]== "2026-07-01"]
test=df[df["target_month"]== "2026-10-01"]

#Prepare features and labels
X_train=train[features]
y_train=train[target]

X_val=validation[features]
y_val=validation[target]

X_test=test[features]
y_test=test[target]

#Initialize the three machine learning models
models=[
    DecisionTreeClassifier(max_depth=5, random_state=42), 
    RandomForestClassifier(n_estimators=100, random_state=42), 
    make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(32,16), max_iter=1000, random_state=42))
]

model_names=["Decision Tree", "Random Forest", "MLP"]

#Train each model
for i in range(len(models)):
    models[i].fit(X_train, y_train)
    print(model_names[i], "trained successfully")
