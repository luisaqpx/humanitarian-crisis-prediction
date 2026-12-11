#tests the bandit against baseline models 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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

#Load World Bank Indicators
world_bank=pd.read_csv("data/processed/world_bank_indicators.csv")

#Merge economic indicators with crisis data
df = df.merge(world_bank, on="iso3", how="left", validate="many_to_one")

#Handle missing World Bank values using training data
for column in ["gdp_per_capita", "unemployment_rate"]:
    median=df.loc[df["target_month"]<"2026-05-01", column].median()
    df[column]=df[column].fillna(median)

#Sort crisis obersvations chronologically
df=df.sort_values(["crisis_id", "month"]).reset_index(drop=True)

#Calculate previous severity score
df["previous_score"]=df.groupby("crisis_id")["severity_score"].shift(1)

#Identify the previous boservation month
df["previous_month"]=df.groupby("crisis_id")["month"].shift(1)

#Only use observations from consecutive months
consecutive=df["previous_month"]==df["month"]-pd.DateOffset(months=1)

df["previous_score"]=df["previous_score"].where(consecutive)

#Calculate changes in crisis severity
df["severity_change"]=df["severity_score"]-df["previous_score"]

#Handle unavailable historical observations
df["history_available"]=df["previous_score"].notna().astype(int)
df["previous_score"]=df["previous_score"].fillna(df["severity_score"])
df["severity_change"]=df["severity_change"].fillna(0)


#Define input features and target
features=["severity_score", "severity_category", "previous_score", "severity_change", "history_available", "gdp_per_capita", "unemployment_rate"] 
target="target_severity"

#Chronological data split
train=df[df["target_month"]<"2026-05-01"]
validation=df[df["target_month"]== "2026-05-01"]
test=df[df["target_month"]> "2026-05-01"]

#Identify the months used for testing
test_months=sorted(test["target_month"].unique())
print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Testing samples:", len(test))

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

#evaluate model performance
def evaluate(name,actual,predicted):
    accuracy=accuracy_score(actual,predicted)

    macro_f1=f1_score(actual,predicted,average="macro", zero_division=0)
        
    average_reward=np.mean([calculate_reward(p,a)
    for p, a in zip(predicted,actual)])

    print("\n", name)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Average Reward: {average_reward:.4f}")

    return accuracy, macro_f1, average_reward

#Generate predictions for each model
val_predictions=[]
test_predictions=[]

for model in models:
    val_predictions.append(model.predict(X_val))
    test_predictions.append(model.predict(X_test))

#Evaluate individual models
for i in range(len(models)):
    evaluate(model_names[i]+" - Validation", y_val, val_predictions[i])
    evaluate(model_names[i]+" - Test",y_test, test_predictions[i])

#Calculate validation accuracy for each model
validation_scores=[]

for i in range(len(models)):
    score=accuracy_score(y_val, val_predictions[i])
    validation_scores.append(score)

#Select the best performing model
best_model_index=np.argmax(validation_scores)

print("\nBest fixed model:", model_names[best_model_index])

#Evaluate the best fixed model
evaluate("Best Fixed Model", y_test, test_predictions[best_model_index])

#Evaluate persistence baseline
persistence_predictions=test["severity_category"].astype(int)

evaluate("Persistence Baseline", y_test, persistence_predictions)

#Generate predictions using majority voting
majority_predictions=[]

for i in range(len(X_test)):
    votes=[predictions[i] for predictions in test_predictions]

    values,counts=np.unique(votes,return_counts=True)

    #Check if there is a majority
    if max(counts)>1:
        prediction=values[np.argmax(counts)]

    else:
        prediction=test_predictions[best_model_index][i]

    majority_predictions.append(prediction)

#Evaluate majority voting
evaluate("Majority Voting", y_test, majority_predictions)

#initialize the contextual bandit
bandit=ContextualBandit(num_models=3, num_features=len(features), epsilon=0.1, learning_rate=0.01)

#prepare validation contexts
context_scaler=StandardScaler()
context_scaler.fit(X_train)
val_contexts=context_scaler.transform(X_val)
val_actual=y_val.to_numpy()

#Store selected models for predictions
val_selected_models=[]
adaptive_val_predictions=[]

#Select a model for each validation observation
for i in range(len(val_contexts)):
    context=val_contexts[i]
    selected_model=bandit.select_model(context)
    prediction=val_predictions[selected_model][i]

    val_selected_models.append(selected_model)
    adaptive_val_predictions.append(prediction)


#Store initial weights
initial_weights=bandit.weights.copy()

#Update the bandit using prediction feedback
for i in range(len(val_contexts)):
    context=val_contexts[i]
    selected_model=val_selected_models[i]
    predicted=adaptive_val_predictions[i]
    actual=val_actual[i]

    reward=calculate_reward(predicted, actual)

    bandit.update(context, selected_model,reward)

#Display changes in weights
print("\nWeights before learning:")
print(initial_weights)

print("\nWeights after learning:")
print(bandit.weights)

#Evaluate adaptive validation predictions
evaluate("Adaptive Model - Validation", y_val, adaptive_val_predictions)

#Prepare test contexts
test_contexts=context_scaler.transform(X_test)
test_actual=y_test.to_numpy()

#Reset model selection counts for testing
bandit.model_counts=np.zeros(3)

#Store test predictions and selected models
adaptive_test_predictions=np.zeros(len(X_test), dtype=int)
test_selected_models=np.zeros(len(X_test), dtype=int)
monthly_results=[]

#Evaluate each test month seperately
for month in test_months:
    month_indices=np.where(test["target_month"]==month)[0]

    #generate predictions for the current month
    for i in month_indices:
        context=test_contexts[i]
        selected_model=bandit.select_model(context)
        prediction=test_predictions[selected_model][i]

        test_selected_models[i]=selected_model
        adaptive_test_predictions[i]=prediction

    #Evaluate monthly performance
    month_name=pd.Timestamp(month).strftime("%Y-%m")

    accuracy, macro_f1,average_reward=evaluate(month_name, test_actual[month_indices], adaptive_test_predictions[month_indices])
    monthly_results.append({"Month": month_name, "Accuracy":accuracy, "Macro F1":macro_f1,"Average Reward":average_reward})

    #Learn from the current month's predictions
    for i in month_indices:
        context=test_contexts[i]
        selected_model=test_selected_models[i]
        predicted=adaptive_test_predictions[i]
        actual=test_actual[i]

        reward=calculate_reward(predicted, actual)
        bandit.update(context, selected_model,reward)
        
        


#Evaluate adaptive test performance
evaluate("Adaptive Model - Test", y_test, adaptive_test_predictions)

#Display model selection counts
print("\nModel selection counts:")

for i in range(len(model_names)):
    print(model_names[i], int(bandit.model_counts[i]))


#Store predictions from retrained models 
adaptive_retrained_predictions=np.zeros(len(X_test), dtype=int)

#Retrain classifiers before each testing month
for month in test_months:
    available_data=df[df["target_month"]<month]

    X_retrain=available_data[features]
    y_retrain=available_data[target]

    month_indices=np.where(test["target_month"]==month)[0]

    #Retrain each classifier using available data
    for model in models:
        model.fit(X_retrain, y_retrain)
    
    #Generate predictions using selected classifiers
    for i in month_indices:
        selected_model=test_selected_models[i]

        prediction=models[selected_model].predict(X_test.iloc[[i]])[0]

        adaptive_retrained_predictions[i]=prediction



evaluate("Adaptive Model with Retraining",y_test,adaptive_retrained_predictions)

#Identify crises that changed severity
changed_mask=test["severity_category"].to_numpy()!=test_actual

print("\nNumber of crises that changed severity:")
print(np.sum(changed_mask))

#Evaluate predictions on changed crises
if np.sum(changed_mask)>0:
    
    evaluate("Persistence - Changed Crises", test_actual[changed_mask], np.array(persistence_predictions)[changed_mask])
    
    evaluate("Best Fixed Model - Changed Crises", test_actual[changed_mask], np.array(test_predictions[best_model_index])[changed_mask])

    evaluate("Adaptive Model - Changed Crises", test_actual[changed_mask], np.array(adaptive_test_predictions)[changed_mask])

    evaluate("Adaptive Retrained Model - Changed Crises", test_actual[changed_mask], np.array(adaptive_retrained_predictions)[changed_mask])

#Create results directory
results_path=Path("results/multi_month")
results_path.mkdir(parents=True, exist_ok=True)

#Store predictions for each approach
comparison_predictions={
    "Persistence":persistence_predictions,
    "Best Fixed Model":test_predictions[best_model_index],
    "Majority Voting":majority_predictions,
    "Adaptive Model":adaptive_test_predictions,
    "Adaptive with Retraining":adaptive_retrained_predictions
}
#Store evaluation results
results=[]

for name,predictions in comparison_predictions.items():
    accuracy,macro_f1, average_reward=evaluate(name,y_test,predictions)
    results.append({
        "Model":name,
        "Accuracy":accuracy,
        "Macro F1":macro_f1,
        "Average Reward":average_reward
    })

#Save results to CSV
results_df=pd.DataFrame(results)

results_df.to_csv(results_path/"adaptive_results.csv",index=False)

#Generate performance comparison graph
results_df.set_index("Model").plot(kind="bar",figsize=(12,6))

plt.title("Model Performance Comparison")
plt.ylabel("Performance Score")
plt.xlabel("Model")
plt.ylim(0,1.05)
plt.xticks(rotation=25,ha="right")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(results_path/"model_comparison.png")
plt.close()

#Generate model selection graph
plt.figure(figsize=(8,5))
plt.bar(model_names,bandit.model_counts)
plt.title("Contextual Bandit Model Selection")
plt.xlabel("Machine Learning Model")
plt.ylabel("Number of Selections")
plt.tight_layout()

plt.savefig(results_path/"model_selection.png")
plt.close()

#Save monthly evaluation results
monthly_df=pd.DataFrame(monthly_results)
monthly_df.to_csv(results_path/"monthly_results.csv", index=False)

#Generate monthly performance graph
plt.figure(figsize=(10,6))
plt.plot(monthly_df["Month"], monthly_df["Accuracy"], marker="o", label="Accuracy")
plt.plot(monthly_df["Month"],monthly_df["Macro F1"],marker="o", label="Macro F1")
plt.plot(monthly_df["Month"],monthly_df["Average Reward"], marker="o", label="Average Reward")
plt.title("Adaptive Model Performance Over Time")
plt.xlabel("Testing Month")
plt.ylabel("Performance Score")
plt.ylim(0,1.05)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(results_path/"learning_curve.png")
plt.close()


print("\nResults and graphs saved successfully")






    
















