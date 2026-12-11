# Humanitarian Crisis Prediction Using Adaptive AI

## Project Overview
Humanitarian crises caused by armed conflict, natural disasters, and displacement can change significantly over time. Predicting changes in crisi severity may help humanitarian organizations identify worsening conditions and respond more effectively .
The system predicts five severity categories:
- 1: Very Low
- 2: Low
- 3: Medium
- 4: High
- 5: Very High

## Team members

- Marim Abbas 
- Luisa Quintero

## Data Sources

### INFORM Severity Index

Provides monthly humanitarian crisis severity scores, severity categories, and country information
Source: https://drmkc.jrc.ec.europa.eu/inform-index/INFORM-Severity/Results-and-data
 
 ### World Bank Open Data
 
 Provides additional socioeconomic indicators: 

 -GDP per capita (2024)
 -Unemployment rate (2024)

 Source: https://data.worldbank.org/

 The indicators are retreived through the World Bank API and merged with INFORM data using country codes

## Machine Learning Models

1. Decision Tree
2. Random Forest
3. Multilayer Preceptron (MLP)

## Contextual Bandit

Rather than relying on a single model, the contextual bandit uses an epsilon-greedy strategy to select between the three models and learns from prediction feedback

-Exploration rate: 0.1
-Learning rate: 0.01

## Reward System
Rewards are based on how close the predicted severity is to the actual severity

| Prediction Error | Reward |
| --- | --- |
| Exact prediction | 1.00 |
| One level off | 0.75 |
| Two levels off | 0.50 | 
| Three levels off | 0.25 |
| Four levels off | 0.00 | 

## Evaluation

The system is evaluated using: 
- Prediction accuracy
- Macro F1-Score
- Average reward 

### Experimental Comparisons 

We compare five approaches: 
- Persistence baseline
- Best individual model
- Majority voting
- Adaptive model without retraining
- Adaptive model with retraining 

We also evaluate performance across multiple months and separately examine crises that changed severity categories

## Installation

Clone Github repository: 

```bash
git clone https://github.com/luisaqpx/humanitarian-crisis-prediction.git
cd humanitarian-crisis-prediction 
```

Install the required libraries:

```bash
pip install -r requirements.txt
```
## Dataset Preparation

The processed datasets are provided in the data/processed/ directory

## Running the Project

Run the baseline experiment: 

```bash
python src/train_baseline.py
```

Run the adaptive evaluation: 

```bash
python src/adaptive_evaluation.py
```

Run the multi-month evaluation: 

```bash
python src/multi_month_evaluation.py
```

## Results and Visualizations 

Results and plots are saved in the results/directory
Multi-month evaluation results are saved in results/multi_month/ and include:

-adaptive_results.csv
-monthly_results.csv
-model_comparison.png
-model_selection.png
-learning_curve.png

### Final Report Visualizations

To generate the final report visualizations, run:

```bash
python src/plot_final_results.py
```

The final figures are saved in `results/final_figures/`.