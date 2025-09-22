Credit Risk Scoring with Julia
Project Overview
This project implements a credit risk scoring system in Julia to predict the probability of a borrower defaulting on a loan. It follows an end-to-end data science workflow, from data preprocessing and exploratory data analysis to model building, evaluation, and interpretation. The goal is to provide an accurate and interpretable model for assessing credit risk.

Dataset

This project uses a simulated loan dataset with the following features:

Borrower Demographics: age, income, employment_length, home_ownership

Loan Details: loan_amount, term, interest_rate, purpose

Credit History: credit_score, open_credit_lines, delinquency_history

Target Variable: default (0 for no default, 1 for default)

Julia Packages Used

MLJ.jl: For building, tuning, and evaluating machine learning models.

DataFrames.jl: For data manipulation.

CSV.jl: For loading data.

StatsBase.jl: For statistical analysis.

Plots.jl&StatsPlots.jl: For data visualization.

CategoricalArrays.jl: For handling categorical data.

Impute.jl: For handling missing values.

Project Structure
.
├── data/
│   └── loan_data.csv       # (User needs to provide this dataset)
├── src/
│   ├── data_preprocessing.jl
│   ├── model_training.jl
│   ├── model_evaluation.jl
│   └── main.jl
├── credit_risk_analysis.ipynb
└── README.md


How to Run
Install Julia: Ensure you have Julia installed on your system.

Install Packages: Open a Julia REPL and install the necessary packages:

using Pkg
Pkg.add(["MLJ", "DataFrames", "CSV", "StatsBase", "Plots", "StatsPlots", "CategoricalArrays", "Impute", "DecisionTree", "XGBoost", "LIBSVM", "MLJModels"])


Get the Data: Place your loan_data.csv file inside the data/ directory. You can use a dataset like the Lending Club dataset or a simulated one. A helper script to generate data is included in the notebook.

Run the Project: Navigate to the src/ directory and run the main script from your terminal:

julia main.jl


Explore the Analysis: Open and run the credit_risk_analysis.ipynb Jupyter Notebook to see a detailed walkthrough of the project with visualizations.

Project Steps
Data Loading & Exploration: The dataset is loaded, and an initial exploratory data analysis (EDA) is performed to understand feature distributions, correlations, and missing values.

Data Preprocessing: Missing values are imputed, categorical features are encoded, and numerical features are standardized.

Modeling: Several classification models are trained using MLJ.jl:

Logistic Regression

Random Forest

XGBoost

Support Vector Machine (SVM)
Hyperparameter tuning is performed to optimize the models.

Evaluation: Models are evaluated based on Accuracy, Precision, Recall, F1-score, and ROC-AUC. A confusion matrix is also generated for the best model.

Interpretation: Feature importance is analyzed to understand the key drivers of loan default.

