# main.jl - Orchestrates the credit risk scoring workflow

# Include the other scripts
include("data_preprocessing.jl")
include("model_training.jl")
include("model_evaluation.jl")

using .Threads

function main()
    # 1. Data Loading and Preprocessing
    println("Starting Step 1: Data Loading and Preprocessing...")
    data_path = joinpath("..", "data", "loan_data.csv")
    if !isfile(data_path)
        println("Error: Data file not found at '$data_path'.")
        println("Please place your dataset there or generate one using the notebook.")
        return
    end
    df = load_and_clean_data(data_path)
    X, y = preprocess_data(df)

    # 2. Model Training and Tuning
    println("\nStarting Step 2: Model Training...")
    trained_machines, test_rows = train_and_tune_models(X, y)

    # 3. Model Selection and Evaluation
    println("\nStarting Step 3: Model Evaluation...")
    X_test = X[test_rows, :]
    y_test = y[test_rows]

    # Select the best model based on F1-score
    println("Selecting best model based on F1-Score...")
    best_model_machine = get_best_model(trained_machines, X, y, test_rows, f1score)
    
    println("\n--- Evaluating Best Model: $(typeof(best_model_machine.model)) ---")
    evaluation_results = evaluate_model(best_model_machine, X_test, y_test)
    
    # 4. Interpretation
    println("\nStarting Step 4: Model Interpretation...")
    plot_feature_importance(best_model_machine)

    println("\nCredit Risk Scoring Workflow Completed!")
end

# Run the main function
main()
