using DataFrames
using CSV
using StatsBase
using MLJ
using CategoricalArrays
using Impute

"""
    load_and_clean_data(filepath::String)

Loads the loan dataset from a CSV file, performs initial cleaning,
and returns a DataFrame.
"""
function load_and_clean_data(filepath::String)
    df = CSV.read(filepath, DataFrame)
    
    # Basic cleaning - e.g., handling potential empty strings or standardizing names
    rename!(df, Symbol("default") => :default)
    
    # Convert target to a categorical type for MLJ
    df.default = categorical(df.default)
    
    println("Dataset loaded successfully with ", size(df, 1), " rows and ", size(df, 2), " columns.")
    return df
end

"""
    preprocess_data(df::DataFrame)

Performs data preprocessing steps including imputation, encoding, and scaling.
Returns the preprocessed features (X) and the target (y).
"""
function preprocess_data(df::DataFrame)
    # Separate features (X) and target (y)
    y, X = unpack(df, ==(:default), colname -> true)

    # Scientific type coercion
    coerce!(X, autotype(X, :few_to_finite))

    # 1. Handle Missing Values using Imputation
    # For numeric features, fill with the median. For categorical, fill with the mode.
    imputer = FillImputer()
    mach = machine(imputer, X)
    fit!(mach)
    X = transform(mach, X)

    # 2. Encode Categorical Features
    # One-hot encode all categorical (Multiclass or Finite) features
    encoder = OneHotEncoder()
    mach_encoder = machine(encoder, X)
    fit!(mach_encoder)
    X = transform(mach_encoder, X)

    # 3. Standardize Numerical Features
    # Standardize all continuous (numeric) features
    scaler = Standardizer()
    mach_scaler = machine(scaler, X)
    fit!(mach_scaler)
    X = transform(mach_scaler, X)
    
    println("Data preprocessing complete.")
    
    return X, y
end

# Example usage (can be commented out when called from main.jl)
# filepath = joinpath("..", "data", "loan_data.csv")
# if isfile(filepath)
#     df = load_and_clean_data(filepath)
#     X, y = preprocess_data(df)
#     println("Preprocessed Feature Names: ", names(X))
# else
#     println("Data file not found at: ", abspath(filepath))
# end
