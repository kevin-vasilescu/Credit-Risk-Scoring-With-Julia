using MLJ
using DataFrames
using Plots
using StatsPlots
using Measures

"""
    evaluate_model(mach::Machine, X_test, y_test)

Evaluates a trained model machine on the test set and prints performance metrics.
"""
function evaluate_model(mach::Machine, X_test::DataFrame, y_test)
    y_pred = predict(mach, X_test)
    y_pred_mode = mode.(y_pred)
    
    # Confusion Matrix
    cm = confusion_matrix(y_pred_mode, y_test)
    println("Confusion Matrix:\n", cm)
    
    # Metrics
    accuracy = MLJ.accuracy(y_pred_mode, y_test)
    precision = MLJ.precision(y_pred_mode, y_test)
    recall = MLJ.recall(y_pred_mode, y_test)
    f1score = MLJ.f1score(y_pred_mode, y_test)
    
    println("\nPerformance Metrics:")
    println("Accuracy:  ", round(accuracy, digits=3))
    println("Precision: ", round(precision, digits=3))
    println("Recall:    ", round(recall, digits=3))
    println("F1-score:  ", round(f1score, digits=3))

    # ROC Curve and AUC
    roc_curve_plot = roc_curve(y_pred, y_test)
    auc_score = auc(roc_curve_plot)
    println("ROC-AUC:   ", round(auc_score, digits=3))

    # Plotting ROC Curve
    p = plot(roc_curve_plot, legend=:bottomright, title="ROC Curve (AUC = $(round(auc_score, digits=3)))")
    savefig(p, "roc_curve.png")
    println("\nROC curve plot saved as roc_curve.png")

    return Dict(
        "accuracy" => accuracy,
        "precision" => precision,
        "recall" => recall,
        "f1score" => f1score,
        "roc_auc" => auc_score
    )
end

"""
    plot_feature_importance(mach::Machine)

Extracts and plots feature importance if the model supports it.
"""
function plot_feature_importance(mach::Machine)
    if supports_feature_importance(mach.model)
        report = MLJ.report(mach)
        if :feature_importances in keys(report)
            fi = report.feature_importances
            # Sort features by importance
            sorted_fi = sort(fi, by=x->x[2], rev=true)
            
            features = [x[1] for x in sorted_fi]
            importances = [x[2] for x in sorted_fi]

            p = bar(features, importances,
                    title="Feature Importance",
                    xlabel="Features",
                    ylabel="Importance",
                    legend=false,
                    xrotation=45,
                    left_margin=10mm,
                    bottom_margin=20mm,
                    size=(800, 600))
            
            savefig(p, "feature_importance.png")
            println("Feature importance plot saved as feature_importance.png")
        else
            println("Feature importance not found in the model report.")
        end
    else
        println("The model type $(typeof(mach.model)) does not support feature importance.")
    end
end

# Helper to check for feature importance support
supports_feature_importance(::Any) = false
supports_feature_importance(::Union{RandomForestClassifier, XGBoostClassifier}) = true
