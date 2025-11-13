import numpy as np
from tree.tree import Tree
from misc.load_data import load_data
from evaluation.cross_validation import cross_validate

def main():

    # Load the clean and noisy datasets (step 1)
    x_clean, y_clean, x_noisy, y_noisy = load_data("data")

    # Complete the visualization task of step 2 and save the results
    tree_step_2 = Tree()

    tree_step_2.fit(x_clean, y_clean)

    tree_step_2.visualize("clean_tree.png")

    labels = np.unique(y_clean)

    # Perform cross-validation with the clean dataset according to step 3
    clean_cv_results_step_3 = cross_validate(Tree(), x_clean, y_clean,
                                             labels, cv=10, pruning=False)
    
    print("Step 3.1: Unpruned clean trees\n")

    print(f"Confusion matrix:\n{clean_cv_results_step_3.confusion_matrix}")
    print(f"Accuracy:\n{clean_cv_results_step_3.accuracy}")
    print(f"Precision:\n{clean_cv_results_step_3.precision}")
    print(f"Recall:\n{clean_cv_results_step_3.recall}")
    print(f"F1-score:\n{clean_cv_results_step_3.f1_score}")
    print(f"Macro precision:\n{clean_cv_results_step_3.macro_precision}")
    print(f"Macro recall:\n{clean_cv_results_step_3.macro_recall}")
    print(f"Macro F1-score:\n{clean_cv_results_step_3.macro_f1_score}")
    print(f"Average tree depth:\n{clean_cv_results_step_3.avg_tree_depth}")

    # Perform cross-validation with the noisy dataset according to step 3
    noisy_cv_results_step_3 = cross_validate(Tree(), x_noisy, y_noisy,
                                             labels, cv=10, pruning=False)
    
    print("\nStep 3.2: Unpruned noisy trees\n")

    print(f"Confusion matrix:\n{noisy_cv_results_step_3.confusion_matrix}")
    print(f"Accuracy:\n{noisy_cv_results_step_3.accuracy}")
    print(f"Precision:\n{noisy_cv_results_step_3.precision}")
    print(f"Recall:\n{noisy_cv_results_step_3.recall}")
    print(f"F1-score:\n{noisy_cv_results_step_3.f1_score}")
    print(f"Macro precision:\n{noisy_cv_results_step_3.macro_precision}")
    print(f"Macro recall:\n{noisy_cv_results_step_3.macro_recall}")
    print(f"Macro F1-score:\n{noisy_cv_results_step_3.macro_f1_score}")
    print(f"Average tree depth:\n{noisy_cv_results_step_3.avg_tree_depth}")

    # Perform cross-validation with the clean dataset according to step 4
    clean_cv_results_step_4 = cross_validate(Tree(), x_clean, y_clean,
                                             labels, cv=10, pruning=True)
    
    print("\nStep 4.1: Pruned clean trees\n")

    print(f"Confusion matrix:\n{clean_cv_results_step_4.confusion_matrix}")
    print(f"Accuracy:\n{clean_cv_results_step_4.accuracy}")
    print(f"Precision:\n{clean_cv_results_step_4.precision}")
    print(f"Recall:\n{clean_cv_results_step_4.recall}")
    print(f"F1-score:\n{clean_cv_results_step_4.f1_score}")
    print(f"Macro precision:\n{clean_cv_results_step_4.macro_precision}")
    print(f"Macro recall:\n{clean_cv_results_step_4.macro_recall}")
    print(f"Macro F1-score:\n{clean_cv_results_step_4.macro_f1_score}")
    print(f"Average tree depth:\n{clean_cv_results_step_4.avg_tree_depth}")

    # Perform cross-validation with the noisy dataset according to step 4
    noisy_cv_results_step_4 = cross_validate(Tree(), x_noisy, y_noisy,
                                             labels, cv=10, pruning=True)
    
    print("\nStep 4.2: Pruned noisy trees\n")

    print(f"Confusion matrix:\n{noisy_cv_results_step_4.confusion_matrix}")
    print(f"Accuracy:\n{noisy_cv_results_step_4.accuracy}")
    print(f"Precision:\n{noisy_cv_results_step_4.precision}")
    print(f"Recall:\n{noisy_cv_results_step_4.recall}")
    print(f"F1-score:\n{noisy_cv_results_step_4.f1_score}")
    print(f"Macro precision:\n{noisy_cv_results_step_4.macro_precision}")
    print(f"Macro recall:\n{noisy_cv_results_step_4.macro_recall}")
    print(f"Macro F1-score:\n{noisy_cv_results_step_4.macro_f1_score}")
    print(f"Average tree depth:\n{noisy_cv_results_step_4.avg_tree_depth}")


if __name__ == "__main__":

    main()