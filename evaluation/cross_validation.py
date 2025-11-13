from collections import namedtuple
import numpy as np
from numpy.random import default_rng
from evaluation.evaluate import evaluate
from evaluation.metrics import (compute_confusion_matrix, compute_precision, 
    compute_recall, compute_f1_score)

def cross_validate(tree, x, y, labels, cv=10, pruning=False,
                   random_generator_seed=0):
    """ Perform cross-validation and return the results

        Regular or nested cross-validation can be performed depending on
        whether pruning is needed or not

        Args:
            tree (Tree): Untrained tree containng the desired maximum
                tree depth
            x (np.ndarray): Dataset attributes
            y (np.ndarray): Dataset labels
            labels (np.ndarray): Unique labels in the dataset
            cv (int): Subsets into which the original dataset needs to be
                divided during cross-validation
            pruning (bool): Variable specifying whether the trained tree
                needs to be pruned during cross-validation or not
            random_generator_seed (int): Seed used to randomly create the
                training, validation (if needed) and test datasets

        Returns:
            namedtuple: Variable containing the cross-validation settings,
                all the trained trees, the tree leading to the highest
                accuracy on the test dataset and average metrics recorded
                during cross-validation.
    """
    # Define the structure of the outputted namedtuple
    cv_results_tuple = namedtuple("cv_results_tuple", ["cv", "trees", "best_tree",
                                                       "best_fold", "best_accuracy",
                                                       "confusion_matrix",
                                                       "accuracy", "precision",
                                                       "recall", "f1_score",
                                                       "macro_precision",
                                                       "macro_recall",
                                                       "macro_f1_score",
                                                       "avg_tree_depth"])

    # Obtain the indices of the different splits into which the dataset is separated
    split_idx = cv_idx_splitter(x.shape[0], cv, random_generator_seed)

    # Generate the folds used for cross-validation considering whether a validation
    # dataset is needed
    if pruning:

        x_train, y_train, x_valid, y_valid, x_test, y_test = (
            cv_pruning_folds_generator(split_idx, x, y))

    else:

        x_train, y_train, x_test, y_test = cv_folds_generator(split_idx, x, y)

    total_folds = len(x_train)

    # Initialize the variables necessary for cross-validation
    trees = [tree.copy() for fold in range(total_folds)]

    confusion_matrix = np.zeros((len(labels), len(labels)))
    accuracy = 0
    precision = np.zeros((len(labels),))
    recall = np.zeros((len(labels),))
    f1_score = np.zeros((len(labels),))
    macro_precision = 0
    macro_recall = 0
    macro_f1_score = 0
    avg_tree_depth = 0

    max_accuracy_fold = -np.inf
    best_fold = None
    best_tree_fold = None

    # Loop over all the cross-validation folds
    for fold in range(total_folds):

        tree_fold = trees[fold]
        
        x_train_fold = x_train[fold]
        y_train_fold = y_train[fold]
        x_test_fold = x_test[fold]
        y_test_fold = y_test[fold]

        # Train the tree corresponding to this fold
        tree_fold.fit(x_train_fold, y_train_fold)

        # If needed prune the trained tree based on the validation dataset
        if pruning:

            x_valid_fold = x_valid[fold]
            y_valid_fold = y_valid[fold]

            tree_fold.prune(x_valid_fold, y_valid_fold)

        # Store the predictions of the trained tree on the test attributes
        y_predict_fold = tree_fold.predict(x_test_fold)

        # Assess the tree corresponding to this fold
        accuracy_fold = evaluate(x_test_fold, y_test_fold, tree_fold)
        confusion_matrix_fold = compute_confusion_matrix(
            y_predict_fold, y_test_fold, labels)
        precision_fold, macro_precision_fold = compute_precision(
            confusion_matrix_fold, macro=True)
        recall_fold, macro_recall_fold = compute_recall(
            confusion_matrix_fold, macro=True)
        f1_score_fold, macro_f1_score_fold = compute_f1_score(
            confusion_matrix_fold, macro=True)

        # Update the average cross-validation metrics incrementally in order to
        # save computer memory
        confusion_matrix += (1/total_folds) * confusion_matrix_fold
        accuracy += (1/total_folds) * accuracy_fold
        precision += (1/total_folds) * precision_fold
        recall += (1/total_folds) * recall_fold
        f1_score += (1/total_folds) * f1_score_fold
        macro_precision += (1/total_folds) * macro_precision_fold
        macro_recall += (1/total_folds) * macro_recall_fold
        macro_f1_score += (1/total_folds) * macro_f1_score_fold
        avg_tree_depth += (1/total_folds) * tree_fold.depth

        # Store the tree leading to the highest accuracy on the test dataset
        if accuracy_fold > max_accuracy_fold:

            max_accuracy_fold = accuracy_fold
            best_fold = fold
            best_tree_fold = tree_fold

    # Output the cross-validation results in the correct format
    cv_results = cv_results_tuple(cv, trees, best_tree_fold, best_fold,
                                  max_accuracy_fold, confusion_matrix, 
                                  accuracy, dict(zip(labels, precision)), 
                                  dict(zip(labels, recall)),
                                  dict(zip(labels, f1_score)),
                                  macro_precision, macro_recall,
                                  macro_f1_score, avg_tree_depth)

    return cv_results


def cv_idx_splitter(n_samples, cv=10, random_generator_seed=0):
    """ Randomly split the indices of a dataset into cv packages

        Args:
            n_samples (int): Number of samples in the dataset
            cv (int): Subsets into which the original dataset needs to be
                divided during cross-validation
            pruning (bool): Variable specifying whether the trained tree
                needs to be pruned during cross-validation or not
            random_generator_seed (int): Seed used to randomly shuffle the
                indices

        Returns:
            list[np.ndarray]: List of ramdomly split indices
    """
    random_generator = default_rng(random_generator_seed)
    idx = np.arange(n_samples)

    shuffled_idx = random_generator.permutation(idx)

    split_idx = np.array_split(shuffled_idx, cv)

    return split_idx


def cv_folds_generator(split_idx, x, y):
    """ Return the dataset split into folds for regular cross-validation

        Args:
            split_idx (list[np.ndarray]): List of ramdomly split indices
            x (np.ndarray): Dataset attributes
            y (np.ndarray): Dataset labels

        Returns:
            x_train (list[np.ndarray]): List with the attributes of the
                training dataset to be used in each cross-validation fold
            y_train (list[np.ndarray]): List with the labels of the
                training dataset to be used in each cross-validation fold
            x_test (list[np.ndarray]): List with the attributes of the
                test dataset to be used in each cross-validation fold
            y_test (list[np.ndarray]): List with the labels of the
                test dataset to be used in each cross-validation fold       
    """
    x_train, y_train, x_test, y_test = [], [], [], []

    all_splits = list(range(len(split_idx)))

    for fold in all_splits:

        test_idx = split_idx[fold]

        train_idx = np.hstack(split_idx[:fold] + split_idx[(fold+1):])

        x_train.append(x[train_idx, :])
        y_train.append(y[train_idx])
        x_test.append(x[test_idx, :])
        y_test.append(y[test_idx])

    return x_train, y_train, x_test, y_test


def cv_pruning_folds_generator(split_idx, x, y):
    """ Return the dataset split into folds for nested cross-validation

        Args:
            split_idx (list[np.ndarray]): List of ramdomly split indices
            x (np.ndarray): Dataset attributes
            y (np.ndarray): Dataset labels

        Returns:
            x_train (list[np.ndarray]): List with the attributes of the
                training dataset to be used in each cross-validation fold
            y_train (list[np.ndarray]): List with the labels of the
                training dataset to be used in each cross-validation fold
            x_valid (list[np.ndarray]): List with the attributes of the
                validation dataset to be used in each cross-validation fold
            y_valid (list[np.ndarray]): List with the labels of the
                validation dataset to be used in each cross-validation fold
            x_test (list[np.ndarray]): List with the attributes of the
                test dataset to be used in each cross-validation fold
            y_test (list[np.ndarray]): List with the labels of the
                test dataset to be used in each cross-validation fold       
    """
    x_train, y_train, x_valid, y_valid, x_test, y_test = [], [], [], [], [], []

    all_splits = list(range(len(split_idx)))

    for outer_fold in all_splits:

        test_idx = split_idx[outer_fold]

        valid_and_train_splits = [split for split in all_splits 
                                  if split != outer_fold]

        for inner_fold in valid_and_train_splits:

            valid_idx = split_idx[inner_fold]

            train_splits = [split for split in valid_and_train_splits 
                            if split != inner_fold]

            train_idx = np.hstack([split_idx[train_split] for train_split 
                                   in train_splits])

            x_train.append(x[train_idx, :])
            y_train.append(y[train_idx])
            x_valid.append(x[valid_idx, :])
            y_valid.append(y[valid_idx])
            x_test.append(x[test_idx, :])
            y_test.append(y[test_idx])

    return x_train, y_train, x_valid, y_valid, x_test, y_test