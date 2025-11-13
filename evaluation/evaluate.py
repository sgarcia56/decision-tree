import numpy as np
from evaluation.metrics import compute_confusion_matrix, compute_accuracy

def evaluate(x_test, y_test, trained_tree):
    """ Return the accuracy of a trained tree on a test dataset

        Args:
            x_test (np.ndarray): Test dataset attributes
            y_test (np.ndarray): Test dataset labels
            tree (Tree): Trained tree instance

        Returns:
            float: Accuracy of the trained tree on the provided test dataset    
    """
    y_predict = trained_tree.predict(x_test)

    accuracy = compute_accuracy(y_predict, y_test)

    return accuracy