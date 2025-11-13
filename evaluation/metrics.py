import numpy as np

def compute_accuracy(y_predict, y_test):
    """ Return the accuracy based on predicted and right labels

        Args:
            y_predict (np.ndarray): Predicted labels
            y_test (np.ndarray): Right labels

        Returns:
            float: Accuracy based on the provided arrays of predicted
                and right labels   
    """
    accuracy = np.mean(y_predict == y_test)

    return accuracy


def compute_confusion_matrix(y_predict, y_test, labels):
    """ Return the confusion matrix based on predicted and right labels

    Args:
        y_predict (np.ndarray): Predicted labels
        y_test (np.ndarray): Right labels
        labels (np.ndarray): Unique labels in the dataset

    Returns:
        float: Confusion matrix based on the provided arrays of predicted
            and right labels   
    """
    confusion_matrix = np.zeros((len(labels), len(labels)))

    for row, label_row in enumerate(labels):

        label_mask = y_test == label_row

        # Predictions made when the right label was label_row
        label_predict = y_predict[label_mask]

        unique_label_predict, label_predict_counts = np.unique(label_predict,
                                                               return_counts=True)
        
        label_predict_dict = dict(zip(unique_label_predict,
                                      label_predict_counts))
        
        for column, label_column in enumerate(labels):
            
            confusion_matrix[row, column] = label_predict_dict.get(label_column, 0)

    return confusion_matrix


def compute_precision(confusion_matrix, macro=False):
    """ Return precision metrics based on a confusion matrix

    Args:
        confusion_matrix (np.ndarray): Provided confusion matrix
        macro (bool): Variable that specifies whether the macro-averaged
            precision needs to be computed and returned

    Returns:
        precision (np.ndarray): Precision per class based on the provided
            confusion matrix. Each element corresponds to a unique label.
        macro_precision (float): Macro-averaged precision based on the
            provided confusion matrix
    """
    precision = np.diag(confusion_matrix) / confusion_matrix.sum(axis=0)

    if macro:

        macro_precision = np.nanmean(precision)
    
        return precision, macro_precision

    else:

        return precision


def compute_recall(confusion_matrix, macro=False):
    """ Return recall metrics based on a confusion matrix

    Args:
        confusion_matrix (np.ndarray): Provided confusion matrix
        macro (bool): Variable that specifies whether the macro-averaged
            recall needs to be computed and returned

    Returns:
        recall (np.ndarray): Recall per class based on the provided
            confusion matrix. Each element corresponds to a unique label.
        macro_recall (float): Macro-averaged recall based on the
            provided confusion matrix
    """
    recall = np.diag(confusion_matrix) / confusion_matrix.sum(axis=1)

    if macro:

        macro_recall = np.nanmean(recall)
    
        return recall, macro_recall

    else:

        return recall
    

def compute_f1_score(confusion_matrix, macro=False):
    """ Return F1-score metrics based on a confusion matrix

    Args:
        confusion_matrix (np.ndarray): Provided confusion matrix
        macro (bool): Variable that specifies whether the macro-averaged
            F1-score needs to be computed and returned

    Returns:
        f1_score (np.ndarray): F1-score per class based on the provided
            confusion matrix. Each element corresponds to a unique label.
        macro_f1_score (float): Macro-averaged F1-score based on the
            provided confusion matrix
    """
    precision = compute_precision(confusion_matrix)
    recall = compute_recall(confusion_matrix)

    f1_score = (2*precision*recall) / (precision+recall)

    if macro:

        macro_f1_score = np.nanmean(f1_score)

        return f1_score, macro_f1_score
    
    else:

        return f1_score