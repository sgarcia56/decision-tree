import numpy as np
import matplotlib.pyplot as plt

class Node:

    def __init__(self, value=None, is_leaf=False, depth=0, y_train=None, 
                 pruning_potential=True):
        """ Construct a Node instance

        Args:
            value (float): Value related to the split rule of the internal
                node or the predicted label of the leaf node
            is_leaf (bool): Boolean variable that is set to True when a node
                is a leaf
            depth (int): Depth of a node within a tree. The root node has a
                depth equal to 0.
            y_train (np.ndarray): Training dataset labels that are fed to this
                node
            pruning_potential (bool): Variable that is set to False if the
                node has been already pruned, reducing the accuracy of the tree
                on the validation dataset

        Returns:
            None
        """
        self.__value = value
        self.__attribute = None
        self.__left = None
        self.__right = None
        self.__is_leaf = is_leaf
        self.__depth = depth
        self.__span = None
        self.__y_train= y_train
        self.__pruning_potential = pruning_potential

    
    @property
    def value(self):
    
        return self.__value
    

    @property
    def attribute(self):
    
        return self.__attribute
    

    @property
    def left(self):
    
        return self.__left
    

    @property
    def right(self):
    
        return self.__right
    

    @property
    def is_leaf(self):
    
        return self.__is_leaf
    

    @property
    def depth(self):
    
        return self.__depth
    

    @property
    def span(self):
    
        return self.__span
    

    @property
    def y_train(self):
    
        return self.__y_train
    

    @property
    def pruning_potential(self):
    
        return self.__pruning_potential
    

    @left.setter
    def left(self, left_node):

        if isinstance(left_node, Node):

            self.__left = left_node


    @right.setter
    def right(self, right_node):

        if isinstance(right_node, Node):

            self.__right = right_node


    def _find_split(self, x_train, y_train):
        """ Set the node's split rule while by maximizing the information gain

        Args:
            x_train (np.ndarray): Training dataset attributes
            y_train (np.ndarray): Training dataset labels

        Returns:
            None
        """
        max_ig = -np.inf

        # Loop over all the attributes of the training dataset
        for split_attribute in np.arange(x_train.shape[1]):

            # Sort the training dataset according to the selected attribute
            attribute_sorted_idx = np.argsort(x_train[:, split_attribute])
            attribute_sorted = x_train[attribute_sorted_idx, split_attribute]
            y_sorted = y_train[attribute_sorted_idx]
            
            # Find the indices where the sorted labels change
            split_idxs = np.flatnonzero(np.diff(y_sorted) != 0)[::2] + 1

            # Iterate over all the possible split values
            for split_idx in split_idxs:

                split_value = attribute_sorted[split_idx]

                # Correct the split value so that it is a midpoint and it does not
                # lead to an empty dataset when applying the split rule to the
                # training dataset
                if split_value == attribute_sorted.min():

                    split_value += 0.5

                else:

                    split_value -= 0.5

                ig = _compute_ig(attribute_sorted, y_sorted, split_value)
                
                # Store the optimal split rule that maximizes the information gain
                if ig > max_ig:

                    max_ig = ig
                    best_split_value = split_value
                    best_split_attribute = split_attribute

        # Set the optimal split rule
        self.__value = best_split_value
        self.__attribute = best_split_attribute


    def _split(self, x_train, y_train):
        """ Split the training dataset in two according to the node's split rule

        Args:
            x_train (np.ndarray): Training dataset attributes
            y_train (np.ndarray): Training dataset labels

        Returns:
            x_left (np.ndarray): Training dataset attributes passed to the
                left child of this node
            y_left (np.ndarray): Training dataset labels passed to the
                left child of this node
            x_right (np.ndarray): Training dataset attributes passed to the
                right child of this node
            y_right (np.ndarray): Training dataset labels passed to the
                right child of this node
        """
        x_left = x_train[x_train[:, self.__attribute] <= self.__value, :]
        y_left = y_train[x_train[:, self.__attribute] <= self.__value]

        x_right = x_train[x_train[:, self.__attribute] > self.__value, :]
        y_right = y_train[x_train[:, self.__attribute] > self.__value]

        return x_left, y_left, x_right, y_right
    

    def _classify(self, x_test):
        """ Infer a label recursively, given a sample of training dataset attributes

        Args:
            x_test (np.ndarray): Sample of training dataset attributes

        Returns:
            int: Predicted label
        """
        if self.__is_leaf == True:

            return self.__value
        
        else:

            if x_test[self.__attribute] < self.__value:

                return self.__left._classify(x_test)

            else:

                return self.__right._classify(x_test)
    

    def _add_span(self, subtree_span):
        """ Assign x-coordinates to nodes based on the structure of a binary tree """
        self.__span = np.sum(subtree_span) / 2

        if self.__is_leaf == False:

            left_subtree_span = np.array([subtree_span[0], self.__span])
            right_subtree_span = np.array([self.__span, subtree_span[1]])

            self.left._add_span(left_subtree_span)
            self.right._add_span(right_subtree_span)


    def _plot(self, ax):
        """ Plot a node instance based on its coordinates and information """
        if self.__is_leaf == False:

            # Plot the branches of the tree
            ax.plot([self.__span, self.__left.__span],
                    [-self.__depth, -self.__left.__depth],
                    color="black", linewidth=1.5)
            ax.plot([self.__span, self.__right.__span],
                    [-self.__depth, -self.__right.__depth],
                    color="black", linewidth=1.5)

            # Plot the split rule associated with an internal node
            ax.text(self.__span, -self.__depth,
                    f"WiFi [{self.__attribute}] < {self.__value}",
                    fontsize=3,
                    ha="center", va="center",
                    bbox=dict(facecolor="lightblue",
                    edgecolor="black"))

            # Keep plotting the structure of the tree
            self.left._plot(ax)
            self.right._plot(ax)
            
        else:

            # Plot the label associated with a leaf node
            ax.text(self.__span, -self.__depth,
                    f"Room {self.__value}",
                    fontsize=3,
                    ha="center", va="center",
                    bbox=dict(facecolor="lightgreen",
                    edgecolor="black"))
            

    def _collect_prunable_nodes(self, prunable_nodes):
        """ Update a list containing the prunable nodes of the tree """
        # Conditions that a prunable node must meet
        if self.__is_leaf == False:

            if (self.__left.__is_leaf == True and
                self.__right.__is_leaf == True and
                self.__pruning_potential == True):

                prunable_nodes.append(self)

            # Search for more prunable nodes one level below
            self.__left._collect_prunable_nodes(prunable_nodes)
            self.__right._collect_prunable_nodes(prunable_nodes)


    def _back_up(self):
        """ Return the node's attributes that are modified during pruning """
        node_data = {"is_leaf": self.__is_leaf, 
                     "attribute": self.__attribute,
                     "left": self.__left, 
                     "right": self.__right,
                     "value": self.__value}

        return node_data


    def _prune(self):
        """ Prune a node (i.e., convert it to a leaf node)"""
        self.__is_leaf = True
        self.__attribute = None
        self.__left = None
        self.__right = None

        # Use the most common training label as the node's predicted class
        training_label_counts = np.bincount(self.y_train)
        most_frequent_training_label = np.argmax(training_label_counts)

        self.__value = most_frequent_training_label

    
    def _regrow(self, original_node_data):
        """ Unprune a node (i.e., revert it to its original state) """
        self.__is_leaf = original_node_data["is_leaf"]
        self.__attribute = original_node_data["attribute"]
        self.__left = original_node_data["left"]
        self.__right = original_node_data["right"]
        self.__value = original_node_data["value"]

        # Set its pruning potential to False, as its pruning did not improve 
        # the performance
        self.__pruning_potential = False
            

    def _update_tree_depth(self):
        """ Return the updated depth of the tree instance """
        if self.__is_leaf == True:

            updated_tree_depth = self.__depth

        else:

            left_tree_depth = self.__left._update_tree_depth()
            right_tree_depth = self.__right._update_tree_depth()

            updated_tree_depth = max(left_tree_depth, right_tree_depth)

        return updated_tree_depth
    

def _compute_ig(attribute_train, y_train, split_value):
    """ Calculate the information gain

    based on the provided training dataset and the current split rule

    Args:
        attribute_train (np.ndarray): training dataset attribute
        y_train (np.ndarray): training dataset labels
        split_value (float): value related to the current split rule

    Returns:
        float: Computed information gain value using the formula provided
            in the coursework statement
    """
    s_all = _compute_h(y_train)

    # To calculate s_left and s_right, the training dataset labels are
    # split based on the current split rule
    attribute_bool = attribute_train < split_value
    y_left = y_train[attribute_bool == 1]
    y_right = y_train[attribute_bool == 0]

    s_left = _compute_h(y_left)
    s_right = _compute_h(y_right)

    attribute_left_counts = np.sum(attribute_bool)
    attribute_right_counts = len(attribute_bool) - attribute_left_counts
    
    remainder = ((attribute_left_counts/len(attribute_bool)) * s_left + 
                    (attribute_right_counts/len(attribute_bool)) * s_right)

    ig = s_all - remainder

    return ig
    

def _compute_h(y_train):
    """ Calculate H based on the provided training dataset labels

    Args:
        y_train (np.ndarray): training dataset labels

    Returns:
        float: Computed H value using the formula provided in the coursework
            statement
    """
    # Labels with zero counts are removed since log2(0) = -inf
    label_counts = np.bincount(y_train)
    label_counts = label_counts[label_counts != 0]

    h = np.sum(-(label_counts/len(y_train)) * np.log2(label_counts/len(y_train)))

    return h