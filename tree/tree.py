import copy
import numpy as np
import matplotlib.pyplot as plt
from tree.node import Node
from evaluation.evaluate import evaluate

class Tree:

    def __init__(self, max_depth=np.inf):
        """ Construct a Tree instance

        Args:
            max_depth (int): Maximum tree depth of the instance

        Returns:
            None
        """
        self.__max_depth = max_depth
        self.__root = None
        self.__depth = 0


    @property
    def max_depth(self):

        return self.__max_depth
    

    @property
    def root(self):

        return self.__root


    @property
    def depth(self):

        return self.__depth


    def fit(self, x_train, y_train):
        """ Train a Tree instance

        Args:
            x_train (np.ndarray): Training dataset attributes
            y_test (np.ndarray): Training dataset labels

        Returns:
            None
        """
        tree_root, tree_depth = self.__decision_tree_learning(x_train,
                                                              y_train)

        self.__root = tree_root
        self.__depth = tree_depth


    def __decision_tree_learning(self, x_train, y_train, depth=0):
        """ Recursive private method that trains a Tree instance

        Args:
            x_train (np.ndarray): Training dataset attributes
            y_test (np.ndarray): Training dataset labels
            depth (int): Depth of a node in the Tree instance

        Returns:
            node (Node): Node of the Tree instance (i.e., root node)
            tree_depth (int): Depth of the trained Tree instance
        """
        # Create a leaf node if the training dataset is pure or the maximum
        # tree depth has been already reached
        if len(np.unique(y_train)) == 1 or depth == self.__max_depth:

            label_counts = np.bincount(y_train)
            leaf_label = np.argmax(label_counts)

            node = Node(value=leaf_label, is_leaf=True, depth=depth,
                        pruning_potential=False)

            tree_depth = depth
        
        # Otherwise, create an internal node
        else:

            node = Node(is_leaf=False, depth=depth, y_train=y_train,
                        pruning_potential=True)
            
            # Find the best split rule for the internal node
            node._find_split(x_train, y_train)

            # Before expanding the tree, split the training dataset based on
            # the aforementioned split rules
            x_left, y_left, x_right, y_right = node._split(x_train, y_train)

            # Expand the tree 
            left_node, left_tree_depth = self.__decision_tree_learning(
                x_left, y_left, depth+1)
            right_node, right_tree_depth = self.__decision_tree_learning(
                x_right, y_right, depth+1)
            
            node.left = left_node
            node.right = right_node
            
            # Store the depth of the trained tree
            tree_depth = max(left_tree_depth, right_tree_depth)

        return node, tree_depth
    

    def predict(self, x_test):
        """ Infer labels from the provided test dataset attributes

        Args:
            x_test (np.ndarray): Test dataset attributes

        Returns:
            np.ndarray: Test dataset labels predicted by the trained tree
        """
        y_predict = np.zeros((x_test.shape[0],))

        for idx, sample in enumerate(x_test):

            y_predict[idx] = self.__root._classify(sample)

        return y_predict
    

    def visualize(self, image_name):
        """ Plot the Tree instance

        Args:
            image_name (str): Name of the file containing the plotted tree

        Returns:
            None
        """
        # Assign x-coordinates to the tree nodes for plotting
        tree_span = [0, self.__depth]

        self.__root._add_span(tree_span)

        fig= plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(111)

        # Plot the tree
        self.__root._plot(ax)

        ax.set_xlim(tree_span)
        ax.set_ylim([0, -self.__depth])
        ax.invert_yaxis()
        ax.axis("off")
        ax.set_title(image_name.split('.')[0].replace('_', ' ').title(), pad=10)

        # Save the plotted tree as an image
        plt.savefig(image_name, dpi=1000, bbox_inches="tight")


    def copy(self):
        """ Return an independent copy of the whole Tree instance """
        return copy.deepcopy(self)
    

    def prune(self, x_valid, y_valid, inplace=True):
        """ Prune the trained Tree instance

        Args:
            x_valid (np.ndarray): Validation dataset attributes
            y_valid (np.ndarray): Validation dataset labels
            inplace (bool): Variable that specifies whether the actual
                Tree instance needs to be pruned

        Returns:
            Tree: If inplace is set to False, an independent copy of
                the actual Tree instance is pruned and returned
        """
        if inplace:

            tree = self

        else:

            tree = self.copy()

        # The accuracy of the unpruned tree is stored
        max_accuracy = evaluate(x_valid, y_valid, tree)

        # Look for prunable nodes
        prunable_nodes = []
        tree.__root._collect_prunable_nodes(prunable_nodes)

        # Stop pruning when no more nodes can be pruned
        while len(prunable_nodes) != 0:

            for prunable_node in prunable_nodes:

                original_node_data = prunable_node._back_up()

                prunable_node._prune()

                # After pruning a node, check whether the accuracy has increaseds
                accuracy = evaluate(x_valid, y_valid, tree)

                # If so, keep the pruned node and update the maximum accuracy
                if accuracy >= max_accuracy:

                    max_accuracy = accuracy

                # Otherwise, revert the pruned node
                else:

                    prunable_node._regrow(original_node_data)

            # Look for prunable nodes
            prunable_nodes.clear()
            tree.__root._collect_prunable_nodes(prunable_nodes)

        # Update the depth of the tree since it has been pruned
        tree.__update_depth()

        if inplace:

            return None
        
        else:

            return tree

    def __update_depth(self):
        """ Recalculate the depth of the Tree instance """
        updated_tree_depth = self.__root._update_tree_depth()

        self.__depth = updated_tree_depth