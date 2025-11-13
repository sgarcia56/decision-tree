# Introduction to ML - Decision Tree Coursework

This project implements a **decision tree algorithm** to determine which **room number** you are in based on **WiFi signal strengths** collected from a mobile phone.

---

## Project Structure
```
│
├── main.py # Entry point to run experiments
├── tree/
│  ├── __init__.py
│  ├── node.py # Node class definition
│  ├── tree.py # Tree class definition
│
├── misc/
│  ├── __init__.py
│  ├── load_data.py # Reads and returns the clean and noisy datasets
│
├── data/ # Contains clean_dataset.txt and noisy_dataset.txt
│
├── evaluation/ 
│ ├── __init__.py
│ ├── cross_validation.py # Perform cross validation and return results
│ ├── evaluate.py # Return the accuracy of the trained tree on test data
│ ├── metrics.py  # Compute the cross validation classification metrics
│
├── requirements.txt # Dependencies (matplotlib, numpy)
└── README.md # This file

```

---

## How to run this code:

### 1. Clone this repository.

### 2. Create a Python virtual environment and install the packages specified in the requirements file.

### 3. Activate the Python virtual environment.

### 4. Run the main script:
```bash
python main.py
```

### 5. Deactivate the Python virtual environment.

## Output:

This code creates and trains a decision tree on the clean and noisy datasets, generates cross validation classification metrics before
and after pruning across both datasets, as well as generates a visualisation of the tree fit on clean dataset.





