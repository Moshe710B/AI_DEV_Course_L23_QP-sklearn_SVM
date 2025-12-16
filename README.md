# SVM IRIS Classifier - Dual Formulation vs sklearn

An educational implementation comparing custom SVM (using QP solver) with scikit-learn's implementation on the IRIS dataset.

## Overview

This project demonstrates:
1. **Custom SVM implementation** using the dual formulation with `cvxopt`'s QP solver
2. **Multi-class classification** using One-vs-Rest (OvR) strategy
3. **Performance comparison** with `sklearn.svm.SVC`
4. **Visualization** of classification results
5. **Comprehensive logging** via `.env` configuration
6. **Unit tests** for validation

![QP-SVM Vs sklearn](QP-SVM%20Vs%20sklearn.jpg)

## Mathematical Background

### Primal SVM Formulation
```
minimize: (1/2)||w||² + C Σ ξᵢ
subject to: yᵢ(w·xᵢ + b) ≥ 1 - ξᵢ, ξᵢ ≥ 0
```

### Dual SVM Formulation
```
maximize: 1ᵀα - (1/2)αᵀ(yyᵀ ⊙ K)α
subject to: 0 ≤ αᵢ ≤ C, Σ αᵢyᵢ = 0
```

Where `K = X Xᵀ` is the Gram matrix for linear kernel.

### Mapping to cvxopt
```
cvxopt.solvers.qp(P, q, G, h, A, b)
  P = yyᵀ ⊙ K   (Gram matrix weighted by labels)
  q = -1         (coefficient for α)
  G/h = box constraints (0 ≤ α ≤ C)
  A/b = equality constraint (Σ αᵢyᵢ = 0)
```

## Project Structure

```
L23 - SVM/
├── .env                    # Configuration (log settings)
├── .env.example            # Template for .env
├── .gitignore              # Git ignore rules
├── iris.csv                # IRIS dataset (150 samples, 3 classes)
├── svm_classifier.py       # Main implementation (132 lines)
├── test_svm.py             # Unit tests
├── requirements.txt        # Dependencies
├── README.md               # This file
├── PRD.md                  # Product requirements document
├── TASKS.md                # Implementation tasks
└── logs/                   # Log files (if enabled)
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone or navigate to the project directory**:
   ```bash
   cd "c:\Users\user\Desktop\Moshe H2 2024\AI DEV Course\L23 - SVM"
   ```

2. **Create virtual environment** (recommended):
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure logging** (optional):
   - Copy `.env.example` to `.env`
   - Edit `.env` to customize logging settings:
     ```
     LOG_LEVEL=INFO           # DEBUG, INFO, WARNING, ERROR, CRITICAL
     LOG_TO_FILE=True         # True or False
     LOG_FILE_PATH=logs/svm_classifier.log
     ```

## Usage

### Run the classifier

```bash
python svm_classifier.py
```

### Expected Output

```
INFO: Loading IRIS dataset
INFO: Train size: 105, Test size: 45
INFO: Training QP-SVM (OvR)
INFO: Training binary SVM 1/3 for class 'setosa'
INFO: Training binary SVM 2/3 for class 'versicolor'
INFO: Training binary SVM 3/3 for class 'virginica'
INFO: Training sklearn SVC

QP-SVM accuracy: 0.9778
sklearn SVC accuracy: 0.9778

INFO: Displaying visualization
```

The script will display a matplotlib figure showing:
- **Left plot**: QP-SVM predictions (misclassifications marked with X)
- **Right plot**: sklearn SVC predictions (misclassifications marked with X)

### Run tests

```bash
# Run all tests
pytest test_svm.py -v

# Run with coverage
pytest test_svm.py --cov=svm_classifier --cov-report=html

# Run specific test class
pytest test_svm.py::TestBinarySVM -v

# Run specific test
pytest test_svm.py::TestIRISClassification::test_iris_classification_accuracy -v
```

### Expected Test Results

```
test_svm.py::TestDataLoading::test_iris_csv_exists PASSED
test_svm.py::TestDataLoading::test_iris_csv_structure PASSED
test_svm.py::TestDataLoading::test_iris_classes PASSED
test_svm.py::TestDataLoading::test_feature_standardization PASSED
test_svm.py::TestBinarySVM::test_binary_svm_trains PASSED
test_svm.py::TestBinarySVM::test_binary_svm_separates_data PASSED
test_svm.py::TestBinarySVM::test_binary_svm_with_different_C PASSED
test_svm.py::TestBinarySVM::test_gram_matrix_construction PASSED
test_svm.py::TestMulticlassSVM::test_multiclass_svm_trains PASSED
test_svm.py::TestMulticlassSVM::test_multiclass_prediction PASSED
test_svm.py::TestMulticlassSVM::test_multiclass_accuracy PASSED
test_svm.py::TestMulticlassSVM::test_ovr_strategy PASSED
test_svm.py::TestIRISClassification::test_iris_classification_accuracy PASSED
test_svm.py::TestIRISClassification::test_sklearn_comparison PASSED
test_svm.py::TestIRISClassification::test_better_than_random PASSED
test_svm.py::TestLogging::test_env_file_exists PASSED
test_svm.py::TestLogging::test_env_variables PASSED
test_svm.py::TestLogging::test_log_level_valid PASSED
test_svm.py::TestEdgeCases::test_small_dataset PASSED
test_svm.py::TestEdgeCases::test_predict_single_sample PASSED
test_svm.py::TestEdgeCases::test_decision_scores PASSED

===================== 21 passed in X.XXs =====================
```

## Implementation Details

### QP-SVM Algorithm

1. **Data Preprocessing**:
   - Load IRIS dataset from CSV
   - Split into train/test (70/30)
   - Standardize features (zero mean, unit variance)

2. **Binary SVM Training** (for each class in OvR):
   - Construct Gram matrix: `K = X Xᵀ`
   - Build QP matrices: `P = yyᵀ ⊙ K, q = -1, G/h, A/b`
   - Solve dual problem using `cvxopt.solvers.qp`
   - Extract optimal α values
   - Compute `w = Σ αᵢyᵢxᵢ` and `b` from support vectors

3. **Multi-class Prediction** (OvR strategy):
   - Compute decision function for each binary classifier: `f(x) = w·x + b`
   - Select class with highest decision value

4. **Evaluation**:
   - Compare QP-SVM vs sklearn SVC on same test set
   - Visualize results using first two features

### Key Features

- **Soft-margin SVM**: Uses C=1.0 parameter
- **Linear kernel**: K(x, x') = x·x'
- **OvR strategy**: 3 binary classifiers for 3-class problem
- **Support vector detection**: Identifies SVs where 0 < α < C
- **Logging**: Configurable via .env file

## Configuration

### .env Options

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) |
| `LOG_TO_FILE` | `True` | Enable file logging |
| `LOG_FILE_PATH` | `logs/svm_classifier.log` | Path to log file |

## Troubleshooting

### cvxopt Installation Issues

If you encounter issues installing cvxopt:

**Windows**:
```bash
# Try using conda
conda install -c conda-forge cvxopt

# Or use pre-built wheel
pip install cvxopt --find-links https://www.lfd.uci.edu/~gohlke/pythonlibs/
```

**Linux/Mac**:
```bash
# Install build dependencies
sudo apt-get install libopenblas-dev liblapack-dev  # Ubuntu/Debian
brew install openblas lapack  # macOS

pip install cvxopt
```

### QP Solver Not Converging

If the QP solver fails to converge:
- Check data preprocessing (standardization)
- Try different C values (0.1, 1.0, 10.0)
- Verify data is linearly separable or near-separable
- Check for NaN or infinite values in data

### Poor Accuracy

If accuracy is low (<85%):
- Verify data is loaded correctly
- Check train/test split is stratified
- Ensure features are standardized
- Verify QP formulation (P, q, G, h, A, b matrices)

### Tests Failing

If tests fail:
```bash
# Run with verbose output
pytest test_svm.py -v -s

# Run specific failing test
pytest test_svm.py::TestClassName::test_method -v -s

# Check logs
cat logs/svm_classifier.log  # if LOG_TO_FILE=True
```

## Performance

### Expected Results

| Metric | QP-SVM | sklearn SVC |
|--------|--------|-------------|
| Train time | ~1-2 sec | ~0.1 sec |
| Test accuracy | >95% | >95% |
| Difference | <5% | - |

### Computational Complexity

- **Training**: O(n²) for Gram matrix, O(n³) for QP solver
- **Prediction**: O(n·d) where n = support vectors, d = features
- **Memory**: O(n²) for Gram matrix

## Code Quality

### Line Count

```bash
# Main implementation
python -c "with open('svm_classifier.py') as f: print(f'Lines: {len(f.readlines())}')"
# Output: Lines: 132 (under 150-line limit ✓)
```

### Test Coverage

```bash
pytest test_svm.py --cov=svm_classifier --cov-report=term
# Expected: >80% coverage
```

## Educational Notes

### Why Dual Formulation?

1. **Kernel trick**: Allows non-linear classification (not used here, but extensible)
2. **Support vectors**: Only SVs (sparse α) contribute to decision function
3. **Convex optimization**: Guaranteed global optimum

### OvR vs OvO

- **OvR** (One-vs-Rest): Trains K classifiers for K classes (used here)
- **OvO** (One-vs-One): Trains K(K-1)/2 classifiers
- OvR is simpler and scales better for many classes

### Support Vectors

Support vectors are training points where:
- `0 < α < C` (on the margin)
- `α = C` (violating margin, inside or wrong side)

They define the decision boundary.

## References

- **SVM Tutorial**: [Andrew Ng's CS229 Notes](http://cs229.stanford.edu/notes/)
- **cvxopt Documentation**: [cvxopt.org](https://cvxopt.org/)
- **IRIS Dataset**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris)
- **sklearn SVC**: [scikit-learn.org](https://scikit-learn.org/stable/modules/svm.html)

## License

This is an educational project for self-study purposes.

## Authors

Created for AI DEV Course - L23 SVM module.

## Contributing

This is a learning project. Feel free to:
- Experiment with different C values
- Try different kernels (RBF, polynomial)
- Implement OvO strategy
- Add cross-validation
- Extend to other datasets

## Changelog

### v1.0 (2024)
- Initial implementation
- QP-SVM with linear kernel
- OvR multi-class strategy
- sklearn comparison
- Comprehensive unit tests
- Logging via .env configuration
- Documentation (PRD, Tasks, README)
