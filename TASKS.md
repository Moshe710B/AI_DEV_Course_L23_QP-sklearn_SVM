# Tasks Document
## SVM IRIS Classifier - Implementation Plan

### Overview
This document breaks down the implementation into manageable, sequential tasks organized by priority and dependencies.

---

## Phase 1: Project Setup & Configuration

### Task 1.1: Environment Setup
**Priority**: P0
**Estimated LOC**: N/A
**Dependencies**: None

**Subtasks**:
- [ ] Create project directory structure
- [ ] Create `requirements.txt` with dependencies:
  ```
  numpy>=1.21.0
  pandas>=1.3.0
  matplotlib>=3.4.0
  scikit-learn>=1.0.0
  cvxopt>=1.3.0
  python-dotenv>=0.19.0
  pytest>=7.0.0
  ```
- [ ] Create `.env.example` template
- [ ] Create `.env` file with configuration:
  ```
  LOG_LEVEL=INFO
  LOG_TO_FILE=True
  LOG_FILE_PATH=logs/svm_classifier.log
  ```
- [ ] Create `logs/` directory
- [ ] Add `.gitignore` (include `.env`, `logs/`, `__pycache__/`)

**Acceptance Criteria**:
- All directories exist
- requirements.txt is complete
- .env.example provided as template

---

### Task 1.2: Sample Data Preparation
**Priority**: P0
**Estimated LOC**: N/A
**Dependencies**: None

**Subtasks**:
- [ ] Create or obtain `iris.csv` with columns:
  - sepal_length, sepal_width, petal_length, petal_width, species
- [ ] Verify CSV contains 150 rows (50 per class)
- [ ] Add train/test split marker (column) OR document split strategy
- [ ] Validate data integrity (no missing values, correct types)

**Acceptance Criteria**:
- iris.csv exists in project root
- Data loads successfully with pandas
- Three classes present: setosa, versicolor, virginica

---

## Phase 2: Core Implementation (Main Script)

### Task 2.1: Imports and Configuration Setup
**Priority**: P0
**Estimated LOC**: ~15 lines
**Dependencies**: Task 1.1

**Subtasks**:
- [ ] Import required libraries (numpy, pandas, matplotlib, sklearn, cvxopt)
- [ ] Import logging and dotenv
- [ ] Load .env configuration
- [ ] Setup logging configuration based on .env variables
- [ ] Add module-level docstring
- [ ] Add mathematical formulation comments:
  - Primal SVM formulation
  - Dual SVM formulation
  - Mapping to cvxopt matrices (P, q, G, h, A, b)

**Code Structure**:
```python
"""
SVM IRIS Classifier - Dual Formulation vs sklearn

Primal SVM: min_{w,b} (1/2)||w||^2 + C Σ ξ_i  s.t. y_i(w·x_i + b) ≥ 1-ξ_i, ξ_i≥0
Dual SVM:   max_α 1^T α - (1/2)α^T(yy^T⊙K)α  s.t. 0≤α_i≤C, Σα_i y_i=0

cvxopt.qp(P,q,G,h,A,b): minimize (1/2)x^T P x + q^T x
  P = yy^T ⊙ K,  q = -1,  G/h = box constraints,  A/b = Σα_i y_i = 0
"""
import numpy as np
import pandas as pd
# ... other imports
```

**Acceptance Criteria**:
- All imports work without errors
- Logging configured correctly
- Mathematical documentation present and clear

---

### Task 2.2: Data Loading and Preprocessing
**Priority**: P0
**Estimated LOC**: ~10 lines
**Dependencies**: Task 1.2, Task 2.1

**Subtasks**:
- [ ] Load iris.csv using pandas
- [ ] Extract features (X) and labels (y)
- [ ] Split into train/test sets (use fixed split)
- [ ] Standardize features using StandardScaler (fit on train only)
- [ ] Log data loading success
- [ ] Add comments explaining data flow

**Code Structure**:
```python
# Load and split data
df = pd.read_csv('iris.csv')
# ... split logic
# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

**Acceptance Criteria**:
- Data loads successfully
- Train/test split is correct and reproducible
- Features are standardized
- Shapes are logged

---

### Task 2.3: QP-SVM Binary Classifier Function
**Priority**: P0
**Estimated LOC**: ~30 lines
**Dependencies**: Task 2.2

**Subtasks**:
- [ ] Create function `train_binary_svm(X, y, C=1.0)` that:
  - Constructs Gram matrix K = X @ X.T
  - Builds cvxopt matrices P, q, G, h, A, b
  - Solves QP problem using cvxopt.solvers.qp
  - Extracts α from solution
  - Computes w and b from α
  - Returns (w, b, α)
- [ ] Add detailed comments for matrix construction
- [ ] Log QP solver status
- [ ] Handle solver convergence failures

**Code Structure**:
```python
def train_binary_svm(X, y, C=1.0):
    """Train binary linear SVM using dual formulation via cvxopt."""
    n = len(y)
    K = X @ X.T  # Gram matrix for linear kernel

    # Build QP matrices: P = yy^T ⊙ K
    P = cvxopt.matrix(np.outer(y, y) * K)
    q = cvxopt.matrix(-np.ones(n))
    # ... G, h, A, b for constraints

    sol = cvxopt.solvers.qp(P, q, G, h, A, b)
    alpha = np.array(sol['x']).flatten()

    # Compute w = Σ α_i y_i x_i
    w = (alpha * y) @ X
    # Compute b from support vectors
    # ...
    return w, b, alpha
```

**Acceptance Criteria**:
- Function trains successfully on binary problem
- QP solver converges
- w and b are computed correctly
- Comments explain each matrix clearly

---

### Task 2.4: Multi-class OvR Implementation
**Priority**: P0
**Estimated LOC**: ~20 lines
**Dependencies**: Task 2.3

**Subtasks**:
- [ ] Create function `train_multiclass_svm(X, y, C=1.0)` that:
  - Identifies unique classes
  - For each class, creates binary labels (+1 vs -1)
  - Calls train_binary_svm for each class
  - Stores (w, b) for each classifier
  - Returns list of classifiers and class labels
- [ ] Create function `predict_multiclass(X, classifiers, classes)` that:
  - Computes decision function for each classifier
  - Returns class with highest decision value
- [ ] Log training progress for each binary classifier

**Code Structure**:
```python
def train_multiclass_svm(X, y, C=1.0):
    """Train OvR multi-class SVM."""
    classes = np.unique(y)
    classifiers = []
    for cls in classes:
        y_binary = np.where(y == cls, 1, -1)
        w, b, alpha = train_binary_svm(X, y_binary, C)
        classifiers.append((w, b))
    return classifiers, classes

def predict_multiclass(X, classifiers, classes):
    """Predict using OvR strategy."""
    scores = np.array([X @ w + b for w, b in classifiers]).T
    return classes[np.argmax(scores, axis=1)]
```

**Acceptance Criteria**:
- Trains 3 binary classifiers successfully
- Predictions return correct class labels
- OvR logic is clear and commented

---

### Task 2.5: Sklearn SVC Training
**Priority**: P0
**Estimated LOC**: ~5 lines
**Dependencies**: Task 2.2

**Subtasks**:
- [ ] Train sklearn.svm.SVC with:
  - kernel="linear"
  - C=1.0
  - decision_function_shape="ovr"
- [ ] Use same X_train, y_train as QP-SVM
- [ ] Log training completion

**Code Structure**:
```python
# Train sklearn SVC for comparison
svc = SVC(kernel='linear', C=1.0, decision_function_shape='ovr')
svc.fit(X_train, y_train)
```

**Acceptance Criteria**:
- SVC trains without errors
- Uses same hyperparameters as QP-SVM

---

### Task 2.6: Evaluation and Comparison
**Priority**: P0
**Estimated LOC**: ~10 lines
**Dependencies**: Task 2.4, Task 2.5

**Subtasks**:
- [ ] Predict on test set using both models
- [ ] Compute accuracy for both models
- [ ] Print comparison in clear format
- [ ] Log accuracies
- [ ] Optional: Add classification_report if lines permit

**Code Structure**:
```python
# Evaluate both models
y_pred_qp = predict_multiclass(X_test, qp_classifiers, classes)
y_pred_svc = svc.predict(X_test)

acc_qp = accuracy_score(y_test, y_pred_qp)
acc_svc = accuracy_score(y_test, y_pred_svc)

print(f"QP-SVM accuracy: {acc_qp:.4f}")
print(f"sklearn SVC accuracy: {acc_svc:.4f}")
```

**Acceptance Criteria**:
- Both accuracies computed correctly
- Output is clear and formatted
- Results are logged

---

### Task 2.7: Visualization
**Priority**: P1
**Estimated LOC**: ~15 lines
**Dependencies**: Task 2.6

**Subtasks**:
- [ ] Extract first 2 features from test set
- [ ] Create scatter plot with:
  - Points colored by true labels
  - Different markers for QP-SVM vs SVC predictions
  - Or: side-by-side subplots
- [ ] Add legend, labels, title
- [ ] Call plt.show()
- [ ] Keep code concise to fit line budget

**Code Structure**:
```python
# Visualize results using first 2 features
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='viridis', edgecolors=y_pred_qp)
plt.title('QP-SVM')

plt.subplot(1, 2, 2)
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='viridis', edgecolors=y_pred_svc)
plt.title('sklearn SVC')

plt.show()
```

**Acceptance Criteria**:
- Plot displays correctly
- Visualization is informative
- Code fits within line budget

---

### Task 2.8: Main Execution Block
**Priority**: P0
**Estimated LOC**: ~5 lines
**Dependencies**: All Task 2 subtasks

**Subtasks**:
- [ ] Add `if __name__ == "__main__":` block
- [ ] Call functions in correct order
- [ ] Handle exceptions gracefully
- [ ] Log completion

**Code Structure**:
```python
if __name__ == "__main__":
    # Load and preprocess data
    # Train QP-SVM
    # Train sklearn SVC
    # Evaluate and compare
    # Visualize
    logging.info("SVM comparison complete")
```

**Acceptance Criteria**:
- Script runs end-to-end without errors
- All outputs are generated
- Total lines ≤ 150

---

## Phase 3: Testing

### Task 3.1: Test Data Loading
**Priority**: P1
**Estimated LOC**: ~20 lines
**Dependencies**: Task 2.2

**Subtasks**:
- [ ] Create `test_svm.py`
- [ ] Add pytest fixtures for sample data
- [ ] Test CSV loading
- [ ] Test train/test split
- [ ] Test feature standardization
- [ ] Verify shapes and data types

**Test Cases**:
```python
def test_load_data():
    """Test data loading from CSV."""
    df = pd.read_csv('iris.csv')
    assert len(df) == 150
    assert 'species' in df.columns
    assert len(df['species'].unique()) == 3

def test_standardization():
    """Test feature scaling."""
    # Verify mean ≈ 0, std ≈ 1
```

**Acceptance Criteria**:
- Tests pass
- Data loading is validated

---

### Task 3.2: Test QP Matrix Construction
**Priority**: P1
**Estimated LOC**: ~25 lines
**Dependencies**: Task 2.3

**Subtasks**:
- [ ] Create fixture with small synthetic binary problem
- [ ] Test Gram matrix computation
- [ ] Test P, q, G, h, A, b matrix shapes
- [ ] Test QP solver convergence on toy data
- [ ] Verify w and b are computed

**Test Cases**:
```python
def test_qp_matrices():
    """Test QP matrix construction."""
    X = np.array([[1, 2], [2, 3], [3, 1]])
    y = np.array([1, 1, -1])
    # Test matrix shapes
    # Test solver runs

def test_binary_svm():
    """Test binary SVM training."""
    # Simple linearly separable problem
    # Verify classifier separates correctly
```

**Acceptance Criteria**:
- Matrix shapes are correct
- QP solver runs successfully
- Binary classifier works on toy data

---

### Task 3.3: Test Multi-class Logic
**Priority**: P1
**Estimated LOC**: ~20 lines
**Dependencies**: Task 2.4

**Subtasks**:
- [ ] Test OvR classifier training
- [ ] Test prediction logic
- [ ] Verify correct class selection (highest score)
- [ ] Test with known IRIS subset

**Test Cases**:
```python
def test_multiclass_ovr():
    """Test OvR multi-class training and prediction."""
    # Use small IRIS subset
    # Verify 3 classifiers trained
    # Verify predictions are valid class labels

def test_prediction_logic():
    """Test decision function and argmax logic."""
    # Mock decision scores
    # Verify correct class selected
```

**Acceptance Criteria**:
- Multi-class training produces 3 classifiers
- Predictions are correct class labels
- OvR logic is validated

---

### Task 3.4: Test Sklearn Comparison
**Priority**: P1
**Estimated LOC**: ~15 lines
**Dependencies**: Task 2.5, Task 2.6

**Subtasks**:
- [ ] Test that both models train on same data
- [ ] Test that accuracies are within reasonable range
- [ ] Sanity check: both models perform better than random (>33%)
- [ ] Verify prediction shapes match

**Test Cases**:
```python
def test_model_comparison():
    """Test QP-SVM vs sklearn SVC comparison."""
    # Train both models
    # Verify both accuracy > 0.85
    # Verify accuracy difference < 0.1

def test_sanity_checks():
    """Sanity checks for model performance."""
    # Both models better than random baseline
```

**Acceptance Criteria**:
- Both models perform well
- Comparison is fair (same data)
- Tests validate reasonable performance

---

### Task 3.5: Test Logging
**Priority**: P2
**Estimated LOC**: ~15 lines
**Dependencies**: Task 2.1

**Subtasks**:
- [ ] Test .env loading
- [ ] Test log level configuration
- [ ] Test file logging (if enabled)
- [ ] Verify log messages are written

**Test Cases**:
```python
def test_logging_config(tmp_path):
    """Test logging configuration from .env."""
    # Mock .env with different settings
    # Verify logger uses correct level
    # Verify log file created (if enabled)
```

**Acceptance Criteria**:
- Logging configuration works
- Log files written correctly

---

### Task 3.6: Integration Test
**Priority**: P1
**Estimated LOC**: ~20 lines
**Dependencies**: All Task 2 and Task 3 subtasks

**Subtasks**:
- [ ] Test end-to-end execution
- [ ] Verify all outputs generated
- [ ] Test with full IRIS dataset
- [ ] Verify no errors or warnings

**Test Cases**:
```python
def test_end_to_end():
    """Test complete workflow."""
    # Run main script programmatically
    # Verify accuracies computed
    # Verify plot generated (or mock plt.show())
```

**Acceptance Criteria**:
- Complete workflow runs without errors
- All expected outputs present

---

## Phase 4: Documentation

### Task 4.1: README Creation
**Priority**: P1
**Estimated LOC**: N/A
**Dependencies**: All Phase 2 and Phase 3 tasks

**Subtasks**:
- [ ] Write project description
- [ ] Add installation instructions
- [ ] Add usage examples
- [ ] Document .env configuration options
- [ ] Add mathematical background (brief)
- [ ] Include sample output
- [ ] Add troubleshooting section

**Acceptance Criteria**:
- README is clear and complete
- Installation steps work
- Usage examples are correct

---

### Task 4.2: Code Documentation
**Priority**: P1
**Estimated LOC**: Included in 150-line budget
**Dependencies**: Task 2.8

**Subtasks**:
- [ ] Add docstrings to all functions
- [ ] Ensure inline comments are clear
- [ ] Verify mathematical explanations are present
- [ ] Check code readability

**Acceptance Criteria**:
- All functions have docstrings
- Code is self-documenting
- Comments explain "why" not just "what"

---

## Phase 5: Final Review & Optimization

### Task 5.1: Line Count Optimization
**Priority**: P0
**Estimated LOC**: N/A
**Dependencies**: Task 2.8

**Subtasks**:
- [ ] Count total lines in svm_classifier.py
- [ ] If >150 lines, optimize:
  - Combine similar operations
  - Reduce verbose comments
  - Remove unnecessary blank lines
  - Simplify visualization
- [ ] Ensure code remains readable

**Acceptance Criteria**:
- Main script ≤ 150 lines
- Code quality not compromised
- All functionality intact

---

### Task 5.2: Testing Coverage
**Priority**: P1
**Estimated LOC**: N/A
**Dependencies**: All Task 3 subtasks

**Subtasks**:
- [ ] Run pytest with coverage
- [ ] Aim for >80% coverage
- [ ] Add missing tests if needed
- [ ] Verify all critical paths tested

**Acceptance Criteria**:
- All tests pass
- Coverage >80%
- Critical functionality covered

---

### Task 5.3: Final Validation
**Priority**: P0
**Estimated LOC**: N/A
**Dependencies**: All previous tasks

**Subtasks**:
- [ ] Run complete workflow on fresh environment
- [ ] Verify all requirements installed correctly
- [ ] Test with different .env configurations
- [ ] Ensure reproducible results
- [ ] Check all files present

**Acceptance Criteria**:
- Clean install works
- All outputs correct
- No errors or warnings
- Project meets all PRD requirements

---

## Summary of Deliverables

1. **Code Files**:
   - svm_classifier.py (~150 lines)
   - test_svm.py (~115 lines)

2. **Configuration**:
   - .env (user-specific)
   - .env.example (template)
   - requirements.txt

3. **Data**:
   - iris.csv

4. **Documentation**:
   - README.md
   - PRD.md (this document)
   - TASKS.md (this document)

5. **Output**:
   - logs/ directory (if enabled)
   - Accuracy comparison (console output)
   - Visualization (matplotlib plot)

---

## Estimated Timeline

- Phase 1 (Setup): 30 minutes
- Phase 2 (Core Implementation): 3-4 hours
- Phase 3 (Testing): 2-3 hours
- Phase 4 (Documentation): 1 hour
- Phase 5 (Review): 1 hour

**Total**: 7-9 hours

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| QP solver doesn't converge | Add solver options, regularization, data validation |
| Exceeds 150-line limit | Prioritize core functionality, simplify visualization |
| Poor accuracy | Verify data preprocessing, check QP formulation |
| Tests fail | Debug incrementally, use toy data first |
| cvxopt installation issues | Provide conda/pip alternatives in README |

---

## Success Checklist

- [ ] All dependencies installed
- [ ] iris.csv loads successfully
- [ ] QP-SVM trains and predicts correctly
- [ ] sklearn SVC trains and predicts correctly
- [ ] Both models achieve >85% accuracy
- [ ] Accuracies within 5% of each other
- [ ] Visualization displays correctly
- [ ] Main script ≤ 150 lines
- [ ] All unit tests pass (>80% coverage)
- [ ] Logging works with .env configuration
- [ ] README complete and accurate
- [ ] Code is clean, commented, and educational
