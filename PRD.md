# Product Requirements Document (PRD)
## SVM IRIS Classifier - Educational Implementation

### 1. Project Overview

**Purpose**: Create an educational Python project demonstrating SVM implementation from first principles (using QP solver) compared with scikit-learn's implementation on the IRIS dataset.

**Target Audience**: Self-studying CS/ML students learning Support Vector Machines.

**Core Value Proposition**: Understand SVM theory by implementing the dual formulation manually and comparing results with industry-standard library.

---

### 2. Objectives

1. Implement a custom SVM classifier using cvxopt's QP solver based on dual formulation
2. Train and evaluate sklearn's SVC on the same dataset
3. Compare both implementations' performance
4. Visualize classification results
5. Maintain code under 150 lines total for core implementation
6. Include comprehensive logging using .env configuration
7. Provide unit tests for validation

---

### 3. Functional Requirements

#### 3.1 Data Management
- **FR-1.1**: Load IRIS dataset from local `iris.csv` file
  - Columns: `sepal_length`, `sepal_width`, `petal_length`, `petal_width`, `species`
  - Three classes: setosa, versicolor, virginica
- **FR-1.2**: Use all 4 features for classification
- **FR-1.3**: Apply feature standardization using StandardScaler
- **FR-1.4**: Use fixed train/test split (marked in CSV or predetermined split ratio)

#### 3.2 Custom QP-SVM Implementation
- **FR-2.1**: Implement linear SVM via dual formulation using cvxopt
  - Soft-margin SVM with C=1.0
  - Linear kernel: K = X X^T
- **FR-2.2**: Multi-class strategy: One-vs-Rest (OvR)
  - Train 3 binary classifiers (one per class)
  - Predict class with highest decision function value
- **FR-2.3**: Solve dual problem:
  ```
  max_α  1^T α - 1/2 α^T (y y^T ⊙ K) α
  s.t.   0 ≤ α_i ≤ C,  Σ α_i y_i = 0
  ```
- **FR-2.4**: Compute w and b from optimal α for each binary classifier
- **FR-2.5**: Include concise mathematical documentation (3-6 lines):
  - Brief primal and dual formulations
  - Mapping to cvxopt matrices (P, q, G, h, A, b)

#### 3.3 Scikit-learn SVM Implementation
- **FR-3.1**: Train sklearn.svm.SVC with:
  - kernel="linear"
  - C=1.0 (same as QP-SVM)
  - decision_function_shape="ovr"
- **FR-3.2**: Use identical train/test split as QP-SVM

#### 3.4 Evaluation & Comparison
- **FR-4.1**: Compute test accuracy for both models
- **FR-4.2**: Print clear comparison output:
  ```
  QP-SVM accuracy: X.XX
  sklearn SVC accuracy: X.XX
  ```
- **FR-4.3**: Optional: Include classification_report if line budget permits

#### 3.5 Visualization
- **FR-5.1**: Create matplotlib plot showing:
  - Test points using first 2 features (sepal length & width)
  - Points colored by true labels
  - Different markers/styles for QP-SVM vs SVC predictions
  - Or: side-by-side subplots
- **FR-5.2**: Display plot with plt.show()

#### 3.6 Logging Configuration
- **FR-6.1**: Use python-dotenv to load .env configuration
- **FR-6.2**: Support configurable log levels via .env:
  - LOG_LEVEL (DEBUG, INFO, WARNING, ERROR)
  - LOG_TO_FILE (True/False)
  - LOG_FILE_PATH (default: logs/svm_classifier.log)
- **FR-6.3**: Log key events:
  - Data loading and preprocessing
  - Training start/completion for each model
  - QP solver convergence status
  - Model evaluation metrics
  - Errors and warnings

#### 3.7 Unit Testing
- **FR-7.1**: Test data loading and validation
- **FR-7.2**: Test feature standardization
- **FR-7.3**: Test QP matrix construction (P, q, G, h, A, b)
- **FR-7.4**: Test binary SVM training and prediction
- **FR-7.5**: Test multi-class OvR prediction logic
- **FR-7.6**: Test comparison with sklearn results (sanity checks)
- **FR-7.7**: Use pytest framework with fixtures for sample data

---

### 4. Non-Functional Requirements

#### 4.1 Code Quality
- **NFR-1.1**: Core implementation ≤ 150 lines (imports, comments, blank lines)
- **NFR-1.2**: Clear, concise English comments explaining:
  - Data loading and splitting
  - QP matrix construction
  - OvR multi-class implementation
  - Evaluation output interpretation
- **NFR-1.3**: Simple procedural code or small helper functions
- **NFR-1.4**: No complex OOP patterns required

#### 4.2 Performance
- **NFR-2.1**: Training completes in reasonable time (<30 seconds on standard hardware)
- **NFR-2.2**: cvxopt solver should converge successfully

#### 4.3 Maintainability
- **NFR-3.1**: Modular code structure for testing
- **NFR-3.2**: Separate configuration from implementation
- **NFR-3.3**: Type hints where beneficial for clarity

#### 4.4 Documentation
- **NFR-4.1**: README with:
  - Project description
  - Setup instructions
  - Usage examples
  - Dependencies
- **NFR-4.2**: Inline mathematical explanations (brief)
- **NFR-4.3**: Docstrings for key functions

---

### 5. Technical Stack

**Core Dependencies**:
- Python 3.8+
- numpy
- pandas
- matplotlib
- scikit-learn
- cvxopt

**Development Dependencies**:
- pytest (testing)
- python-dotenv (configuration)

---

### 6. File Structure

```
L23 - SVM/
├── .env                    # Configuration (log settings)
├── .env.example            # Template for .env
├── iris.csv                # IRIS dataset
├── svm_classifier.py       # Main implementation (<150 lines)
├── test_svm.py             # Unit tests
├── requirements.txt        # Dependencies
├── README.md               # Documentation
├── PRD.md                  # This document
├── TASKS.md                # Implementation tasks
└── logs/                   # Log files (if enabled)
    └── svm_classifier.log
```

---

### 7. Constraints & Limitations

1. **Line Count**: Core implementation must stay under 150 lines
2. **Kernel Type**: Linear kernel only (no RBF, polynomial, etc.)
3. **Hyperparameter Tuning**: Fixed C=1.0, no grid search
4. **Multi-class Strategy**: OvR only (not OvO)
5. **Dataset**: IRIS only (no other datasets)
6. **Visualization**: Simple 2D plots only

---

### 8. Success Criteria

1. ✅ QP-SVM trains successfully and produces predictions
2. ✅ sklearn SVC trains successfully and produces predictions
3. ✅ Both models achieve >85% accuracy on test set
4. ✅ QP-SVM and sklearn SVC produce similar accuracy (within 5%)
5. ✅ Visualization displays correctly
6. ✅ Code stays under 150 lines
7. ✅ All unit tests pass
8. ✅ Logging works correctly with .env configuration
9. ✅ Clear, educational comments explain implementation
10. ✅ Mathematical formulations are documented

---

### 9. Priority Breakdown

**P0 (Must Have)**:
- Correct QP matrix setup and training
- Working OvR multi-class prediction
- sklearn SVC comparison
- Accuracy evaluation
- Basic logging setup

**P1 (Should Have)**:
- Visualization
- Comprehensive unit tests
- Configurable logging via .env
- Mathematical documentation

**P2 (Nice to Have)**:
- Classification report (if lines permit)
- Additional plots
- Performance benchmarking

---

### 10. Open Questions

1. What train/test split ratio should be used? (Suggest 70/30 or 80/20)
2. Should the CSV have explicit train/test column, or should we split programmatically?
3. Should we handle cvxopt solver failures gracefully?
4. What minimum test coverage percentage is expected?

---

### 11. Future Enhancements (Out of Scope)

- Kernel trick with RBF/polynomial kernels
- Hyperparameter tuning (grid search)
- Cross-validation
- ROC curves and AUC metrics
- Interactive visualization
- Support for other datasets
- GUI interface
