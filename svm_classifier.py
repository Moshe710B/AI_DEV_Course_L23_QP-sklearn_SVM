"""
SVM IRIS Classifier - Dual Formulation vs sklearn

Primal SVM: min_{w,b} (1/2)||w||^2 + C Σ ξ_i  s.t. y_i(w·x_i + b) ≥ 1-ξ_i, ξ_i≥0
Dual SVM:   max_α 1^T α - (1/2)α^T(yy^T⊙K)α  s.t. 0≤α_i≤C, Σα_i y_i=0

cvxopt.qp(P,q,G,h,A,b): minimize (1/2)x^T P x + q^T x
  P = yy^T ⊙ K,  q = -1,  G/h = box constraints,  A/b = Σα_i y_i = 0
"""
import os, logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import cvxopt
from dotenv import load_dotenv

# Load .env and setup logging
load_dotenv()
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
LOG_TO_FILE = os.getenv('LOG_TO_FILE', 'False').lower() == 'true'
LOG_FILE_PATH = os.getenv('LOG_FILE_PATH', 'logs/svm_classifier.log')
handlers = [logging.StreamHandler()]
if LOG_TO_FILE:
    os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
    handlers.append(logging.FileHandler(LOG_FILE_PATH))
logging.basicConfig(level=LOG_LEVEL, format='%(levelname)s: %(message)s', handlers=handlers)
cvxopt.solvers.options['show_progress'] = False

def train_binary_svm(X, y, C=1.0):
    """Train binary linear SVM using dual formulation via cvxopt."""
    n = len(y)
    K = X @ X.T  # Gram matrix for linear kernel
    P = cvxopt.matrix(np.outer(y, y) * K)
    q = cvxopt.matrix(-np.ones(n))
    G = cvxopt.matrix(np.vstack([-np.eye(n), np.eye(n)]))
    h = cvxopt.matrix(np.hstack([np.zeros(n), np.ones(n) * C]))
    A = cvxopt.matrix(y.reshape(1, -1).astype(float))
    b = cvxopt.matrix(np.zeros(1))
    sol = cvxopt.solvers.qp(P, q, G, h, A, b)
    alpha = np.array(sol['x']).flatten()
    # Compute w = Σ α_i y_i x_i
    w = (alpha * y) @ X
    # Compute b from support vectors (α > threshold)
    sv_idx = np.where((alpha > 1e-5) & (alpha < C - 1e-5))[0]
    if len(sv_idx) > 0:
        b = np.mean(y[sv_idx] - X[sv_idx] @ w)
    else:
        b = 0.0
    return w, b

def train_multiclass_svm(X, y, C=1.0):
    """Train OvR multi-class SVM."""
    classes = np.unique(y)
    classifiers = []
    for i, cls in enumerate(classes):
        y_binary = np.where(y == cls, 1, -1)
        logging.info(f"Training binary SVM {i+1}/{len(classes)} for class '{cls}'")
        w, b = train_binary_svm(X, y_binary, C)
        classifiers.append((w, b))
    return classifiers, classes

def predict_multiclass(X, classifiers, classes):
    """Predict using OvR strategy - highest decision value wins."""
    scores = np.array([X @ w + b for w, b in classifiers]).T
    return classes[np.argmax(scores, axis=1)]

if __name__ == "__main__":
    logging.info("Loading IRIS dataset")
    df = pd.read_csv('iris.csv')
    X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values
    y = df['species'].values

    # Split and standardize
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    logging.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train QP-SVM
    logging.info("Training QP-SVM (OvR)")
    qp_classifiers, classes = train_multiclass_svm(X_train, y_train, C=1.0)
    y_pred_qp = predict_multiclass(X_test, qp_classifiers, classes)
    acc_qp = accuracy_score(y_test, y_pred_qp)

    # Train sklearn SVC
    logging.info("Training sklearn SVC")
    svc = SVC(kernel='linear', C=1.0, decision_function_shape='ovr')
    svc.fit(X_train, y_train)
    y_pred_svc = svc.predict(X_test)
    acc_svc = accuracy_score(y_test, y_pred_svc)

    # Print comparison
    print(f"\nQP-SVM accuracy: {acc_qp:.4f}")
    print(f"sklearn SVC accuracy: {acc_svc:.4f}")
    logging.info(f"QP-SVM: {acc_qp:.4f}, sklearn SVC: {acc_svc:.4f}")

    # Visualize using first 2 features
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}

    # QP-SVM plot
    for cls in classes:
        mask = y_test == cls
        ax1.scatter(X_test[mask, 0], X_test[mask, 1], c=colors[cls], label=cls, alpha=0.6, edgecolors='k')
    for cls in classes:
        mask = (y_test == cls) & (y_pred_qp != cls)
        ax1.scatter(X_test[mask, 0], X_test[mask, 1], c=colors[cls], marker='x', s=200, linewidths=3)
    ax1.set_xlabel('Sepal Length (standardized)')
    ax1.set_ylabel('Sepal Width (standardized)')
    ax1.set_title(f'QP-SVM (Acc: {acc_qp:.3f})')
    ax1.legend()

    # sklearn SVC plot
    for cls in classes:
        mask = y_test == cls
        ax2.scatter(X_test[mask, 0], X_test[mask, 1], c=colors[cls], label=cls, alpha=0.6, edgecolors='k')
    for cls in classes:
        mask = (y_test == cls) & (y_pred_svc != cls)
        ax2.scatter(X_test[mask, 0], X_test[mask, 1], c=colors[cls], marker='x', s=200, linewidths=3)
    ax2.set_xlabel('Sepal Length (standardized)')
    ax2.set_ylabel('Sepal Width (standardized)')
    ax2.set_title(f'sklearn SVC (Acc: {acc_svc:.3f})')
    ax2.legend()

    plt.tight_layout()
    logging.info("Displaying visualization")
    plt.show()
