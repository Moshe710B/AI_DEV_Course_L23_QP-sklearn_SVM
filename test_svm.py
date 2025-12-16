"""
Unit tests for SVM IRIS Classifier
"""
import os
import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import logging

# Import functions from main script
from svm_classifier import train_binary_svm, train_multiclass_svm, predict_multiclass


@pytest.fixture
def sample_binary_data():
    """Fixture: Simple linearly separable binary dataset."""
    np.random.seed(42)
    X_pos = np.random.randn(20, 2) + np.array([2, 2])
    X_neg = np.random.randn(20, 2) + np.array([-2, -2])
    X = np.vstack([X_pos, X_neg])
    y = np.array([1] * 20 + [-1] * 20)
    return X, y


@pytest.fixture
def sample_multiclass_data():
    """Fixture: Simple 3-class dataset."""
    np.random.seed(42)
    X1 = np.random.randn(15, 2) + np.array([3, 0])
    X2 = np.random.randn(15, 2) + np.array([-3, 0])
    X3 = np.random.randn(15, 2) + np.array([0, 3])
    X = np.vstack([X1, X2, X3])
    y = np.array(['A'] * 15 + ['B'] * 15 + ['C'] * 15)
    return X, y


@pytest.fixture
def iris_data():
    """Fixture: Load actual IRIS dataset."""
    df = pd.read_csv('iris.csv')
    X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']].values
    y = df['species'].values
    return X, y


class TestDataLoading:
    """Test data loading and preprocessing."""

    def test_iris_csv_exists(self):
        """Test that iris.csv file exists."""
        assert os.path.exists('iris.csv'), "iris.csv file not found"

    def test_iris_csv_structure(self, iris_data):
        """Test IRIS CSV has correct structure."""
        X, y = iris_data
        assert X.shape == (150, 4), f"Expected (150, 4), got {X.shape}"
        assert len(y) == 150, f"Expected 150 labels, got {len(y)}"
        assert len(np.unique(y)) == 3, f"Expected 3 classes, got {len(np.unique(y))}"

    def test_iris_classes(self, iris_data):
        """Test IRIS dataset has correct class names."""
        _, y = iris_data
        classes = set(y)
        expected = {'setosa', 'versicolor', 'virginica'}
        assert classes == expected, f"Expected {expected}, got {classes}"

    def test_feature_standardization(self, iris_data):
        """Test feature standardization."""
        X, _ = iris_data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Check mean ≈ 0 and std ≈ 1
        means = np.mean(X_scaled, axis=0)
        stds = np.std(X_scaled, axis=0)

        assert np.allclose(means, 0, atol=1e-10), f"Means not close to 0: {means}"
        assert np.allclose(stds, 1, atol=1e-10), f"Stds not close to 1: {stds}"


class TestBinarySVM:
    """Test binary SVM implementation."""

    def test_binary_svm_trains(self, sample_binary_data):
        """Test that binary SVM trains without errors."""
        X, y = sample_binary_data
        w, b = train_binary_svm(X, y, C=1.0)

        assert w.shape == (2,), f"Expected w shape (2,), got {w.shape}"
        assert isinstance(b, (float, np.floating)), f"b should be float, got {type(b)}"

    def test_binary_svm_separates_data(self, sample_binary_data):
        """Test that binary SVM can separate linearly separable data."""
        X, y = sample_binary_data
        w, b = train_binary_svm(X, y, C=1.0)

        # Predict using decision function
        predictions = np.sign(X @ w + b)
        accuracy = np.mean(predictions == y)

        assert accuracy >= 0.9, f"Expected accuracy >= 0.9, got {accuracy}"

    def test_binary_svm_with_different_C(self, sample_binary_data):
        """Test binary SVM with different C values."""
        X, y = sample_binary_data

        w1, b1 = train_binary_svm(X, y, C=0.1)
        w2, b2 = train_binary_svm(X, y, C=10.0)

        # Should produce different results
        assert not np.allclose(w1, w2), "Different C values should produce different w"

    def test_gram_matrix_construction(self, sample_binary_data):
        """Test Gram matrix (kernel matrix) construction."""
        X, _ = sample_binary_data
        K = X @ X.T

        # Gram matrix should be symmetric
        assert np.allclose(K, K.T), "Gram matrix should be symmetric"

        # Gram matrix should be positive semi-definite
        eigenvalues = np.linalg.eigvals(K)
        assert np.all(eigenvalues >= -1e-10), "Gram matrix should be PSD"


class TestMulticlassSVM:
    """Test multi-class OvR SVM implementation."""

    def test_multiclass_svm_trains(self, sample_multiclass_data):
        """Test that multi-class SVM trains without errors."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)

        assert len(classifiers) == 3, f"Expected 3 classifiers, got {len(classifiers)}"
        assert len(classes) == 3, f"Expected 3 classes, got {len(classes)}"

    def test_multiclass_prediction(self, sample_multiclass_data):
        """Test multi-class prediction logic."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)
        predictions = predict_multiclass(X, classifiers, classes)

        assert len(predictions) == len(y), "Predictions length mismatch"
        assert set(predictions).issubset(set(classes)), "Invalid class predictions"

    def test_multiclass_accuracy(self, sample_multiclass_data):
        """Test multi-class SVM achieves reasonable accuracy."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)
        predictions = predict_multiclass(X, classifiers, classes)
        accuracy = accuracy_score(y, predictions)

        assert accuracy >= 0.7, f"Expected accuracy >= 0.7, got {accuracy}"

    def test_ovr_strategy(self, sample_multiclass_data):
        """Test that OvR strategy returns correct number of classifiers."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)

        # Should have one classifier per class
        unique_classes = np.unique(y)
        assert len(classifiers) == len(unique_classes), \
            f"Expected {len(unique_classes)} classifiers, got {len(classifiers)}"


class TestIRISClassification:
    """Test full IRIS classification pipeline."""

    def test_iris_classification_accuracy(self, iris_data):
        """Test that QP-SVM achieves good accuracy on IRIS."""
        X, y = iris_data

        # Simple train/test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        # Standardize
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # Train and predict
        classifiers, classes = train_multiclass_svm(X_train, y_train, C=1.0)
        predictions = predict_multiclass(X_test, classifiers, classes)
        accuracy = accuracy_score(y_test, predictions)

        assert accuracy >= 0.80, f"Expected accuracy >= 0.80, got {accuracy}"

    def test_sklearn_comparison(self, iris_data):
        """Test that QP-SVM performance is comparable to sklearn."""
        from sklearn.svm import SVC
        from sklearn.model_selection import train_test_split

        X, y = iris_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # QP-SVM
        qp_classifiers, qp_classes = train_multiclass_svm(X_train, y_train, C=1.0)
        qp_pred = predict_multiclass(X_test, qp_classifiers, qp_classes)
        qp_acc = accuracy_score(y_test, qp_pred)

        # sklearn SVC
        svc = SVC(kernel='linear', C=1.0, decision_function_shape='ovr')
        svc.fit(X_train, y_train)
        svc_pred = svc.predict(X_test)
        svc_acc = accuracy_score(y_test, svc_pred)

        # Should be within 10% of each other (QP-SVM may be less accurate due to numerical issues)
        assert abs(qp_acc - svc_acc) <= 0.10, \
            f"QP-SVM ({qp_acc}) and sklearn ({svc_acc}) differ by more than 10%"

    def test_better_than_random(self, iris_data):
        """Test that both models perform better than random."""
        from sklearn.svm import SVC
        from sklearn.model_selection import train_test_split

        X, y = iris_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        # QP-SVM
        qp_classifiers, qp_classes = train_multiclass_svm(X_train, y_train, C=1.0)
        qp_pred = predict_multiclass(X_test, qp_classifiers, qp_classes)
        qp_acc = accuracy_score(y_test, qp_pred)

        # Random baseline is ~33% for 3 classes
        assert qp_acc > 0.4, f"QP-SVM accuracy {qp_acc} not much better than random"


class TestLogging:
    """Test logging configuration."""

    def test_env_file_exists(self):
        """Test that .env file exists."""
        assert os.path.exists('.env'), ".env file not found"

    def test_env_variables(self):
        """Test that required env variables are set."""
        from dotenv import load_dotenv
        load_dotenv()

        log_level = os.getenv('LOG_LEVEL')
        log_to_file = os.getenv('LOG_TO_FILE')
        log_file_path = os.getenv('LOG_FILE_PATH')

        assert log_level is not None, "LOG_LEVEL not set in .env"
        assert log_to_file is not None, "LOG_TO_FILE not set in .env"
        assert log_file_path is not None, "LOG_FILE_PATH not set in .env"

    def test_log_level_valid(self):
        """Test that log level is valid."""
        from dotenv import load_dotenv
        load_dotenv()

        log_level = os.getenv('LOG_LEVEL', 'INFO')
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']

        assert log_level in valid_levels, f"Invalid log level: {log_level}"


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_small_dataset(self):
        """Test SVM with very small dataset."""
        X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([1.0, 1.0, -1.0, -1.0])

        # Should not crash
        w, b = train_binary_svm(X, y, C=1.0)
        assert w.shape == (2,), "Should handle small datasets"

    def test_predict_single_sample(self, sample_multiclass_data):
        """Test prediction on single sample."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)

        # Predict single sample
        single_sample = X[0:1]
        prediction = predict_multiclass(single_sample, classifiers, classes)

        assert len(prediction) == 1, "Should handle single sample"
        assert prediction[0] in classes, "Should return valid class"

    def test_decision_scores(self, sample_multiclass_data):
        """Test that decision scores are computed correctly."""
        X, y = sample_multiclass_data
        classifiers, classes = train_multiclass_svm(X, y, C=1.0)

        # Compute decision scores manually
        scores = np.array([X @ w + b for w, b in classifiers]).T

        # Should have shape (n_samples, n_classes)
        assert scores.shape == (len(X), len(classes)), \
            f"Expected shape {(len(X), len(classes))}, got {scores.shape}"
