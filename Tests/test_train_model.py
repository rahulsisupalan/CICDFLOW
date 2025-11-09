import os
import pytest
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import skops.io as sio

# Assuming your main script is train_model.py


import train_model 


@pytest.fixture(scope="module")
def sample_data():
    """Load a small sample of the dataset for testing."""
    df = pd.read_csv("Data/drug.csv").sample(50, random_state=42)
    return df


def test_data_loading(sample_data):
    """Check data loads properly."""
    assert not sample_data.empty, "Data file is empty"
    assert "Drug" in sample_data.columns, "Target column 'Drug' missing"


def test_train_test_split():
    """Ensure train/test split sizes are correct."""
    X_train, X_test, y_train, y_test = train_model.train_test_split(
        train_model.X, train_model.y, test_size=0.3, random_state=125
    )
    assert 0 < len(X_train) < len(train_model.X)
    assert len(X_train) + len(X_test) == len(train_model.X)


def test_pipeline_structure():
    """Verify pipeline has correct steps."""
    pipe = train_model.pipe
    assert isinstance(pipe, Pipeline)
    assert "preprocessing" in dict(pipe.named_steps)
    assert "model" in dict(pipe.named_steps)
    assert isinstance(pipe.named_steps["model"], RandomForestClassifier)


def test_model_training():
    """Ensure the model can fit without errors."""
    pipe = train_model.pipe
    pipe.fit(train_model.X_train, train_model.y_train)
    preds = pipe.predict(train_model.X_test)
    assert len(preds) == len(train_model.y_test)


def test_metrics_values():
    """Accuracy and F1 should be within valid range."""
    acc = train_model.accuracy
    f1 = train_model.f1
    assert 0.0 <= acc <= 1.0
    assert 0.0 <= f1 <= 1.0


def test_metrics_file_exists():
    """Check that metrics file is created."""
    assert os.path.exists("./Result/metrics.txt"), "Metrics file missing"
    with open("./Result/metrics.txt") as f:
        content = f.read()
    assert "Accuracy" in content
    assert "F1" in content

