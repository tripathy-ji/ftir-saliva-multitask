import unittest.mock
import importlib
import train

def test_train_script_runs():
    """A simple smoke test to ensure the training script runs without errors."""
    with unittest.mock.patch('train.train_model') as mock_train_model:
        importlib.reload(train)
        assert mock_train_model.called