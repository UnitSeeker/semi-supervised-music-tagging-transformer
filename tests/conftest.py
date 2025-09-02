"""
Shared pytest fixtures for the audio ML project.
"""

import tempfile
import shutil
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory that gets cleaned up after the test."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_audio_data():
    """Generate sample audio data for testing."""
    return np.random.randn(22050)  # 1 second of audio at 22050 Hz


@pytest.fixture
def sample_spectrogram():
    """Generate a sample spectrogram for testing."""
    return np.random.randn(128, 100)  # 128 frequency bins, 100 time frames


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.sample_rate = 22050
    config.n_fft = 2048
    config.hop_length = 512
    config.n_mels = 128
    config.batch_size = 32
    config.learning_rate = 0.001
    config.num_epochs = 10
    return config


@pytest.fixture
def mock_data_loader():
    """Mock data loader for testing."""
    loader = Mock()
    loader.__iter__ = Mock(return_value=iter([]))
    loader.__len__ = Mock(return_value=0)
    return loader


@pytest.fixture
def mock_model():
    """Mock PyTorch model for testing."""
    model = MagicMock()
    model.forward = Mock(return_value=Mock())
    model.parameters = Mock(return_value=[])
    model.train = Mock()
    model.eval = Mock()
    return model


@pytest.fixture
def mock_lightning_module():
    """Mock PyTorch Lightning module for testing."""
    module = Mock()
    module.training_step = Mock(return_value={"loss": 0.5})
    module.validation_step = Mock(return_value={"val_loss": 0.3})
    module.configure_optimizers = Mock()
    return module


@pytest.fixture
def sample_batch():
    """Create a sample batch of data for testing."""
    return {
        "audio": np.random.randn(4, 22050),  # 4 samples, 1 second each
        "labels": np.array([0, 1, 0, 1]),    # Binary labels
        "metadata": {
            "filenames": ["track1.wav", "track2.wav", "track3.wav", "track4.wav"],
            "durations": [1.0, 1.0, 1.0, 1.0]
        }
    }


@pytest.fixture
def audio_file_paths(temp_dir):
    """Create temporary audio file paths for testing."""
    paths = []
    for i in range(3):
        path = temp_dir / f"test_audio_{i}.wav"
        paths.append(path)
    return paths


@pytest.fixture(scope="session")
def test_data_dir():
    """Path to test data directory."""
    return Path(__file__).parent / "test_data"


@pytest.fixture
def mock_trainer():
    """Mock PyTorch Lightning trainer for testing."""
    trainer = Mock()
    trainer.fit = Mock()
    trainer.test = Mock()
    trainer.validate = Mock()
    trainer.current_epoch = 0
    trainer.global_step = 0
    return trainer


@pytest.fixture
def mock_checkpoint():
    """Mock model checkpoint for testing."""
    return {
        "state_dict": {},
        "epoch": 10,
        "global_step": 1000,
        "pytorch-lightning_version": "1.2.8",
        "hyper_parameters": {}
    }


@pytest.fixture
def numpy_random_seed():
    """Set numpy random seed for reproducible tests."""
    np.random.seed(42)
    yield
    # Reset to random state after test
    np.random.seed(None)


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Automatically reset random seeds before each test."""
    np.random.seed(42)
    # If torch is available, set torch seed too
    try:
        import torch
        torch.manual_seed(42)
    except ImportError:
        pass


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = Mock()
    logger.log_metrics = Mock()
    logger.log_hyperparams = Mock()
    return logger


@pytest.fixture
def sample_audio_features():
    """Generate sample audio features for testing."""
    return {
        "mfcc": np.random.randn(13, 100),      # 13 MFCC coefficients
        "spectral_centroid": np.random.randn(100),
        "zero_crossing_rate": np.random.randn(100),
        "tempo": 120.0,
        "chroma": np.random.randn(12, 100)
    }