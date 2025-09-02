"""
Validation tests to ensure the testing infrastructure is working correctly.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""

    def test_pytest_basic_functionality(self):
        """Test that pytest is working with basic assertions."""
        assert True
        assert 1 + 1 == 2
        assert "hello" == "hello"

    def test_fixtures_are_available(self, temp_dir, sample_audio_data, mock_config):
        """Test that our custom fixtures are available and working."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_audio_data fixture
        assert isinstance(sample_audio_data, np.ndarray)
        assert len(sample_audio_data) == 22050
        
        # Test mock_config fixture
        assert hasattr(mock_config, 'sample_rate')
        assert mock_config.sample_rate == 22050

    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that the unit marker is working."""
        assert True

    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that the integration marker is working."""
        assert True

    def test_numpy_functionality(self, numpy_random_seed):
        """Test that numpy is available and seeded properly."""
        arr1 = np.random.randn(10)
        np.random.seed(42)
        arr2 = np.random.randn(10)
        
        # With the fixture, these should be identical
        np.testing.assert_array_equal(arr1, arr2)

    def test_mocking_functionality(self):
        """Test that pytest-mock is working."""
        mock_obj = Mock()
        mock_obj.test_method.return_value = "mocked"
        
        result = mock_obj.test_method()
        assert result == "mocked"
        mock_obj.test_method.assert_called_once()

    def test_project_structure(self):
        """Test that the project structure is correct."""
        project_root = Path(__file__).parent.parent
        
        # Check that source directory exists
        src_dir = project_root / "src"
        assert src_dir.exists(), "src directory should exist"
        
        # Check that pyproject.toml exists
        pyproject = project_root / "pyproject.toml"
        assert pyproject.exists(), "pyproject.toml should exist"
        
        # Check that tests directory structure exists
        tests_dir = project_root / "tests"
        assert tests_dir.exists(), "tests directory should exist"
        assert (tests_dir / "__init__.py").exists(), "tests/__init__.py should exist"
        assert (tests_dir / "conftest.py").exists(), "tests/conftest.py should exist"
        assert (tests_dir / "unit").exists(), "tests/unit directory should exist"
        assert (tests_dir / "integration").exists(), "tests/integration directory should exist"

    def test_sample_batch_fixture(self, sample_batch):
        """Test the sample_batch fixture."""
        assert "audio" in sample_batch
        assert "labels" in sample_batch
        assert "metadata" in sample_batch
        
        assert sample_batch["audio"].shape == (4, 22050)
        assert len(sample_batch["labels"]) == 4
        assert len(sample_batch["metadata"]["filenames"]) == 4

    def test_audio_features_fixture(self, sample_audio_features):
        """Test the sample_audio_features fixture."""
        expected_features = ["mfcc", "spectral_centroid", "zero_crossing_rate", "tempo", "chroma"]
        
        for feature in expected_features:
            assert feature in sample_audio_features
        
        # Check dimensions
        assert sample_audio_features["mfcc"].shape == (13, 100)
        assert sample_audio_features["chroma"].shape == (12, 100)
        assert isinstance(sample_audio_features["tempo"], float)

    def test_mock_lightning_module_fixture(self, mock_lightning_module):
        """Test the mock PyTorch Lightning module fixture."""
        # Test training step
        result = mock_lightning_module.training_step()
        assert "loss" in result
        assert result["loss"] == 0.5
        
        # Test validation step
        result = mock_lightning_module.validation_step()
        assert "val_loss" in result
        assert result["val_loss"] == 0.3