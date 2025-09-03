import pytest
import os
import sys
import numpy as np
import tensorflow as tf


class TestSetupValidation:
    """Validation tests to ensure the testing infrastructure is properly set up."""

    def test_pytest_working(self):
        """Test that pytest is functioning correctly."""
        assert True

    def test_numpy_import(self):
        """Test that numpy is properly installed and importable."""
        assert hasattr(np, 'array')
        assert hasattr(np, 'random')

    def test_tensorflow_import(self):
        """Test that tensorflow is properly installed and importable."""
        assert hasattr(tf, 'constant')
        assert hasattr(tf, 'random')

    def test_fixtures_available(self, sample_mel_spectrogram, temp_dir):
        """Test that custom fixtures are working properly."""
        assert sample_mel_spectrogram is not None
        assert sample_mel_spectrogram.shape == (128, 256, 1)
        assert os.path.exists(temp_dir)

    def test_random_seed_fixture(self, sample_mel_spectrogram):
        """Test that random seed fixture produces reproducible results."""
        # The fixture should ensure reproducible results
        expected_first_value = 0.37454011884736246  # Known value with seed=42
        assert abs(sample_mel_spectrogram[0, 0, 0] - expected_first_value) < 1e-6

    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit marker is working."""
        assert True

    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test that integration marker is working."""
        assert True

    def test_project_structure(self):
        """Test that the project structure is as expected."""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Check main project files exist
        assert os.path.exists(os.path.join(project_root, 'augment.py'))
        assert os.path.exists(os.path.join(project_root, 'main.py'))
        assert os.path.exists(os.path.join(project_root, 'pyproject.toml'))
        
        # Check test directories exist
        tests_dir = os.path.join(project_root, 'tests')
        assert os.path.exists(tests_dir)
        assert os.path.exists(os.path.join(tests_dir, 'unit'))
        assert os.path.exists(os.path.join(tests_dir, 'integration'))
        assert os.path.exists(os.path.join(tests_dir, 'conftest.py'))

    def test_python_version(self):
        """Test that we're running on a supported Python version."""
        assert sys.version_info >= (3, 8), "Python 3.8 or higher is required"

    def test_importable_modules(self):
        """Test that all main project modules are importable."""
        # This would be done in integration tests normally, but we'll validate setup
        try:
            import augment
            assert hasattr(augment, 'SpecAugment')
        except ImportError as e:
            if "tensorflow_addons" in str(e):
                pytest.skip(f"Skipping due to tensorflow_addons compatibility issue: {e}")
            else:
                pytest.fail(f"Could not import augment module: {e}")

    def test_mock_functionality(self, mocker):
        """Test that pytest-mock is working properly."""
        mock_func = mocker.Mock(return_value=42)
        result = mock_func()
        assert result == 42
        mock_func.assert_called_once()

    def test_coverage_configuration(self):
        """Test that coverage configuration is present."""
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pyproject_path = os.path.join(project_root, 'pyproject.toml')
        
        with open(pyproject_path, 'r') as f:
            content = f.read()
            
        assert '[tool.coverage.run]' in content
        assert '[tool.coverage.report]' in content
        assert 'fail_under = 80' in content