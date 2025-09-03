import os
import tempfile
import pytest
import numpy as np
import tensorflow as tf


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def sample_mel_spectrogram():
    """Create a sample mel spectrogram for testing."""
    np.random.seed(42)
    return np.random.rand(128, 256, 1)


@pytest.fixture
def sample_audio():
    """Create sample audio data for testing."""
    np.random.seed(42)
    sr = 22050
    duration = 2  # seconds
    samples = int(sr * duration)
    audio = np.random.randn(samples).astype(np.float32)
    return audio, sr


@pytest.fixture
def mock_audio_file(temp_dir, sample_audio):
    """Create a mock audio file for testing."""
    import librosa
    audio, sr = sample_audio
    file_path = os.path.join(temp_dir, "test_audio.wav")
    # Note: This would require soundfile to write, so we'll mock it
    return file_path


@pytest.fixture
def spec_augment_params():
    """Common parameters for SpecAugment testing."""
    return {
        'LB': {'W': 80, 'F': 27, 'm_F': 1, 'T': 100, 'p': 1.0, 'm_T': 1},
        'LD': {'W': 80, 'F': 27, 'm_F': 2, 'T': 100, 'p': 1.0, 'm_T': 2},
        'SM': {'W': 40, 'F': 15, 'm_F': 2, 'T': 70, 'p': 0.2, 'm_T': 2},
        'SS': {'W': 40, 'F': 27, 'm_F': 2, 'T': 70, 'p': 0.2, 'm_T': 2}
    }


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    np.random.seed(42)
    tf.random.set_seed(42)


@pytest.fixture
def mock_config():
    """Mock configuration for testing."""
    return {
        'test_data_path': '/tmp/test_data',
        'sample_rate': 22050,
        'n_mels': 256,
        'hop_length': 128,
        'fmax': 8000
    }


@pytest.fixture
def small_mel_spectrogram():
    """Create a small mel spectrogram for faster testing."""
    np.random.seed(42)
    return np.random.rand(64, 128, 1)