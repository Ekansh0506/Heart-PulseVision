import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(
    signal,
    fs,
    lowcut=20.0,
    highcut=400.0,
    order=4
):
    """
    Bandpass filter for heart sound signals.

    Parameters
    ----------
    signal : np.ndarray
        Raw PCG signal
    fs : int
        Sampling frequency (Hz)
    lowcut : float
        Low cutoff frequency (Hz)
    highcut : float
        High cutoff frequency (Hz)
    order : int
        Butterworth filter order

    Returns
    -------
    filtered_signal : np.ndarray
        Bandpass filtered signal
    """

    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    b, a = butter(order, [low, high], btype="band")
    filtered_signal = filtfilt(b, a, signal)

    return filtered_signal


def normalize_signal(signal):
    """
    Normalize signal to zero mean and unit variance.

    Parameters
    ----------
    signal : np.ndarray

    Returns
    -------
    normalized_signal : np.ndarray
    """

    mean = np.mean(signal)
    std = np.std(signal)

    if std == 0:
        return signal

    return (signal - mean) / std


def preprocess_signal(
    signal,
    fs,
    lowcut=20.0,
    highcut=400.0
):
    """
    Full preprocessing pipeline for PCG signal.

    Steps:
    1. Bandpass filtering
    2. Normalization

    Parameters
    ----------
    signal : np.ndarray
        Raw PCG signal
    fs : int
        Sampling frequency

    Returns
    -------
    processed_signal : np.ndarray
    """

    signal = bandpass_filter(signal, fs, lowcut, highcut)
    signal = normalize_signal(signal)

    return signal
