import numpy as np
import librosa
import pywt
from scipy import stats


def time_domain_features(signal):
    energy = np.sum(signal ** 2)
    rms = np.sqrt(np.mean(signal ** 2))
    zcr = np.mean(librosa.feature.zero_crossing_rate(signal))
    
    mean_val = np.mean(signal)
    std_val = np.std(signal)
    skewness = stats.skew(signal)
    kurtosis = stats.kurtosis(signal)
    
    max_val = np.max(np.abs(signal))
    min_val = np.min(signal)
    peak_to_peak = np.max(signal) - np.min(signal)
    
    percentile_25 = np.percentile(signal, 25)
    percentile_75 = np.percentile(signal, 75)
    iqr = percentile_75 - percentile_25

    return [energy, rms, zcr, mean_val, std_val, skewness, kurtosis, 
            max_val, min_val, peak_to_peak, percentile_25, percentile_75, iqr]


def frequency_domain_features(signal, sr):
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=signal, sr=sr))
    spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=signal, sr=sr))
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=signal, sr=sr))
    spectral_flatness = np.mean(librosa.feature.spectral_flatness(y=signal))
    
    spectral_entropy = -np.sum(np.abs(signal) * np.log(np.abs(signal) + 1e-10))
    
    try:
        stft = np.abs(librosa.stft(signal))
        n_bands = min(6, int(sr / 2 / 200) - 1)
        if n_bands < 1:
            n_bands = 1
        spectral_contrast = librosa.feature.spectral_contrast(S=stft, sr=sr, n_bands=n_bands, fmin=50)
        spectral_contrast_mean = np.mean(spectral_contrast, axis=1).tolist()
    except:
        spectral_contrast_mean = [0.0] * 7
    
    return [spectral_centroid, spectral_bandwidth, spectral_rolloff, 
            spectral_flatness, spectral_entropy] + spectral_contrast_mean


def mfcc_features(signal, sr, n_mfcc=20):
    try:
        mfccs = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc)
        
        mfcc_mean = np.mean(mfccs, axis=1).tolist()
        mfcc_std = np.std(mfccs, axis=1).tolist()
        
        if mfccs.shape[1] >= 3:
            mfcc_delta = librosa.feature.delta(mfccs)
            mfcc_delta_mean = np.mean(mfcc_delta, axis=1).tolist()
        else:
            mfcc_delta_mean = [0.0] * n_mfcc
        
        return mfcc_mean + mfcc_std + mfcc_delta_mean
    except:
        return [0.0] * (n_mfcc * 3)


def chroma_features(signal, sr):
    try:
        chroma = librosa.feature.chroma_stft(y=signal, sr=sr)
        chroma_mean = np.mean(chroma, axis=1).tolist()
        chroma_std = np.std(chroma, axis=1).tolist()
        return chroma_mean + chroma_std
    except:
        return [0.0] * 24


def wavelet_features(signal, wavelet="db4", level=4):
    try:
        coeffs = pywt.wavedec(signal, wavelet, level=level)

        features = []
        for coeff in coeffs:
            features.append(np.mean(coeff))
            features.append(np.std(coeff))
            features.append(np.sum(coeff ** 2))
            features.append(stats.skew(coeff))
            features.append(stats.kurtosis(coeff))

        return features
    except:
        return [0.0] * 25


def envelope_features(signal, sr):
    try:
        analytic_signal = librosa.effects.harmonic(signal)
        envelope = np.abs(analytic_signal)
        
        env_mean = np.mean(envelope)
        env_std = np.std(envelope)
        env_max = np.max(envelope)
        env_min = np.min(envelope)
        
        return [env_mean, env_std, env_max, env_min]
    except:
        return [0.0] * 4


def extract_features(signal, sr):
    features = []

    features.extend(time_domain_features(signal))
    features.extend(frequency_domain_features(signal, sr))
    features.extend(mfcc_features(signal, sr, n_mfcc=20))
    features.extend(chroma_features(signal, sr))
    features.extend(wavelet_features(signal))
    features.extend(envelope_features(signal, sr))

    return features
