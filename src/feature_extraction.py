import numpy as np
import librosa
from glob import glob

def extract_features(audio, sr):
    """
    Extracts MFCC, RMS, ZCR and spectral centroid features
    and returns a fixed-length feature vector.
    """
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # Extract RMS
    rms = librosa.feature.rms(y=audio)
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)

    # Extract zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(audio)
    zcr_mean = np.mean(zcr)
    zcr_std = np.std(zcr)

    # Extract spectral centroid
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    centroid_mean = np.mean(centroid)
    centroid_std = np.std(centroid)

    return np.concatenate([
        mfcc_mean, mfcc_std,
        [rms_mean, rms_std],
        [zcr_mean, zcr_std],
        [centroid_mean, centroid_std]])

def features_for_file(file):
    audio, sr = librosa.load(file, sr=22050, mono=True)
    peak = np.max(np.abs(audio), initial=0.0)
    if not np.isfinite(peak) or peak == 0:
        raise ValueError(f"{file}: expected non-silent, finite audio")
    return extract_features(audio / peak, sr)


def extract_dataset(car_dir, tram_dir):
    """Extract features from two folders (car = 0, tram = 1)."""
    cars = sorted(glob(f"{car_dir}/*.wav"))
    trams = sorted(glob(f"{tram_dir}/*.wav"))
    features = [features_for_file(path) for path in cars + trams]
    return np.array(features), np.array([0] * len(cars) + [1] * len(trams))
