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

def extract_dataset(car_dir, tram_dir):
    """
    Uses extract_features to get the described features from direction.
    """
    car_files = glob(f"{car_dir}/*.wav")
    tram_files = glob(f"{tram_dir}/*.wav")

    files = car_files + tram_files

    features = []
    labels = (
        [0] * len(car_files) +
        [1] * len(tram_files)
        )
    
    for file in files:
        audio, sr = librosa.load(file)

        # Normalization
        audio = audio / np.max(np.abs(audio))

        features.append(extract_features(audio, sr))

    return np.array(features), np.array(labels)










