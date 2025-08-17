import numpy as np
import librosa

def extract_mfcc_features(filepath: str) -> np.ndarray:
    """
    Extract 13 MFCCs from audio resampled to 16kHz.
    Returns a 26-dim vector: [mfcc_mean_1..13, mfcc_std_1..13]
    """
    # Load and resample
    y, sr = librosa.load(filepath, sr=16000, mono=True)

    # Safety: trim leading/trailing silence
    y, _ = librosa.effects.trim(y, top_db=30)

    # If audio is too short, pad to at least 0.8s to stabilize MFCC stats
    min_len = int(0.8 * sr)
    if len(y) < min_len:
        y = np.pad(y, (0, max(0, min_len - len(y))))

    # Compute MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    feat = np.concatenate([mfcc_mean, mfcc_std], axis=0)
    return feat.astype(np.float32)
