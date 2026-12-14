# ekstrak.py
import numpy as np
import librosa

def ekstrak(y, sr):
    f = {}
    def ms(nama, v):
        f[nama + "_mean"] = float(np.mean(v))
        f[nama + "_var"] = float(np.var(v))
    ms("chroma_stft", librosa.feature.chroma_stft(y=y, sr=sr))
    ms("rms", librosa.feature.rms(y=y))
    ms("spectral_centroid", librosa.feature.spectral_centroid(y=y, sr=sr))
    ms("spectral_bandwidth", librosa.feature.spectral_bandwidth(y=y, sr=sr))
    ms("rolloff", librosa.feature.spectral_rolloff(y=y, sr=sr))
    ms("zero_crossing_rate", librosa.feature.zero_crossing_rate(y))
    yh, yp = librosa.effects.hpss(y)
    ms("harmony", yh)
    ms("perceptr", yp)
    f["tempo"] = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(20):
        ms(f"mfcc{i + 1}", mf[i])
    return f