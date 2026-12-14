import json, librosa, pandas as pd
from ekstrak import ekstrak

FITUR = json.load(open("model_card.json"))["fitur"]
y, sr = librosa.load("jazz.00027.wav", sr=22050, mono=True)
f = ekstrak(y, sr)
baris = pd.read_csv("features_30_sec.csv").query("filename == 'jazz.00027.wav'").iloc[0]
for c in FITUR:
    print(f"{c:28s} hitung: {f[c]:12.4f}   CSV: {baris[c]:12.4f}")