# app.py  ->  jalankan dengan: streamlit run app.py
import datetime, hashlib, json, os, tempfile, time
import joblib, librosa, numpy as np, pandas as pd, streamlit as st
from ekstrak import ekstrak

MODEL_VERSION = "1.0.0"
model = joblib.load(f"genre_clf_v{MODEL_VERSION}.joblib")
kartu = json.load(open("model_card.json"))
FITUR, TAU, RENTANG = kartu["fitur"], kartu["ambang_keyakinan"], kartu["rentang_fitur"]
SR, MAKS_MB = 22050, 10

def catat(**data):                      # log tanpa audio mentah
    data["waktu"] = datetime.datetime.now().isoformat(timespec="seconds")
    data["model_version"] = MODEL_VERSION
    with open("log_prediksi.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")

st.title("Tebak Genre Musik")
st.caption(f"Model v{MODEL_VERSION} · hanya mengenal: {', '.join(model.classes_)}")
berkas = st.file_uploader(f"Unggah klip WAV/MP3 (maks. {MAKS_MB} MB, minimal 30 detik)",
                          type=["wav", "mp3"])

if berkas is not None:
    data_byte = berkas.getvalue()
    hash_berkas = hashlib.sha256(data_byte).hexdigest()
    try:
        t0 = time.time()
        if len(data_byte) > MAKS_MB * 1024 * 1024:
            raise ValueError(f"Berkas lebih dari {MAKS_MB} MB.")
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(berkas.name)[1], delete=False) as tmp:
            tmp.write(data_byte)
            path = tmp.name
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
        finally:
            os.remove(path)
        if len(y) < 30 * SR:
            raise ValueError("Klip terlalu pendek: minimal 30 detik.")
        tengah = len(y) // 2
        y = y[tengah - 15 * SR: tengah + 15 * SR]          # ambil 30 detik di tengah
        if np.max(np.abs(y)) < 1e-4:
            raise ValueError("Audio hampir hening.")
        x = pd.DataFrame([ekstrak(y, SR)])[FITUR]
        if not np.isfinite(x.values).all():
            raise ValueError("Fitur audio tidak valid (NaN/Inf).")
        luar = [c for c in FITUR if not RENTANG[c][0] <= x.iloc[0][c] <= RENTANG[c][1]]
        if len(luar) > 5:
            raise ValueError("Klip ini tidak mirip data latih (terlalu banyak fitur di luar rentang).")

        proba = pd.Series(model.predict_proba(x)[0], index=model.classes_).sort_values(ascending=False)
        st.subheader(f"Hasil: {proba.index[0].upper()} ({proba.iloc[0]:.0%})")
        st.bar_chart(proba)
        if proba.iloc[0] < TAU:
            st.warning("Keyakinan rendah: hasil ini sebaiknya diperiksa manual.")
        if luar:
            st.info("Catatan: sebagian ciri klip ini di luar rentang data latih.")
        catat(hash_berkas=hash_berkas, top1=proba.index[0], prob_top1=float(proba.iloc[0]),
              latensi_detik=round(time.time() - t0, 2))
    except ValueError as e:                  # masukan ditolak dengan pesan jelas
        st.error(str(e))
        catat(hash_berkas=hash_berkas, galat_validasi=str(e))
    except Exception as e:                   # galat tak terduga: jangan macet
        st.error("Terjadi kesalahan saat memproses klip. Coba berkas lain.")
        catat(hash_berkas=hash_berkas, galat_sistem=repr(e))