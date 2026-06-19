# 🌿 Klasifikasi Rimpang Jamu Madura

Aplikasi web untuk mengidentifikasi jenis rimpang jamu Madura (Jahe, Kencur, Kunyit, Lengkuas, Temulawak) menggunakan Transfer Learning EfficientNetB0.

---

## 📁 Struktur Repository

```
├── app.py               ← Aplikasi Streamlit (WAJIB ADA)
├── requirements.txt     ← Dependensi Python (WAJIB ADA)
├── classes.json         ← Nama kelas model (WAJIB ADA)
├── rimpang_model.keras  ← File model (WAJIB ADA — upload dari lokal)
└── export_model.py      ← Script helper untuk export model dari notebook
```

---

## 🚀 Langkah Deploy ke Streamlit Community Cloud

### Step 1 — Export model dari notebook lokal

Jalankan cell di `export_model.py` (salin ke notebook kamu) **setelah** training selesai. Ini akan menghasilkan:
- `rimpang_model.keras` (full model, bukan hanya weights)
- `classes.json`

### Step 2 — Upload ke GitHub

Buat repository baru di GitHub, lalu upload:
```
app.py
requirements.txt
classes.json
rimpang_model.keras   ← File ini bisa besar (>25MB), lihat catatan di bawah
```

> ⚠️ **Jika file model > 100MB:** GitHub menolak file besar. Gunakan **Git LFS**:
> ```bash
> git lfs install
> git lfs track "*.keras"
> git add .gitattributes
> git add rimpang_model.keras
> git commit -m "Add model with LFS"
> git push
> ```
> Install Git LFS: https://git-lfs.com

### Step 3 — Deploy di Streamlit Community Cloud

1. Buka https://share.streamlit.io
2. Login dengan GitHub
3. Klik **"New app"**
4. Pilih repository, branch `main`, file `app.py`
5. Klik **Deploy!**

---

## 🔧 Jika Error saat Deploy

| Error | Solusi |
|-------|--------|
| `ModuleNotFoundError: tensorflow` | Pastikan `requirements.txt` ada dan isinya benar |
| `OSError: model not found` | Pastikan `rimpang_model.keras` ada di root repo |
| `InvalidArgumentError` saat load model | Pastikan export pakai `model.save()`, bukan `save_weights_only=True` |
| Memory/timeout saat load | Gunakan `tensorflow-cpu` (bukan `tensorflow`) di requirements.txt |
| `numpy` version conflict | Pin numpy ke `<2.0.0` seperti di requirements.txt |

---

## ⚡ Catatan Teknis

- App menggunakan `@st.cache_resource` sehingga model hanya dimuat sekali
- Menggunakan `tensorflow-cpu` karena Streamlit Cloud tidak punya GPU
- Model sudah include preprocessing EfficientNet di dalamnya (dari `preprocess_input` layer di arsitektur)
