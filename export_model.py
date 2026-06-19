# =============================================================
# CELL INI DIJALANKAN DI NOTEBOOK LOKAL KAMU SETELAH TRAINING
# Tujuan: export model LENGKAP (bukan hanya weights) + classes.json
# =============================================================
import os
import json
import tensorflow as tf

# Pastikan variabel `model` dan `train_dataset` sudah ada dari cell sebelumnya

# --- 1. Simpan model FULL (bukan save_weights_only) ---
MODEL_SAVE_PATH = "rimpang_model.keras"
model.save(MODEL_SAVE_PATH)
print(f"✅ Full model tersimpan: {MODEL_SAVE_PATH}")
print(f"   Ukuran: {os.path.getsize(MODEL_SAVE_PATH) / 1024 / 1024:.1f} MB")

# --- 2. Simpan nama kelas ---
class_names = train_dataset.class_names  # ['Jahe', 'Kencur', 'Kunyit', 'Lengkuas', 'Temulawak']
with open("classes.json", "w") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)
print(f"✅ Kelas tersimpan: {class_names}")

print("\n📦 Upload kedua file ini ke GitHub repository kamu:")
print(f"   - {MODEL_SAVE_PATH}")
print(f"   - classes.json")
