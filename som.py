  

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler

# =====================================
# 1. DATASET PRESTASI MAHASISWA
# =====================================

data = pd.DataFrame({
    "Mahasiswa": [
        "M1", "M2", "M3",
        "M4", "M5", "M6",
        "M7", "M8", "M9"
    ],
    "IPK": [3.8, 3.6, 3.9, 2.5, 2.7, 2.4, 3.2, 3.1, 3.3],
    "Kehadiran": [95, 90, 98, 60, 65, 55, 80, 82, 78],
    "Nilai_Tugas": [90, 85, 95, 60, 65, 58, 78, 80, 75],
    "Nilai_Ujian": [92, 88, 96, 62, 68, 55, 80, 82, 77]
})

# =====================================
# 2. NORMALISASI DATA
# =====================================

fitur = data[["IPK", "Kehadiran", "Nilai_Tugas", "Nilai_Ujian"]]

scaler = MinMaxScaler()
X = scaler.fit_transform(fitur)

# =====================================
# 3. MEMBUAT MODEL SELF ORGANIZING MAP
# =====================================

som = MiniSom(
    x=3,
    y=3,
    input_len=4,
    sigma=1.0,
    learning_rate=0.5,
    random_seed=42
)

# =====================================
# 4. PELATIHAN MODEL
# =====================================

som.random_weights_init(X)
som.train_random(X, 1000)

# =====================================
# 5. MENENTUKAN HASIL PENGELOMPOKAN
# =====================================

hasil_kelompok = []

for i, row in enumerate(X):
    neuron = som.winner(row)
    hasil_kelompok.append(f"Kelompok {neuron[0]+1}-{neuron[1]+1}")

data["Kelompok"] = hasil_kelompok

print("\n================================")
print("HASIL PENGELOMPOKAN MAHASISWA")
print("METODE SELF ORGANIZING MAP")
print("================================")

print(data.to_string(index=False))

print("\nJumlah mahasiswa:", len(data))
print("Jumlah kelompok terbentuk:", data["Kelompok"].nunique())

# =====================================
# 6. VISUALISASI HASIL SOM
# =====================================

plt.figure(figsize=(10, 8))

# Membuat peta jarak antar neuron
plt.pcolor(
    som.distance_map().T,
    cmap="bone_r",
    edgecolors="gray",
    linewidth=1
)

plt.colorbar(label="Jarak Antar Neuron")

# Menampilkan posisi mahasiswa
for i, row in enumerate(X):
    x, y = som.winner(row)

    plt.text(
        x + 0.5,
        y + 0.5,
        f"M{i+1}",
        ha="center",
        va="center",
        color="red",
        fontsize=11,
        fontweight="bold"
    )

plt.title("Visualisasi Self Organizing Map\nPengelompokan Prestasi Mahasiswa")
plt.xlabel("Neuron X")
plt.ylabel("Neuron Y")
plt.xticks(np.arange(0, 3) + 0.5)
plt.yticks(np.arange(0, 3) + 0.5)
plt.grid(False)
plt.tight_layout()

# Menyimpan grafik
plt.savefig("hasil_som.png", dpi=300)

plt.show()

print("\nGrafik berhasil disimpan sebagai hasil_som.png")
