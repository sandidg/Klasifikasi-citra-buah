import os
import json

TRAIN_PATH = r"C:\Users\Asus\.cache\kagglehub\datasets\moltean\fruits\versions\61\fruits-360_100x100\fruits-360\Training"

labels = sorted(os.listdir(TRAIN_PATH))
print("Jumlah kelas:", len(labels))

with open("class_names.json", "w") as f:
    json.dump(labels, f, indent=2)

print("✔ class_names.json berhasil dibuat!")
