from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import csv
import shutil
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'dataset'
CLEAN = ROOT / 'dataset_clean'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
CLEAN.mkdir(exist_ok=True)
seen = defaultdict(list)
rows = []
counts = Counter()
examples = defaultdict(list)
for path in sorted(SOURCE.rglob('*')):
    if path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}:
        continue
    label = path.parent.name
    try:
        with Image.open(path) as original:
            im = ImageOps.exif_transpose(original).convert('RGB')
            arr = np.asarray(im)
        digest = hashlib.sha256(str(arr.shape).encode() + arr.tobytes()).hexdigest()
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        status = 'duplicate' if seen[digest] else 'unique'
        seen[digest].append((label, path))
        rows.append([str(path.relative_to(SOURCE)), label, im.width, im.height, round(brightness, 2), round(sharpness, 2), status, digest])
    except Exception as exc:
        rows.append([str(path.relative_to(SOURCE)), label, '', '', '', '', 'invalid', ''])
        print('Imagen invalida:', path, exc)

# No borrar archivos originales. Reconstruir la carpeta de salida para evitar residuos.
for folder in CLEAN.iterdir():
    if folder.is_dir():
        shutil.rmtree(folder)
for digest, group in seen.items():
    labels = {label for label, _ in group}
    if len(labels) > 1:
        for row in rows:
            if row[-1] == digest:
                row[-2] = 'label_conflict'
        continue
    label, path = group[0]
    dest = CLEAN / label / path.name
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(path, dest)
    counts[label] += 1
    examples[label].append(dest)
with (RESULTS / 'analisis_dataset.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['archivo','clase','ancho','alto','brillo','nitidez','estado','hash'])
    writer.writerows(rows)
print('Originales:', len(rows))
print('Estados:', dict(Counter(r[-2] for r in rows)))
print('Limpias:', sum(counts.values()))
for label, n in sorted(counts.items()):
    print(label, n)
if counts:
    labels = sorted(counts)
    original_counts = Counter(r[1] for r in rows)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(x-.2, [original_counts[l] for l in labels], .4, label='Original')
    ax.bar(x+.2, [counts[l] for l in labels], .4, label='Limpio')
    ax.set_xticks(x, labels, rotation=25, ha='right')
    ax.set_ylabel('Imagenes'); ax.legend(); fig.tight_layout()
    fig.savefig(RESULTS / 'distribucion_clases.png'); plt.close(fig)
    fig, axes = plt.subplots(len(labels), 5, figsize=(12, 2.4*len(labels)), squeeze=False)
    rng = np.random.default_rng(42)
    for i, label in enumerate(labels):
        paths = examples[label]
        selected = rng.choice(len(paths), min(5,len(paths)), replace=False)
        for j, ax in enumerate(axes[i]):
            ax.axis('off')
            if j < len(selected):
                with Image.open(paths[selected[j]]) as im:
                    ax.imshow(im)
                ax.set_title(label, fontsize=9)
    fig.tight_layout(); fig.savefig(RESULTS / 'muestra_imagenes.png'); plt.close(fig)
print('Reportes guardados en:', RESULTS)
