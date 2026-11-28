from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import re

# La carpeta principal del proyecto, sin importar desde donde se ejecute.
ROOT = Path(__file__).resolve().parent.parent
ARCHIVO = ROOT / 'project.tm'
DATASET = ROOT / 'dataset'
CLASES = {'LIBRE': 'libre', 'DESNIVEL': 'desnivel', 'OBSTACULO': 'obstaculo', 'ESCALERA_BAJA': 'escalera_baja', 'ESCALERA_SUBE': 'escalera_sube', 'CALLE': 'calle'}
conteo = Counter()

with ZipFile(ARCHIVO) as proyecto:
    for nombre in proyecto.namelist():
        coincidencia = re.fullmatch(r'([A-Z_]+)-!-(\d+)\.jpg', nombre)
        if not coincidencia:
            continue
        clase, numero = coincidencia.groups()
        if clase not in CLASES:
            continue
        carpeta = DATASET / CLASES[clase]
        carpeta.mkdir(parents=True, exist_ok=True)
        destino = carpeta / f'{numero}.jpg'
        destino.write_bytes(proyecto.read(nombre))
        conteo[CLASES[clase]] += 1

print('Imagenes extraidas:')
for clase, cantidad in sorted(conteo.items()):
    print(f'{clase}: {cantidad}')
print(f'TOTAL: {sum(conteo.values())}')
