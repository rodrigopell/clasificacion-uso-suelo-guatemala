"""Verifica en el catálogo STAC de Microsoft Planetary Computer que las escenas de data/ existan.

Uso (desde la raíz del repositorio):
    python scripts/verificar_escenas.py

Imprime la fecha, la tesela, el porcentaje de nubes y la versión de procesamiento de cada escena,
y termina con error si falta alguna.
"""
import sys
from pathlib import Path

import pandas as pd
import planetary_computer
import pystac_client

RAIZ = Path(__file__).resolve().parents[1]
URL_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


def main():
    escenas = pd.read_csv(RAIZ / "data" / "escenas_sentinel2.csv", dtype=str)
    teselas_wc = pd.read_csv(RAIZ / "data" / "worldcover_teselas.csv", dtype=str)
    catalogo = pystac_client.Client.open(URL_STAC, modifier=planetary_computer.sign_inplace)

    ids = escenas.id_stac_planetary_computer.tolist()
    items = {it.id: it for it in catalogo.search(collections=["sentinel-2-l2a"], ids=ids).items()}
    filas = []
    for _, e in escenas.iterrows():
        it = items.get(e.id_stac_planetary_computer)
        p = it.properties if it else {}
        filas.append({"fecha": e.fecha, "uso": e.uso, "tesela": p.get("s2:mgrs_tile"),
                      "nubes_%": p.get("eo:cloud_cover"), "version": p.get("s2:processing_baseline"),
                      "encontrada": it is not None})
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))

    wc = list(catalogo.search(collections=["esa-worldcover"],
                              ids=teselas_wc.id_stac_planetary_computer.tolist()).items())
    print("\nWorldCover encontrado:", [w.id for w in wc])

    faltan = (~tabla.encontrada).sum() + (len(teselas_wc) - len(wc))
    if faltan:
        print(f"\nFaltan {faltan} productos en el catálogo.")
        sys.exit(1)
    print("\nTodas las escenas están disponibles.")


if __name__ == "__main__":
    main()
