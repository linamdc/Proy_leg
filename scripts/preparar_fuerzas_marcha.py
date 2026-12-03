"""Fuerzas del suelo y momentos de rodilla medidos, para validar la dinámica
inversa:
  - Senden (3-6 años, lenta): fuerza vertical y horizontal de cada pie (en pesos
    corporales) y momento de rodilla derecha -> senden_3a6_lenta_fuerzas.csv
  - Lerner 2017, P4: momento de rodilla sin exo -> lerner_P4_momento.csv

    python scripts/preparar_fuerzas_marcha.py
"""

import argparse
from pathlib import Path

import numpy as np
import openpyxl

from preparar_datos_marcha import LERNER, PCT, SENDEN, guardar, periodica

HOJAS = {
    "fvert_r": "FvertR_slow",
    "fhor_r": "FhorR_slow",
    "fvert_l": "FvertL_slow",
    "fhor_l": "FhorL_slow",
    "momento_rodilla_r": "Moment RKneeFlex_slow",
}


def leer_senden(ruta):
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    columnas = {}
    for nombre, hoja in HOJAS.items():
        filas = [f for f in wb[hoja].iter_rows(min_row=3, values_only=True) if f[0] is not None]
        columnas[nombre] = periodica([f[0] for f in filas], [f[1] for f in filas])   # media 3–6 años
    return columnas


def leer_lerner(ruta):
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    filas = [f for f in wb["Datos P4"].iter_rows(min_row=2, values_only=True)
             if f[0] is not None and f[3] is not None]
    return {"momento_rodilla": periodica([f[0] for f in filas], [f[3] for f in filas])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--senden", type=Path, default=SENDEN)
    parser.add_argument("--lerner", type=Path, default=LERNER)
    args = parser.parse_args()
    guardar("senden_3a6_lenta_fuerzas.csv", leer_senden(args.senden),
            "Senden et al., 3-6 anios, lenta: fuerzas del suelo (pesos corporales) y momento de rodilla der "
            "(N*m/kg, + extensor). Generado por preparar_fuerzas_marcha.py")
    guardar("lerner_P4_momento.csv", leer_lerner(args.lerner),
            "Lerner et al. 2017, P4 sin exo: momento de rodilla (N*m/kg, + extensor). "
            "Generado por preparar_fuerzas_marcha.py")


if __name__ == "__main__":
    main()
