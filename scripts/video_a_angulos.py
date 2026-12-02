"""
Convierte las posiciones de 4 marcas del prototipo, sacadas de un video con
Tracker (o Kinovea), en los ángulos que lee validacion_prototipo.py.

Entrada: CSV con encabezado
    t, cadera_x, cadera_y, rodilla_x, rodilla_y, tobillo_x, tobillo_y, punta_x, punta_y
(t en s; x, y en cualquier unidad, con y hacia ARRIBA como en Tracker). Las
marcas van en el eje de la cadera, el eje de la rodilla, el eje del tobillo y
la punta del pie.

Salida: CSV con t_s, cadera, rodilla, tobillo (°), en la convención del
proyecto: flexión de cadera y de rodilla positivas, dorsiflexión positiva.
  - cadera  = ángulo del muslo respecto a la vertical (+ hacia adelante)
  - rodilla = muslo − pierna (+ cuando la pierna va hacia atrás)
  - tobillo = ángulo del pie − ángulo de la pierna (0 = pie a 90° de la pierna)
"Adelante" es hacia donde apunta el pie: si en el video el pie apunta a la
izquierda, usar --pie-izquierda.

--t0: segundo del video en que se enciende el LED (inicio del primer ciclo o
momento del escalón). Ese instante pasa a ser t_s = 0 y se descarta lo anterior.
--cero A,B: tramo del video (s) con la pierna en la pose cero (comando "z"); se
resta el promedio de ese tramo a cada ángulo, para corregir que las marcas no
queden exactamente sobre los ejes.

  python scripts/video_a_angulos.py marcas_sano.csv data/prototipo/sano.csv --t0 3.47 --cero 0.5,1.5
  python scripts/video_a_angulos.py marcas_escalon.csv data/prototipo/escalon_0g.csv --t0 2.10 --pie-izquierda
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada")
    ap.add_argument("salida")
    ap.add_argument("--t0", type=float, required=True, help="s del video en que se enciende el LED")
    ap.add_argument("--cero", default=None, help="A,B: tramo (s) con la pierna en la pose cero")
    ap.add_argument("--pie-izquierda", action="store_true", help="en el video el pie apunta a la izquierda")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    with open(a.entrada, encoding="utf-8-sig") as f:
        lineas = f.read().splitlines()
    # Excel en español guarda el CSV con ";" y coma decimal
    if ";" in lineas[0]:
        lineas = [l.replace(",", ".").replace(";", ",") for l in lineas]
    columnas = [c.strip().lower() for c in lineas[0].split(",")]
    datos = np.genfromtxt(lineas[1:], delimiter=",")
    d = {c: datos[:, i] for i, c in enumerate(columnas)}
    signo_x = -1.0 if a.pie_izquierda else 1.0
    p = {m: np.column_stack([signo_x * d[f"{m}_x"], d[f"{m}_y"]]) for m in ("cadera", "rodilla", "tobillo", "punta")}

    def desde_vertical(v):          # ángulo de un segmento que cuelga, + hacia adelante
        return np.degrees(np.arctan2(v[:, 0], -v[:, 1]))

    muslo = desde_vertical(p["rodilla"] - p["cadera"])
    pierna = desde_vertical(p["tobillo"] - p["rodilla"])
    pie = np.degrees(np.arctan2(*(p["punta"] - p["tobillo"])[:, ::-1].T))   # desde la horizontal, + hacia arriba
    angulos = {"cadera": muslo, "rodilla": muslo - pierna, "tobillo": (pie - pierna + 180) % 360 - 180}

    t = d["t"]
    if a.cero:
        ini, fin = (float(x) for x in a.cero.split(","))
        tramo = (t >= ini) & (t <= fin)
        for k in angulos:
            desfase = np.nanmean(angulos[k][tramo])
            angulos[k] = angulos[k] - desfase
            print(f"  {k}: en la pose cero las marcas daban {desfase:+.1f}° (restado)")
    ok = t >= a.t0
    salida = np.column_stack([t[ok] - a.t0] + [angulos[k][ok] for k in ("cadera", "rodilla", "tobillo")])
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.salida, salida, delimiter=",", fmt="%.4f", header="t_s,cadera,rodilla,tobillo", comments="")
    print(f"{ok.sum()} muestras -> {a.salida}")
    for k, col in zip(("cadera", "rodilla", "tobillo"), salida.T[1:]):
        print(f"  {k}: {np.nanmin(col):6.1f}° a {np.nanmax(col):6.1f}°")


if __name__ == "__main__":
    main()
