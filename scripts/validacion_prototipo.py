import argparse
import sys
from pathlib import Path
import mujoco
import numpy as np
import marcha_6y as m6

RAIZ = Path(__file__).resolve().parents[1]
FIRMWARE = RAIZ / "firmware" / "marcha_prototipo"

LARGO_MUSLO = 0.10 
LARGO_PIERNA = 0.10

# Fija la velocidad máxima de cada servo
T60_SERVO = {"MG995": (0.20, 0.16), "SG5010": (0.20, 0.16)}
VOLTAJES = (4.8, 6.0)
JUNTAS = ("cadera", "rodilla", "tobillo")
SERVO_DE = {"cadera": "MG995", "rodilla": "MG995", "tobillo": "SG5010"}

VOLTAJE = 5.0          
ARMONICOS = 12         
FRACCION_VEL = 0.8 
CASOS = ("sano", "crouch", "crouch_exo_mejora")
PUNTOS_FIRMWARE = 100  # muestras por ciclo en trayectorias.h
TOBILLO_FIJO = False


def velocidad_servo(nombre, voltaje):
    t60 = float(np.interp(voltaje, VOLTAJES, T60_SERVO[nombre]))
    return np.radians(60.0) / t60


def escala():
    """λ = largo del prototipo / largo del niño de 6 años (promedio de muslo y pierna)."""
    # modelo del niño sin exo, en qpos0 (de pie, piernas extendidas)
    model, data = m6.cargar_modelo(False)
    mujoco.mj_kinematics(model, data)
    # largo de cada segmento = distancia entre los centros de las articulaciones
    a = lambda j: data.xanchor[model.joint(j).id]
    muslo = np.linalg.norm(a("hip_flexion_r") - a("knee_angle_r"))
    pierna = np.linalg.norm(a("knee_angle_r") - a("ankle_angle_r"))
    return float(np.mean([LARGO_MUSLO / muslo, LARGO_PIERNA / pierna]))


class Curva:
    """Curva periódica suavizada con ARMONICOS armónicos (ángulo en rad por fase 0–1).

    Se guarda como serie de Fourier truncada: así es continua al cerrar el ciclo
    (100 % = 0 %) y su derivada (velocidad) es exacta y sin ruido.
    """

    def __init__(self, pct, grados):
        # remuestrea a 100 puntos uniformes (0..99 % del ciclo)
        y = np.radians(np.interp(np.arange(100), pct, grados))
        self.c = np.fft.rfft(y)[:ARMONICOS + 1] / 100
        self.k = np.arange(ARMONICOS + 1)

    def __call__(self, fase, derivada=False):
        """Ángulo (rad) en la fase dada (0–1, escalar o arreglo). Con derivada=True
        da dθ/dfase (rad por ciclo): dividir por el periodo para tener rad/s."""
        e = np.exp(2j * np.pi * np.outer(np.atleast_1d(fase), self.k))
        c = self.c * (2j * np.pi * self.k if derivada else 1)   # d/dfase de e^{2πikφ}
        pesos = np.where(self.k == 0, 1.0, 2.0)
        return (e * c * pesos).real.sum(axis=1)


def curvas_caso(caso):
    """Cadera, rodilla y tobillo derechos en la convención del prototipo
    (flexión y dorsiflexión positivas; tobillo en 0° si TOBILLO_FIJO).
    Devuelve (curvas, zancada del niño en s)."""
    m = m6.caso_marcha(caso) # las mismas curvas que usa marcha_6y.py
    c, pct = m["curvas"], m["curvas"]["pct"]
    # m["juntas"] = [(columna de la curva, junta del modelo, signo, lado), ...]
    signo = {junta: (curva, s) for curva, junta, s, lado in m["juntas"] if lado == "r"}
    out = {}
    for junta, nombre, flip in (("cadera", "hip_flexion_r", 1), ("rodilla", "knee_angle_r", -1),
                                ("tobillo", "ankle_angle_r", 1)):
        curva, s = signo[nombre]
        out[junta] = Curva(pct, flip * s * c[curva])
    if TOBILLO_FIJO:
        out["tobillo"] = Curva(np.array([0.0, 100.0]), np.zeros(2))
    return out, m["zancada"]


def lento_minimo(curvas, zancada_proto, voltaje):
    """Factor de lentitud para que ninguna junta pida más de FRACCION_VEL·ω0."""
    fase = np.linspace(0, 1, 1000, endpoint=False)
    lento = 1.0
    for j in JUNTAS:
        w_max = np.abs(curvas[j](fase, derivada=True)).max() / zancada_proto
        lento = max(lento, w_max / (FRACCION_VEL * velocidad_servo(SERVO_DE[j], voltaje)))
    return np.ceil(lento * 2) / 2     # redondeado hacia arriba a múltiplos de 0,5


def escribir_firmware(resultados, voltaje):
    """Escribe trayectorias.h: por cada caso, PUNTOS_FIRMWARE muestras por ciclo
    de los ángulos (décimas de grado, int16 en PROGMEM para no gastar RAM en un
    Arduino), su nombre y su periodo en ms."""
    FIRMWARE.mkdir(parents=True, exist_ok=True)
    fase = np.arange(PUNTOS_FIRMWARE) / PUNTOS_FIRMWARE
    lineas = ["// GENERADO por scripts/validacion_prototipo.py: no editar a mano.",
              f"// Servos a {voltaje:.1f} V. Ángulos articulares en décimas de grado:",
              *(["// TOBILLO FIJO en 0° (--tobillo-fijo)."] if TOBILLO_FIJO else []),
              "// cadera y rodilla en flexión positiva, tobillo en dorsiflexión positiva.",
              "// Fila k = fase k/N del ciclo; columnas = cadera, rodilla, tobillo.",
              "#pragma once", "#include <Arduino.h>", "",
              f"#define N_PUNTOS {PUNTOS_FIRMWARE}", f"#define N_CASOS {len(CASOS)}", ""]
    nombres, periodos = [], []
    for n, caso in enumerate(CASOS):
        r = resultados[caso]
        datos = np.column_stack([np.degrees(r["curvas"][j](fase)) for j in JUNTAS])
        lineas.append(f"// {caso}: zancada del niño {r['zancada_nino']:.3f} s, Froude {r['froude']:.3f} s, "
                      f"lento ×{r['lento']:.1f} -> {r['T']:.3f} s")
        lineas.append(f"const int16_t TRAY_{n}[N_PUNTOS][3] PROGMEM = {{")
        for fila in np.round(datos * 10).astype(int):
            lineas.append("  {" + ", ".join(f"{v:5d}" for v in fila) + "},")
        lineas += ["};", ""]
        nombres.append(f'"{caso}"')
        periodos.append(f"{round(r['T'] * 1000)}")
    lineas += [f"const char* const NOMBRES[N_CASOS] = {{{', '.join(nombres)}}};",
               f"const uint32_t PERIODO_MS[N_CASOS] = {{{', '.join(periodos)}}};",
               "const int16_t (*const TRAY[N_CASOS])[3] = {" + ", ".join(f"TRAY_{n}" for n in range(len(CASOS))) + "};", ""]
    (FIRMWARE / "trayectorias.h").write_text("\n".join(lineas), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voltaje", type=float, default=VOLTAJE)
    ap.add_argument("--lento", type=float, default=None, help="factor sobre la zancada de Froude (por defecto, automático)")
    ap.add_argument("--tobillo-fijo", action="store_true", help="tobillo en 0° en las marchas (servo dañado)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    global TOBILLO_FIJO
    TOBILLO_FIJO = a.tobillo_fijo

    lam = escala()
    print(f"Escala λ = {lam:.3f} (1:{1 / lam:.2f}), servos a {a.voltaje:.1f} V"
          + (", tobillo FIJO en 0°" if TOBILLO_FIJO else ""))
    curvas = {c: curvas_caso(c) for c in CASOS}
    lento = a.lento
    if lento is None:
        lento = max(lento_minimo(cv, z * np.sqrt(lam), a.voltaje) for cv, z in curvas.values())
    resultados = {}
    for caso, (cv, zancada_nino) in curvas.items():
        froude = zancada_nino * np.sqrt(lam) 
        resultados[caso] = dict(curvas=cv, zancada_nino=zancada_nino, froude=froude,
                                lento=lento, T=froude * lento)
        print(f"  {caso:18s} zancada niño {zancada_nino:.3f} s -> Froude {froude:.3f} s "
              f"-> prototipo {froude * lento:.3f} s (×{lento:.1f})")
    escribir_firmware(resultados, a.voltaje)
    print(f"Trayectorias para el sketch: {FIRMWARE / 'trayectorias.h'}")


if __name__ == "__main__":
    main()
