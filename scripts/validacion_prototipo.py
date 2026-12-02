"""
Validación del modelo con el prototipo físico de la pierna (bono de la entrega).

El prototipo es una pierna de 3 segmentos (muslo y pierna de 10 cm, pie) con
servos hobby en la cadera y la rodilla (MG995) y en el tobillo (SG5010),
controlados por un ESP32 o un Arduino. Está escalado a ~1:3 del niño de 6 años
del proyecto (muslo de 27,7 cm en nino6y_marcha.xml).

Lo que se valida NO es la biomecánica del niño: un servo de posición sigue
cualquier curva que se le mande. Se valida el MÉTODO de simulación: un modelo
MuJoCo del prototipo (masas, centros de masa e inercias medidos, y un modelo del
servo hecho con su hoja de datos) tiene que predecir lo que mide el prototipo
real: seguimiento del ángulo, latencia y esfuerzo (torque / corriente) de cada
servo. Se hace con tres marchas, con la pelvis (cadera) fija y la pierna en el
aire:
  - sano:              Senden 3–6 años (cadera, rodilla y tobillo derechos).
  - crouch:            niño C8 de Steele 2010 (marcha agachada).
  - crouch_exo_mejora: C8 con la mejora de postura que MIDIÓ Lerner con su exo
                       (+12° de extensión de rodilla en el apoyo). Es un
                       escenario de la literatura, no una predicción: el
                       prototipo no tiene actuador de torque que asista.
Las curvas salen de marcha_6y.caso_marcha (las mismas de toda la simulación).

Tiempo: por semejanza de Froude la zancada se escala por √λ (λ = escala de
longitudes). Los servos no alcanzan esa velocidad (la rodilla pide ~700°/s), así
que la marcha se reproduce más lenta (LENTO): por defecto, lo justo para que la
velocidad máxima pedida sea FRACCION_VEL de la velocidad sin carga de cada servo.

Modelo del servo (motor DC + reductora + control proporcional interno):
  - el comando PWM llega cada PERIODO_PWM (50 Hz) y se mantiene;
  - u = (error fuera de la zona muerta) / BANDA_P, saturado a ±1;
  - torque = τ_bloqueo · (u − ω / ω_vacío): así salen solos el torque de
    bloqueo (ω = 0) y la velocidad sin carga (u = 1). El término −τ_b·ω/ω0 es
    el amortiguamiento de la fuerza contraelectromotriz y va en dof_damping
    (implícito con implicitfast);
  - corriente ≈ I_REPOSO + I_bloqueo · |u − ω/ω0| (motor DC: corriente ∝ torque
    del motor);
  - la inercia del rotor reflejada (J·N²) va en armature. Es un ESTIMADO (no
    viene en la hoja de datos): se ajusta con el ensayo de escalón.

Ensayos que genera:
  1. Báscula (torque por gravedad): lectura esperada en una báscula de cocina
     bajo la pierna, para validar masas y centros de masa.
  2. Escalón de la rodilla (0 → 60°) con 0, 50 y 100 g de lastre en el tobillo:
     tiempo de subida, sobrepaso y caída por la carga.
  3. Las tres marchas: ángulo mandado vs simulado, latencia, torque y corriente.
Y escribe firmware/marcha_prototipo/trayectorias.h con las tres marchas para el
sketch marcha_prototipo.ino.

Copiar y pegar en la terminal, desde la carpeta del repo (Proy_leg):

  python scripts/validacion_prototipo.py                    # los tres ensayos + firmware
  python scripts/validacion_prototipo.py --voltaje 6        # servos a 6 V
  python scripts/validacion_prototipo.py --lento 4          # marcha 4 veces más lenta que Froude
  python scripts/validacion_prototipo.py --ver crouch       # ver la simulación del prototipo
  python scripts/validacion_prototipo.py --medido sano=data/prototipo/sano.csv crouch=data/prototipo/crouch.csv
  python scripts/validacion_prototipo.py --escalon-medido 0=data/prototipo/escalon_0g.csv

CSV medidos (una fila por muestra, encabezado con nombres de columna):
  marcha:  t_s, y las columnas que tengas de cadera, rodilla, tobillo (°, misma
           convención que aquí: flexión, flexión de rodilla y dorsiflexión
           positivas) y corriente_A. t_s = 0 al inicio de un ciclo (el sketch
           imprime "#ciclo" y cambia el LED en cada inicio, para sincronizar el
           video).
  escalón: t_s (0 = cuando se manda el escalón) y rodilla (°).
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

import marcha_6y as m6

RAIZ = Path(__file__).resolve().parents[1]
RESULTADOS = RAIZ / "resultados"
FIRMWARE = RAIZ / "firmware" / "marcha_prototipo"

# --- Prototipo medido (con lastre) --------------------------------------------
# masa (g), centro de masa desde la articulación proximal (cm), inercia en el
# centro de masa respecto al eje de giro (g·cm²). Se verificó que
# I_proximal = I_CM + m·d² con los datos medidos (error < 0,1 %).
# SUPUESTO: la masa de cada servo está incluida en el segmento que lo carga.
SEGMENTOS = {
    "muslo": dict(masa=146.32, cm=4.304, i_cm=1520.4),
    "pierna": dict(masa=117.00, cm=4.672, i_cm=1997.0),
    "pie": dict(masa=12.77, cm=2.485, i_cm=29.4),
}
LARGO_MUSLO = 0.10   # m, cadera → rodilla
LARGO_PIERNA = 0.10  # m, rodilla → tobillo
LARGO_PIE = 0.06     # m, solo para dibujar (SUPUESTO; el CM del pie va hacia adelante)

# --- Servos (hojas de datos TowerPro; a 4,8 V y 6 V) ---------------------------
# torque de bloqueo (kg·cm), tiempo por 60° sin carga (s), corriente de bloqueo
# (A, aproximada: no viene en todas las hojas de datos).
SERVOS = {
    "MG995": dict(torque=(8.5, 10.0), t60=(0.20, 0.16), i_bloqueo=(1.2, 1.5)),
    "SG5010": dict(torque=(5.5, 6.5), t60=(0.20, 0.16), i_bloqueo=(1.0, 1.2)),
}
VOLTAJES = (4.8, 6.0)
JUNTAS = ("cadera", "rodilla", "tobillo")
SERVO_DE = {"cadera": "MG995", "rodilla": "MG995", "tobillo": "SG5010"}
# Inercia del rotor reflejada J·N² (kg·m²). ESTIMADO: rotor de un motor DC
# pequeño ~2e-8 kg·m² y reducción N ≈ 180 (12 000 rpm → ~60 rpm). Ajustar con el
# ensayo de escalón.
ARMADURA = {"MG995": 6e-4, "SG5010": 4e-4}
BANDA_P = np.radians(4.0)       # error al que el control interno satura (SUPUESTO)
ZONA_MUERTA = np.radians(0.5)   # 5 µs de banda muerta del MG995 ≈ 0,5°
PERIODO_PWM = 0.020             # s, el servo actualiza su consigna a 50 Hz
I_REPOSO = 0.01                 # A por servo, electrónica interna

VOLTAJE = 5.0          # V, alimentación típica de los servos con un ESP32/Arduino
DT = 0.0005            # s
CICLOS = 3             # se simulan 3 ciclos y se analiza el último
ARMONICOS = 12         # suavizado de Fourier de las curvas (velocidades limpias)
FRACCION_VEL = 0.8     # velocidad máxima pedida / velocidad sin carga del servo
CASOS = ("sano", "crouch", "crouch_exo_mejora")
NOMBRES = {"sano": "Sano (Senden)", "crouch": "Crouch (C8)",
           "crouch_exo_mejora": "Crouch + exo (mejora de Lerner)"}
COLORES = {"sano": "#2a78b5", "crouch": "#c8553d", "crouch_exo_mejora": "#3a9a5b"}
PUNTOS_FIRMWARE = 100  # muestras por ciclo en trayectorias.h
# Con --tobillo-fijo el tobillo se queda en 0° (pie a 90° de la pierna) en las
# marchas: el SG5010 del prototipo se dañó. El pie pesa 12,8 g, así que casi no
# cambia la carga de cadera y rodilla.
TOBILLO_FIJO = False

# Ensayo de báscula: ángulos de la cadera (0 = colgando, 90 = horizontal)
ANGULOS_BASCULA = (90, 75, 60, 45, 30)
# Ensayo de escalón de la rodilla
ESCALON = np.radians(60.0)
LASTRES = (0.0, 0.050, 0.100)   # kg en el tobillo


def servo(nombre, voltaje):
    """τ_bloqueo (N·m), ω_vacío (rad/s) e I_bloqueo (A) interpolados al voltaje."""
    s = SERVOS[nombre]
    v = lambda par: float(np.interp(voltaje, VOLTAJES, par))
    return v(s["torque"]) * 0.0980665, np.radians(60.0) / v(s["t60"]), v(s["i_bloqueo"])


# --- Escala respecto al niño ---------------------------------------------------
def escala():
    """λ (longitudes) y comparación de masas con el niño de 6 años."""
    model, data = m6.cargar_modelo(False)
    mujoco.mj_kinematics(model, data)
    a = lambda j: data.xanchor[model.joint(j).id]
    largo_nino = (np.linalg.norm(a("hip_flexion_r") - a("knee_angle_r")),
                  np.linalg.norm(a("knee_angle_r") - a("ankle_angle_r")))
    lam = float(np.mean([LARGO_MUSLO / largo_nino[0], LARGO_PIERNA / largo_nino[1]]))
    masas_nino = {"muslo": model.body("femur_r").mass[0], "pierna": model.body("tibia_r").mass[0],
                  "pie": sum(model.body(b).mass[0] for b in ("talus_r", "calcn_r", "toes_r"))}
    return lam, largo_nino, masas_nino


# --- Modelo MuJoCo del prototipo -----------------------------------------------
def construir_modelo(voltaje, lastre=0.0):
    """Pierna colgada de la cadera (fija). Convención: cadera y rodilla en
    flexión positiva, tobillo en dorsiflexión positiva (como el resto del proyecto)."""
    spec = mujoco.MjSpec()
    spec.modelname = "prototipo_pierna"
    spec.option.timestep = DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_light(pos=[0, -1, 1.5], dir=[0, 1, -1])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.01], pos=[0, 0, 0.32],
                            rgba=[0.4, 0.4, 0.4, 1], contype=0, conaffinity=0)
    # eje de cada junta: +flexión de cadera lleva el muslo hacia adelante (+x),
    # +flexión de rodilla lleva la pierna hacia atrás, +dorsiflexión sube la punta
    ejes = {"cadera": [0, -1, 0], "rodilla": [0, 1, 0], "tobillo": [0, -1, 0]}
    posiciones = {"cadera": [0, 0, 0.30], "rodilla": [0, 0, -LARGO_MUSLO], "tobillo": [0, 0, -LARGO_PIERNA]}
    padre = spec.worldbody
    for junta, seg in zip(JUNTAS, SEGMENTOS):
        s = SEGMENTOS[seg]
        b = padre.add_body(name=seg, pos=posiciones[junta])
        b.explicitinertial = True
        b.mass = s["masa"] * 1e-3
        i = s["i_cm"] * 1e-7                       # g·cm² → kg·m²
        if seg == "pie":
            b.ipos = [s["cm"] * 1e-2, 0, 0]
            b.inertia = [0.1 * i, i, i]
        else:
            b.ipos = [0, 0, -s["cm"] * 1e-2]
            b.inertia = [i, i, 0.1 * i]
        tau, w0, _ = servo(SERVO_DE[junta], voltaje)
        b.add_joint(name=junta, type=mujoco.mjtJoint.mjJNT_HINGE, axis=ejes[junta],
                    damping=tau / w0, armature=ARMADURA[SERVO_DE[junta]])
        if seg == "pie":
            desde, hasta = [-0.01, 0, -0.012], [LARGO_PIE - 0.01, 0, -0.012]
        else:
            desde, hasta = [0, 0, 0], [0, 0, -(LARGO_MUSLO if seg == "muslo" else LARGO_PIERNA)]
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=desde + hasta, size=[0.008, 0, 0],
                   rgba=[0.85, 0.85, 0.9, 1], contype=0, conaffinity=0, density=0)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.011, 0.02, 0.02], rgba=[0.1, 0.1, 0.12, 1],
                   contype=0, conaffinity=0, density=0)    # servo en la articulación
        act = spec.add_actuator(name=f"servo_{junta}", target=junta, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gainprm[0] = tau
        act.ctrlrange = [-1, 1]
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        padre = b
    if lastre > 0:   # en el eje del tobillo: carga la rodilla, no el tobillo
        l = padre.add_body(name="lastre", pos=[0, 0, 0])
        l.explicitinertial = True
        l.mass, l.inertia = lastre, [1e-7] * 3
        l.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], rgba=[0.8, 0.6, 0.1, 1],
                   contype=0, conaffinity=0, density=0)
    model = spec.compile()
    return model, mujoco.MjData(model)


class Servos:
    """Control interno de los tres servos (ver la cabecera)."""

    def __init__(self, model, voltaje):
        self.model = model
        self.par = [servo(SERVO_DE[j], voltaje) for j in JUNTAS]
        self.retenido = np.zeros(3)
        self.proxima = 0.0

    def paso(self, data, t, comando):
        if t >= self.proxima - 1e-12:              # nueva consigna cada 20 ms
            self.retenido = np.array(comando, dtype=float)
            self.proxima += PERIODO_PWM
        err = self.retenido - data.qpos[:3]
        err = np.sign(err) * np.maximum(np.abs(err) - ZONA_MUERTA, 0.0)
        data.ctrl[:3] = np.clip(err / BANDA_P, -1, 1)

    def medir(self, data):
        """torque del motor (N·m, el que ve la corriente) y corriente (A) por servo."""
        torque, corriente = np.zeros(3), np.zeros(3)
        for k, (tau, w0, ib) in enumerate(self.par):
            r = data.ctrl[k] - data.qvel[k] / w0
            torque[k], corriente[k] = tau * r, I_REPOSO + ib * abs(r)
        return torque, corriente


# --- Trayectorias de marcha ----------------------------------------------------
class Curva:
    """Curva periódica suavizada con ARMONICOS armónicos (ángulo en rad por fase 0–1)."""

    def __init__(self, pct, grados):
        y = np.radians(np.interp(np.arange(100), pct, grados))
        self.c = np.fft.rfft(y)[:ARMONICOS + 1] / 100
        self.k = np.arange(ARMONICOS + 1)

    def __call__(self, fase, derivada=False):
        e = np.exp(2j * np.pi * np.outer(np.atleast_1d(fase), self.k))
        c = self.c * (2j * np.pi * self.k if derivada else 1)
        pesos = np.where(self.k == 0, 1.0, 2.0)
        return (e * c * pesos).real.sum(axis=1)


def curvas_caso(caso):
    """Cadera, rodilla y tobillo derechos en la convención del prototipo
    (tobillo en 0° si TOBILLO_FIJO)."""
    m = m6.caso_marcha(caso)
    c, pct = m["curvas"], m["curvas"]["pct"]
    signo = {junta: (curva, s) for curva, junta, s, lado in m["juntas"] if lado == "r"}
    out = {}
    for junta, nombre, flip in (("cadera", "hip_flexion_r", 1), ("rodilla", "knee_angle_r", -1),
                                ("tobillo", "ankle_angle_r", 1)):
        curva, s = signo[nombre]
        # signo lleva la curva a la convención del modelo de 6 años, donde la
        # flexión de rodilla es negativa; flip la vuelve positiva
        out[junta] = Curva(pct, flip * s * c[curva])
    if TOBILLO_FIJO:
        out["tobillo"] = Curva(np.array([0.0, 100.0]), np.zeros(2))
    return out, m["zancada"], m["despegue"]["r"]


def lento_minimo(curvas, zancada_proto, voltaje):
    """Factor de lentitud para que ninguna junta pida más de FRACCION_VEL·ω0."""
    fase = np.linspace(0, 1, 1000, endpoint=False)
    lento = 1.0
    for j in JUNTAS:
        w_max = np.abs(curvas[j](fase, derivada=True)).max() / zancada_proto
        lento = max(lento, w_max / (FRACCION_VEL * servo(SERVO_DE[j], voltaje)[1]))
    return np.ceil(lento * 2) / 2


def simular_marcha(caso, voltaje, lento, lam):
    curvas, zancada_nino, despegue = curvas_caso(caso)
    froude = zancada_nino * np.sqrt(lam)
    if lento is None:
        lento = lento_minimo(curvas, froude, voltaje)
    T = froude * lento
    model, data = construir_modelo(voltaje)
    sv = Servos(model, voltaje)
    cmd = lambda t: np.array([curvas[j](t / T % 1.0)[0] for j in JUNTAS])
    data.qpos[:3] = cmd(0.0)
    data.qvel[:3] = [curvas[j](0.0, derivada=True)[0] / T for j in JUNTAS]
    n = int(round(T / DT))
    reg = {k: [] for k in ("t", "cmd", "q", "torque", "corriente", "u")}
    for i in range(CICLOS * n):
        t = i * DT
        sv.paso(data, t, cmd(t))
        mujoco.mj_step(model, data)
        if i >= (CICLOS - 1) * n:
            tq, co = sv.medir(data)
            reg["t"].append(t + DT - (CICLOS - 1) * T)
            reg["cmd"].append(cmd(t + DT))
            reg["q"].append(data.qpos[:3].copy())
            reg["torque"].append(tq)
            reg["corriente"].append(co)
            reg["u"].append(data.ctrl[:3].copy())
    r = {k: np.array(v) for k, v in reg.items()}
    # Cada consigna nueva (cada 20 ms) da un pulso de torque: se reporta el
    # promedio móvil de un periodo PWM, como lo vería un INA219 que promedia.
    # Los picos instantáneos quedan en torque_crudo.
    r["torque_crudo"] = r["torque"]
    ventana = int(round(PERIODO_PWM / DT))
    promedio = lambda x: np.real(np.fft.ifft(np.fft.fft(x, axis=0) *
                                             np.fft.fft(np.r_[np.ones(ventana), np.zeros(len(x) - ventana)] / ventana)[:, None], axis=0))
    r["torque"], r["corriente"] = promedio(r["torque"]), promedio(r["corriente"])
    r.update(T=T, lento=lento, froude=froude, zancada_nino=zancada_nino, despegue=despegue, curvas=curvas)
    return r


def latencia(t, cmd, q, T, maximo=0.25):
    """Retardo (s) que minimiza el RMSE entre q(t) y cmd(t − retardo), periódico."""
    retardos = np.arange(0, maximo, 0.001)
    errores = [np.sqrt(np.mean((q - np.interp((t - d) % T, t, cmd, period=T)) ** 2)) for d in retardos]
    k = int(np.argmin(errores))
    return retardos[k], errores[k]


def metricas(r, voltaje):
    filas = []
    for k, j in enumerate(JUNTAS):
        tau, w0, ib = servo(SERVO_DE[j], voltaje)
        err = np.degrees(r["q"][:, k] - r["cmd"][:, k])
        lat, resto = latencia(r["t"], r["cmd"][:, k], r["q"][:, k], r["T"])
        filas.append(dict(junta=j, rmse=np.sqrt(np.mean(err ** 2)), err_max=np.abs(err).max(),
                          latencia=lat * 1e3, rmse_sin_retardo=np.degrees(resto),
                          torque_max=np.abs(r["torque"][:, k]).max(), pct_bloqueo=100 * np.abs(r["torque"][:, k]).max() / tau,
                          torque_rms=np.sqrt(np.mean(r["torque"][:, k] ** 2)),
                          corriente_media=r["corriente"][:, k].mean(), corriente_max=r["corriente"][:, k].max(),
                          saturado=100 * np.mean(np.abs(r["u"][:, k]) >= 0.999)))
    return filas


# --- Ensayo 1: báscula ---------------------------------------------------------
def ensayo_bascula(voltaje):
    """Lectura de una báscula que sostiene la pierna en un punto a distancia d
    del pivote (empuja vertical): F = τ_gravedad / (d · sin φ)."""
    model, data = construir_modelo(voltaje)
    filas = []
    for desc, junta, d, k in (("Pierna entera desde la cadera, apoyo en el tobillo", "cadera", 0.20, 0),
                              ("Pierna + pie desde la rodilla, apoyo en el tobillo", "rodilla", 0.10, 1)):
        for phi in ANGULOS_BASCULA:
            data.qpos[:] = 0.0
            data.qvel[:] = 0.0
            # la cadera gira el muslo; para el ensayo de rodilla el muslo queda
            # colgando y se levanta la pierna hacia atrás (flexión)
            data.qpos[k] = np.radians(phi)
            mujoco.mj_forward(model, data)
            tau = abs(data.qfrc_bias[k])
            filas.append(dict(ensayo=desc, angulo=phi, torque=tau,
                              gramos=tau / (9.81 * d * np.sin(np.radians(phi))) * 1e3))
    return filas


# --- Ensayo 2: escalón de rodilla ----------------------------------------------
def ensayo_escalon(voltaje, duracion=0.6, t0=0.05):
    salida = []
    for lastre in LASTRES:
        model, data = construir_modelo(voltaje, lastre)
        sv = Servos(model, voltaje)
        t_reg, q_reg = [], []
        for i in range(int(duracion / DT)):
            t = i * DT
            sv.paso(data, t, [0.0, ESCALON if t >= t0 else 0.0, 0.0])
            mujoco.mj_step(model, data)
            t_reg.append(t + DT - t0)
            q_reg.append(data.qpos[1])
        t_reg, q = np.array(t_reg), np.degrees(q_reg)
        fin = np.degrees(ESCALON)
        cruce = lambda f: t_reg[np.argmax(q >= f * fin)]
        salida.append(dict(lastre=lastre * 1e3, t=t_reg, q=q, subida=(cruce(0.9) - cruce(0.1)) * 1e3,
                           t95=cruce(0.95) * 1e3, sobrepaso=max(q.max() - fin, 0.0),
                           error_final=fin - q[-int(0.05 / DT):].mean()))
    return salida


def resumen_escalon_medido(t, q):
    fin = np.degrees(ESCALON)
    cruce = lambda f: t[np.argmax(q >= f * fin)]
    return dict(subida=(cruce(0.9) - cruce(0.1)) * 1e3, t95=cruce(0.95) * 1e3,
                sobrepaso=max(q.max() - fin, 0.0), error_final=fin - q[t > t.max() - 0.05].mean())


# --- Datos medidos -------------------------------------------------------------
def leer_medido(ruta):
    with open(ruta, encoding="utf-8") as f:
        columnas = [c.strip() for c in f.readline().lstrip("#").split(",")]
    datos = np.atleast_2d(np.genfromtxt(ruta, delimiter=",", skip_header=1))
    return {c: datos[:, i] for i, c in enumerate(columnas)}


def comparar_medido(r, med):
    """RMSE medido vs simulado y medido vs mandado, y latencia medida."""
    filas = []
    fase_t = med["t_s"] % r["T"]
    for k, j in enumerate(JUNTAS):
        if j not in med:
            continue
        ok = ~np.isnan(med[j])
        qm = np.radians(med[j][ok])
        ts = fase_t[ok]
        sim = np.interp(ts, r["t"], r["q"][:, k], period=r["T"])
        cmd = np.interp(ts, r["t"], r["cmd"][:, k], period=r["T"])
        orden = np.argsort(ts)
        lat, _ = latencia(ts[orden], np.interp(ts[orden], r["t"], r["cmd"][:, k], period=r["T"]), qm[orden], r["T"])
        filas.append(dict(junta=j, rmse_sim=np.degrees(np.sqrt(np.mean((qm - sim) ** 2))),
                          rmse_cmd=np.degrees(np.sqrt(np.mean((qm - cmd) ** 2))),
                          r=np.corrcoef(qm, sim)[0, 1], latencia=lat * 1e3, ts=ts, qm=np.degrees(qm)))
    if "corriente_A" in med:
        ok = ~np.isnan(med["corriente_A"])
        sim = np.interp(fase_t[ok], r["t"], r["corriente"].sum(axis=1), period=r["T"])
        filas.append(dict(junta="corriente total", media_medida=med["corriente_A"][ok].mean(),
                          media_sim=sim.mean(), r=np.corrcoef(med["corriente_A"][ok], sim)[0, 1]))
    return filas


# --- Firmware ------------------------------------------------------------------
def escribir_firmware(resultados, voltaje):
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


# --- Figuras -------------------------------------------------------------------
def figura_marcha(resultados, medidos, voltaje):
    fig, ejes = plt.subplots(4, len(CASOS), figsize=(13, 10), sharex="col", sharey="row")
    titulos = ["Cadera (°, flexión +)", "Rodilla (°, flexión +)", "Tobillo (°, dorsiflexión +)",
               "Torque del servo (% del bloqueo)"]
    for c, caso in enumerate(CASOS):
        r = resultados[caso]
        pct = 100 * r["t"] / r["T"]
        col = COLORES[caso]
        for k, j in enumerate(JUNTAS):
            ax = ejes[k, c]
            ax.plot(pct, np.degrees(r["cmd"][:, k]), color="#888888", lw=1.5, ls="--", label="mandado")
            ax.plot(pct, np.degrees(r["q"][:, k]), color=col, lw=2, label="simulado")
            for f in medidos.get(caso, []):
                if f["junta"] == j:
                    ax.plot(100 * f["ts"] / r["T"], f["qm"], ".", color="#222222", ms=3, label="medido")
            ax.axvline(r["despegue"], color="#bbbbbb", lw=1)
            ax.grid(alpha=0.25)
            if c == 0:
                ax.set_ylabel(titulos[k])
        ax = ejes[3, c]
        for k, (j, estilo) in enumerate(zip(JUNTAS, ("-", "--", ":"))):
            tau = servo(SERVO_DE[j], voltaje)[0]
            ax.plot(pct, 100 * r["torque"][:, k] / tau, color=col, lw=2 if k < 2 else 1.5, ls=estilo, label=j)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.grid(alpha=0.25)
        ax.set_xlabel("% del ciclo (línea gris: despegue)")
        if c == 0:
            ax.set_ylabel(titulos[3])
        ax.legend(fontsize=8, loc="upper right")
        ejes[0, c].set_title(f"{NOMBRES[caso]}\nzancada {r['T']:.2f} s (Froude ×{r['lento']:.1f})", fontsize=10)
    ejes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"Prototipo 1:3 en el aire: marcha mandada vs simulada (servos a {voltaje:.1f} V)")
    fig.tight_layout()
    fig.savefig(RESULTADOS / "validacion_prototipo_marcha.png", dpi=160)


def figura_escalon(escalones, medidos):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tonos = ("#9cc3e4", "#4f8fc7", "#1f5a8f")
    for e, tono in zip(escalones, tonos):
        ax.plot(e["t"] * 1e3, e["q"], color=tono, lw=2, label=f"simulado, {e['lastre']:.0f} g")
    for nombre, (t, q) in medidos.items():
        ax.plot(t * 1e3, q, ".", ms=3, color="#222222", label=f"medido, {nombre} g")
    ax.axhline(np.degrees(ESCALON), color="#888888", ls="--", lw=1)
    ax.set_xlabel("tiempo desde el escalón (ms)")
    ax.set_ylabel("rodilla (°)")
    ax.set_title("Escalón de rodilla 0 → 60° con lastre en el tobillo")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTADOS / "validacion_prototipo_escalon.png", dpi=160)


def ver(caso, voltaje, lento, lam):
    import mujoco.viewer
    r = simular_marcha(caso, voltaje, lento, lam)
    model, data = construir_modelo(voltaje)
    with mujoco.viewer.launch_passive(model, data) as v:
        inicio = time.time()
        while v.is_running():
            t = (time.time() - inicio) % r["T"]
            data.qpos[:3] = [np.interp(t, r["t"], r["q"][:, k]) for k in range(3)]
            mujoco.mj_forward(model, data)
            v.sync()
            time.sleep(0.01)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voltaje", type=float, default=VOLTAJE)
    ap.add_argument("--lento", type=float, default=None, help="factor sobre la zancada de Froude (por defecto, automático)")
    ap.add_argument("--ver", choices=CASOS)
    ap.add_argument("--tobillo-fijo", action="store_true", help="tobillo en 0° en las marchas (servo dañado)")
    ap.add_argument("--medido", nargs="*", default=[], help="caso=archivo.csv")
    ap.add_argument("--escalon-medido", nargs="*", default=[], help="lastre_g=archivo.csv")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")   # λ, ³ y ⁴ en consolas cp1252 de Windows
    global TOBILLO_FIJO
    TOBILLO_FIJO = a.tobillo_fijo
    if TOBILLO_FIJO:
        print("Tobillo FIJO en 0° en las marchas (y en trayectorias.h).")

    lam, largo_nino, masas_nino = escala()
    if a.ver:
        ver(a.ver, a.voltaje, a.lento, lam)
        return
    RESULTADOS.mkdir(exist_ok=True)

    print(f"\nEscala: muslo del niño {largo_nino[0] * 100:.1f} cm, pierna {largo_nino[1] * 100:.1f} cm "
          f"-> λ = {lam:.3f} (1:{1 / lam:.2f})")
    print(f"{'segmento':8s} {'prototipo (g)':>14s} {'niño·λ³ (g)':>12s} {'relación':>9s}")
    for seg, s in SEGMENTOS.items():
        ideal = masas_nino[seg] * lam ** 3 * 1e3
        print(f"{seg:8s} {s['masa']:14.1f} {ideal:12.1f} {s['masa'] / ideal:9.2f}")
    print("  (relación ≠ 1: el prototipo no es dinámicamente semejante en masa; los torques\n"
          "   del prototipo no se trasladan al niño con λ⁴, solo el método y los tiempos)")
    print("\nServos a %.1f V:" % a.voltaje)
    for j in JUNTAS:
        tau, w0, ib = servo(SERVO_DE[j], a.voltaje)
        print(f"  {j:8s} {SERVO_DE[j]:7s} bloqueo {tau:.2f} N·m, vacío {np.degrees(w0):.0f}°/s, "
              f"I_bloqueo ≈ {ib:.1f} A, J·N² = {ARMADURA[SERVO_DE[j]]:.0e} kg·m² (estimado)")

    print("\n=== Ensayo 1: báscula (cadera o rodilla sueltas, las demás juntas fijas) ===")
    print("  Lectura esperada (g) con la pierna recta y la báscula bajo el tobillo.")
    for f in ensayo_bascula(a.voltaje):
        print(f"  {f['ensayo']:52s} {f['angulo']:3d}°  τ = {f['torque'] * 100:5.2f} N·cm  -> {f['gramos']:6.1f} g")

    print("\n=== Ensayo 2: escalón de rodilla 0 → 60° (muslo colgando) ===")
    escalones = ensayo_escalon(a.voltaje)
    for e in escalones:
        print(f"  lastre {e['lastre']:5.0f} g: subida 10–90 % {e['subida']:5.1f} ms, t95 {e['t95']:5.1f} ms, "
              f"sobrepaso {e['sobrepaso']:4.1f}°, error final {e['error_final']:4.1f}°")
    escalon_med = {}
    for arg in a.escalon_medido:
        nombre, ruta = arg.split("=", 1)
        d = leer_medido(ruta)
        escalon_med[nombre] = (d["t_s"], d["rodilla"])
        m = resumen_escalon_medido(d["t_s"], d["rodilla"])
        print(f"  MEDIDO {nombre} g: subida {m['subida']:5.1f} ms, t95 {m['t95']:5.1f} ms, "
              f"sobrepaso {m['sobrepaso']:4.1f}°, error final {m['error_final']:4.1f}°")
    figura_escalon(escalones, escalon_med)

    print("\n=== Ensayo 3: marchas en el aire ===")
    # el mismo factor de lentitud en las tres marchas, para compararlas
    lento = a.lento
    if lento is None:
        lento = max(lento_minimo(cv, z * np.sqrt(lam), a.voltaje)
                    for cv, z, _ in (curvas_caso(c) for c in CASOS))
    resultados = {c: simular_marcha(c, a.voltaje, lento, lam) for c in CASOS}
    medidos = {}
    for arg in a.medido:
        caso, ruta = arg.split("=", 1)
        medidos[caso] = comparar_medido(resultados[caso], leer_medido(ruta))
    for caso in CASOS:
        r = resultados[caso]
        print(f"\n  {NOMBRES[caso]}: zancada niño {r['zancada_nino']:.3f} s -> Froude {r['froude']:.3f} s "
              f"-> prototipo {r['T']:.3f} s (×{r['lento']:.1f})")
        print(f"  {'junta':8s} {'RMSE °':>7s} {'máx °':>6s} {'lat ms':>7s} {'τ máx N·m':>10s} {'% bloq':>7s} "
              f"{'I media A':>10s} {'I máx A':>8s} {'% sat':>6s}")
        for f in metricas(r, a.voltaje):
            print(f"  {f['junta']:8s} {f['rmse']:7.2f} {f['err_max']:6.2f} {f['latencia']:7.0f} {f['torque_max']:10.3f} "
                  f"{f['pct_bloqueo']:7.0f} {f['corriente_media']:10.3f} {f['corriente_max']:8.2f} {f['saturado']:6.1f}")
        print(f"  corriente total media {r['corriente'].sum(axis=1).mean():.2f} A, "
              f"pico {r['corriente'].sum(axis=1).max():.2f} A (dimensionar la fuente)")
        for f in medidos.get(caso, []):
            if "rmse_sim" in f:
                print(f"  MEDIDO {f['junta']:8s}: RMSE vs simulado {f['rmse_sim']:.2f}°, vs mandado {f['rmse_cmd']:.2f}°, "
                      f"r = {f['r']:.3f}, latencia {f['latencia']:.0f} ms")
            else:
                print(f"  MEDIDO corriente total: media {f['media_medida']:.2f} A vs simulada {f['media_sim']:.2f} A, "
                      f"r = {f['r']:.3f}")
    figura_marcha(resultados, medidos, a.voltaje)
    escribir_firmware(resultados, a.voltaje)
    print(f"\nFiguras: {RESULTADOS / 'validacion_prototipo_marcha.png'} y validacion_prototipo_escalon.png")
    print(f"Trayectorias para el sketch: {FIRMWARE / 'trayectorias.h'}")


if __name__ == "__main__":
    main()
