"""
Controlador del exoesqueleto de rodilla: máquina de estados en tiempo real.

Es el mismo controlador en todos los scripts:
  - resultados_proyecto.py (fig3_sensores): lee la marcha MEDIDA de C8, en
    lazo abierto (su torque no cambia esa marcha);
  - marcha_musculos_6y.py (control="sensores"): lee los sensores del propio
    modelo de MuJoCo (FSR de la plantilla y encoder del motor) y su torque
    mueve ese modelo, en LAZO CERRADO.

Es causal: en cada muestra solo usa lo medido hasta ese instante, como lo
haría el microcontrolador del dispositivo.

Niveles del control (jerárquico):
  - alto, estimación de fase (lazo cerrado por eventos):
      OSC_TARDIA / OSC_TEMPRANA -> APOYO   cuando la suma de los FSR pasa de UMBRAL_APOYO[0]
      APOYO -> OSC_TEMPRANA                cuando baja de UMBRAL_APOYO[1] (histéresis), y no
                                           antes de APOYO_MINIMO (antirrebote)
      OSC_TEMPRANA -> OSC_TARDIA           cuando la rodilla se extiende a más de UMBRAL_EXTENSION
  - medio, ley de asistencia: torque según el estado y el avance dentro del
    apoyo (tiempo desde el contacto / duración estimada del apoyo, que se
    adapta en cada paso):
      APOYO         perfil (p. ej. musculos_6y.perfil_correctivo) según ese avance
      OSC_TEMPRANA  0 (el exo deja doblar la rodilla)
      OSC_TARDIA    rampa hasta nivel_final
  - bajo, el driver del motor: torque por corriente (no se modela; el
    actuador de MuJoCo da el torque mandado). Saturación a ±TORQUE_MAX_EXO, y
    sin torque extensor por debajo de FLEXION_MINIMA (seguridad).

Modelo de los sensores: ruido gaussiano en los FSR, cuantización del encoder,
velocidad = diferencia del encoder en una ventana de VENTANA_VELOCIDAD, y
LATENCIA del evento al cambio de torque.
"""

from collections import deque

import numpy as np

import exo

FRECUENCIA = 500                 # Hz, controlador
LATENCIA = 0.020                 # s, del evento al cambio de torque (requerimiento ≤ 20 ms)
RUIDO_FSR = 0.02                 # pesos corporales (desvío estándar)
UMBRAL_APOYO = (0.10, 0.05)      # pesos corporales: entra / sale (histéresis)
BITS_ENCODER = 14
VENTANA_VELOCIDAD = 0.010        # s, la velocidad es la pendiente del encoder en esta ventana
UMBRAL_EXTENSION = 150.0         # °/s de extensión que marcan la oscilación tardía
# Antirrebote: al pisar, el pie puede rebotar y el FSR caer un instante bajo el
# umbral. Un despegue antes de APOYO_MINIMO desde el contacto se ignora, y la
# duración del apoyo solo se adapta con valores dentro de ADAPTACION × la estimada.
APOYO_MINIMO = 0.150             # s (el apoyo de C8 dura ~0,64 s)
ADAPTACION = (0.6, 1.5)
# Seguridad por software: sin torque extensor si la rodilla ya está casi recta
# (además del tope mecánico de 0° del exo).
FLEXION_MINIMA = 5.0             # °
ESTADOS = ("APOYO", "OSC_TEMPRANA", "OSC_TARDIA")


class MaquinaEstados:
    """Controlador de UNA rodilla. Se llama a actualizar() a FRECUENCIA Hz."""

    def __init__(self, perfil_s, perfil_tau, apoyo_est, tardia_dur, nivel_final, *,
                 rng=None, estado="OSC_TARDIA", t_contacto=None, t_tardia=0.0):
        """perfil_s, perfil_tau: torque del apoyo (N·m) en función del avance
        dentro del apoyo (0..1). apoyo_est: duración inicial estimada del apoyo
        (s). tardia_dur: duración de la rampa de la oscilación tardía (s).
        nivel_final: torque al final de la rampa (N·m)."""
        orden = np.argsort(perfil_s)
        self.perfil_s, self.perfil_tau = np.asarray(perfil_s)[orden], np.asarray(perfil_tau)[orden]
        self.apoyo_est, self.tardia_dur, self.nivel_final = apoyo_est, tardia_dur, nivel_final
        self.rng = rng if rng is not None else np.random.default_rng(1)
        self.estado, self.t_contacto, self.t_tardia = estado, t_contacto, t_tardia
        self.pico_visto = False
        self.paso_encoder = 360.0 / 2**BITS_ENCODER
        self.historia = deque(maxlen=int(round(VENTANA_VELOCIDAD * FRECUENCIA)) + 1)
        self.cola = deque([0.0] * int(round(LATENCIA * FRECUENCIA)))
        self.fsr = self.enc = self.vel = self.mandado = 0.0

    def medir(self, fuerza_pie, flexion):
        """Sensores: fuerza del pie (× peso corporal) y flexión de rodilla (°)."""
        self.fsr = max(fuerza_pie + self.rng.normal(0, RUIDO_FSR), 0.0)
        self.enc = np.round(flexion / self.paso_encoder) * self.paso_encoder
        self.historia.append(self.enc)
        h = self.historia
        self.vel = (h[-1] - h[0]) * FRECUENCIA / (len(h) - 1) if len(h) > 1 else 0.0   # °/s, + = flexiona

    def actualizar(self, t, fuerza_pie, flexion):
        """Una muestra del controlador. Devuelve el torque que llega al motor
        (N·m, + = extensor), con la latencia."""
        self.medir(fuerza_pie, flexion)
        if self.estado != "APOYO" and self.fsr > UMBRAL_APOYO[0]:
            self.estado, self.t_contacto = "APOYO", t
        elif (self.estado == "APOYO" and self.fsr < UMBRAL_APOYO[1]
              and (self.t_contacto is None or t - self.t_contacto > APOYO_MINIMO)):
            if self.t_contacto is not None:
                medido = t - self.t_contacto
                if ADAPTACION[0] * self.apoyo_est < medido < ADAPTACION[1] * self.apoyo_est:
                    self.apoyo_est = 0.5 * self.apoyo_est + 0.5 * medido   # se adapta a cada niño
            self.estado, self.pico_visto = "OSC_TEMPRANA", False
        elif self.estado == "OSC_TEMPRANA":
            if self.vel < 0:
                self.pico_visto = True                         # la rodilla ya empezó a extenderse
            if self.pico_visto and -self.vel > UMBRAL_EXTENSION:
                self.estado, self.t_tardia = "OSC_TARDIA", t

        if self.estado == "APOYO" and self.t_contacto is not None:
            s = (t - self.t_contacto) / self.apoyo_est
            cmd = np.interp(s, self.perfil_s, self.perfil_tau, right=0.0)
        elif self.estado == "OSC_TARDIA" and self.t_contacto is not None:
            cmd = min(1.0, (t - self.t_tardia) / self.tardia_dur) * self.nivel_final
        else:
            cmd = 0.0                                          # oscilación temprana: libre
        if cmd > 0 and self.enc < FLEXION_MINIMA:
            cmd = 0.0                                          # seguridad: no empujar a la hiperextensión
        self.cola.append(float(np.clip(cmd, -exo.TORQUE_MAX_EXO, exo.TORQUE_MAX_EXO)))
        self.mandado = self.cola.popleft()
        return self.mandado
