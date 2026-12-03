# Proy_leg

Proyecto de Wearable Robotics: exoesqueleto de rodilla para un niño con parálisis cerebral y marcha agachada, simulado en MuJoCo sobre un modelo musculoesquelético pediátrico de 6 años.

El caso de referencia es P4 de Lerner et al. 2017 (5 años, 20,6 kg, PC espástica diplejía, cuádriceps de 0,69 N·m/kg). Para la marcha agachada completa se usa el niño C8 de Steele et al. 2010, el único con cinemática, fuerzas del suelo y centro de presión del mismo niño.

## Instalación

Python 3.10 o superior (probado con 3.13).

```bash
pip install mujoco numpy scipy matplotlib pillow
```

Versiones probadas: `mujoco` 3.16.0, `numpy` 2.2.4, `scipy` 1.15.2, `matplotlib` 3.10.1, `pillow` 11.1.0.

Solo para algunos scripts:
- `openpyxl` (3.1.5): `preparar_datos_marcha*.py` y `preparar_fuerzas_marcha.py`, que leen los Excel originales.
- `opensim`: `modelo_6y_marcha.py`. MyoConverter: `convertir_6y_mujoco.py`.
- `myo_sim`: solo los scripts `old_` de la primera etapa. Se clona dentro del repo (no se sube) y se instala con `pip install -e myo_sim`.

## Estructura

```
scripts/      código (los que empiezan por old_ son de etapas anteriores)
modelos/      nino6y_mujoco/: el modelo de 6 años en MuJoCo (el que se usa)
              old_pierna_nino/: la pierna MyoLeg escalada de la primera etapa
data/         marcha/: curvas de Senden, Lerner y Steele en CSV
              opensim_6y/: el modelo OpenSim de 6 años reducido para marcha
resultados/   figuras y GIFs
docs/         introducción y metodología del informe
```

## Cómo se corre

Los datos y el modelo ya están generados, así que normalmente solo hacen falta estos:

```bash
python scripts/resultados_proyecto.py            # fig1 a fig5 (tarda unos minutos)
python scripts/figura_exo_sensores.py            # fig_exo_sensores: el exo y dónde va cada sensor
python scripts/comparar_marcha.py --musculos     # visor: sano | C8 sin exo | C8 con exo (simulados)
python scripts/comparar_marcha.py --teoria       # visor: sano | C8 esperado según Lerner | C8 simulado con exo
```

Por partes:

```bash
python scripts/marcha_6y.py --caso crouch           # marcha medida de C8 en el modelo
python scripts/dinamica_inversa_6y.py               # torque de rodilla neto y biológico
python scripts/musculos_6y.py                       # activaciones musculares (optimización estática)
python scripts/marcha_musculos_6y.py                # simulación con músculos, exo por reloj y en lazo cerrado
python scripts/marcha_musculos_6y.py --ver encendido
```

`--lento 2` en los visores pone la marcha a media velocidad, y `--gif` guarda un GIF en `resultados/` en vez de abrir el visor.

## Cómo se llegó a la versión final

### Prototipo físico (bono)

El sketch `firmware/marcha_prototipo/marcha_prototipo.ino` hace que el prototipo de la pierna (servos en cadera, rodilla y tobillo, controlados por un ESP32) reproduzca las marchas sana, crouch y crouch con exo. Corre en un ESP32 (instala la librería **ESP32Servo** desde el gestor de librerías del IDE de Arduino) o en un Arduino (librería `Servo`, que ya viene incluida). Las conexiones, la calibración y los comandos están en [`README_BONO.md`](README_BONO.md).

### Modelos OpenSim de 6 años
El proyecto pasó por cuatro etapas. Lo de las primeras quedó con el prefijo `old_` para que se vea el proceso; sigue funcionando, pero los resultados finales no salen de ahí.

1. **Pierna MyoLeg escalada** (`old_modelo_nino.py`, `old_prueba_poplitea.py`, `old_exportar_pierna.py`, `old_mover_pierna.py`, `old_marcha.py`, `modelos/old_pierna_nino/`). Se escaló el modelo adulto de MyoSuite al tamaño de P4, se calibró la fuerza con McKay et al. 2017 y se modelaron escenarios de acortamiento de isquiotibiales con la prueba del ángulo poplíteo. Problemas: el niño seguía teniendo proporciones y brazos de momento de adulto, y era una sola pierna con la pelvis fija ("caminaba en el aire").
2. **Modelo pediátrico de 6 años** (`modelo_6y_marcha.py`, `convertir_6y_mujoco.py`, `ajustar_mujoco316.py`). Se tomó el modelo OpenSim de Schmid et al. 2020, se redujo a pelvis, piernas y torso y se pasó a MuJoCo con MyoConverter. Al principio la marcha de PC mezclaba la rodilla de P4 con la cadera y el tobillo de un niño sano (casos `pc` de `marcha_6y.py`), lo que dejaba el pie en puntas; después se cambió a C8, que tiene todo medido.
3. **Primera simulación dinámica** (`old_dinamica_6y.py`, `resultados/old_dinamica_6y_exp*.png`). Pelvis guiada y PDs en vez de músculos. Se descartó porque con la pelvis impuesta y el pie apoyado la ayuda del exo se repartía entre cadera, tobillo y suelo, y los resultados dependían de las ganancias. En su lugar se usó dinámica inversa para el esfuerzo. En la comparación visual, la mejora de postura se impuso a mano con los +12° de Lerner (`resultados/old_comparacion_marcha.gif`).
4. **Versión final**: dinámica inversa de C8 (`dinamica_inversa_6y.py`), optimización estática (`musculos_6y.py`) y simulación hacia adelante con músculos (`marcha_musculos_6y.py`), donde el exo sí cambia la rodilla. El exo se controla con una máquina de estados que lee los FSR y el encoder del modelo (`controlador_exo.py`, lazo cerrado). Se compararon tres perfiles de torque y se eligió el correctivo.

## Resultados

| Archivo | Qué muestra |
|---|---|
| `fig1_problema.png` | rodilla y momento de rodilla: niño sano, P4 y C8 |
| `fig2_solucion.png` | torque del exo y torque y potencia biológicos de C8 con cada perfil |
| `fig3_sensores.png` | FSR, encoder y máquina de estados sobre la marcha de C8 |
| `fig4_postura.png` | simulación con músculos: cuánto extiende la rodilla cada perfil |
| `fig5_teoria_vs_simulacion.png` | lo que logra el exo frente a lo esperado |
| `fig_exo_sensores.png` | el exo y la ubicación de los sensores |
| `comparacion_musculos.gif`, `comparacion_teoria.gif` | las comparaciones en MuJoCo |
| `dinamica_inversa_6y_crouch.png`, `musculos_6y.png`, `marcha_musculos_6y.png` | figuras de apoyo de cada paso |
| `old_*` | figuras de etapas anteriores |

## Datos

- Senden et al. 2023: niños con desarrollo típico de 3 a 6 años, velocidad lenta (OSF 3xqew).
- Lerner et al. 2017: rodilla, momento de rodilla y perfil de torque del exo de P4 (digitalizados).
- Steele et al. 2010: marcha agachada (SimTK, crouchgait); se usa el niño C8.
- Schmid et al. 2020: modelo OpenSim de 6 años (SimTK, spine-children).

Los CSV de `data/marcha/` se regeneran con los `preparar_*.py` si se tienen los archivos originales.
