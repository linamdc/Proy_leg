# Bono: firmware del prototipo físico de la pierna

El prototipo es una pierna de 3 segmentos a escala ~1:2,8 del niño de 6 años
(muslo y pierna de 10 cm, más un pie). Tiene servos MG995 en la cadera y la
rodilla y un SG5010 en el tobillo, y lo controla un ESP32. El firmware hace que
la pierna, colgada en el aire, reproduzca tres marchas del proyecto:

| Comando | Marcha | Origen de las curvas |
|---|---|---|
| `1` | Sana | Senden, niños de 3 a 6 años |
| `2` | Crouch | Niño C8 de Steele 2010 (marcha agachada) |
| `3` | Crouch + exo | C8 con los +12° de extensión de rodilla que midió Lerner con su exo |

## Archivos (`firmware/marcha_prototipo/`)

| Archivo | Qué es |
|---|---|
| `marcha_prototipo.ino` | Sketch para el ESP32 (también funciona en un Arduino UNO/Nano/Mega). |
| `trayectorias.h` | Tablas con los ángulos de cadera, rodilla y tobillo de las 3 marchas (100 puntos por ciclo), con el periodo de cada una. No editarlo a mano. |

Las trayectorias actuales están hechas para servos a 4,8 V (alimentados por USB)

`trayectorias.h` ya viene generado, así que para usar el firmware no hace falta
Python. Solo si quieres cambiar el voltaje, la velocidad o volver a mover el
tobillo

```bash
python scripts/validacion_prototipo.py --voltaje 4.8 --tobillo-fijo
```

## Conexiones

| Servo | ESP32 | Arduino |
|---|---|---|
| Cadera (MG995) | GPIO 18 | pin 9 |
| Rodilla (MG995) | GPIO 19 | pin 10 |
| Tobillo (SG5010) | GPIO 23 | pin 12 |

## Cómo correrlo

### 1. Cargar el sketch

1. Abre `firmware/marcha_prototipo/marcha_prototipo.ino` en el Arduino IDE. La
   carpeta tiene que contener también `trayectorias.h`.
2. Conectar la placa y subir el archivo
3. Abre el monitor serie a **115200 baud**, con el fin de línea en **"Nueva línea"**.
   Debe aparecer:
   ```
   # 1=sano 2=crouch 3=crouch_exo_mejora e=escalon 0=parar | p/c/s/a/z/? calibrar
   ```

### 2. Calibrar
Esto no es necesario hacerlo dado que ya lo calibramos. En caso de querer cambiar la posición cero se debe realizar esta calibración.
Cada servo tiene que saber qué pulso corresponde a 0° articular y en qué sentido gira. 
En los comandos, `j` es la junta: 0 = cadera, 1 = rodilla, 2 = tobillo.

| Comando | Acción |
|---|---|
| `p j us` | Manda un pulso crudo en µs, p. ej. `p 1 1450`. Ve probando valores hasta que la junta quede en 0°. |
| `c j us` | Usa ese pulso como 0° de la junta j. |
| `s j` | Invierte el sentido de la junta j, para que + sea flexión (o dorsiflexión en el tobillo). |
| `a j grados` | Lleva la junta j a un ángulo, p. ej. `a 1 45`, para comprobar la calibración. |
| `z` | Pose cero: las tres juntas a 0°. |
| `?` | Imprime la calibración actual (`CENTRO_US` y `SIGNO`). 

### 3. Correr las marchas

| Comando | Qué hace |
|---|---|
| `1`, `2` o `3` | La pierna va despacio (2 s) a la primera pose, espera 1 s y hace 5 ciclos de esa marcha. |
| `e` | Escalón de rodilla: 0,5 s en 0° y luego salta a 60° durante 1 s. |
| `0` | Para y vuelve a la pose cero. |
