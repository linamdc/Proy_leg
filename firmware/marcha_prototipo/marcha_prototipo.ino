// Reproduce en el prototipo (cadera, rodilla y tobillo) las tres marchas de
// trayectorias.h y registra por serie lo mandado
//
// Comandos por el monitor serie (115200 baud, fin de línea "Nueva línea"):
//   1 = sano    2 = crouch    3 = crouch_exo_mejora
//   e = escalón de rodilla 0 -> 60° (muslo colgando)    0 = parar y volver a cero
// Calibración (j = 0 cadera, 1 rodilla, 2 tobillo):
//   p j us     pulso crudo en µs a la junta j (ej. "p 1 1450")
//   c j us     usa us como CENTRO_US[j] (0° articular) hasta reiniciar
//   s j        invierte SIGNO[j] hasta reiniciar
//   a j grados ángulo articular a la junta j con la calibración actual
//   z          pose cero (las tres juntas a 0°)
//   ?          imprime la calibración actual para copiarla al código
// trayectorias.h lo GENERA validacion_prototipo.py: no editarlo a mano.

#include "trayectorias.h"
#ifdef ESP32
#include <ESP32Servo.h>
#else
#include <Servo.h>
#endif

//CALIBRAR con el prototipo
// Pines de señal de los servos: cadera, rodilla, tobillo (respectivamente)
#ifdef ESP32
const int PIN_SERVO[3] = {18, 19, 23};
const int PIN_LED = 2;
#else
const int PIN_SERVO[3] = {9, 10, 12};
const int PIN_LED = LED_BUILTIN;
#endif
// Pulso (µs) que deja cada junta en 0° articular (pierna recta, pie a 90°) 
// No es necesario cambiar este valor dado que ya esta probado
int CENTRO_US[3] = {1500, 500, 2000};
// +1 o -1 según cómo quedó montado cada servo (que + sea flexión/dorsiflexión)
int SIGNO[3] = {+1, +1, +1};
const float US_POR_GRADO = 2000.0 / 180.0; 
const int US_MIN = 500, US_MAX = 2500;
const uint8_t N_CICLOS = 5; // ciclos de marcha por ensayo
const uint32_t PERIODO_LOG_MS = 10;  

// ---------- Estado ----------
Servo servos[3];
int caso = -1;              
uint32_t t_inicio = 0, t_log = 0;  
uint8_t ciclo_actual = 0;   
bool led = false;        

// Manda los ángulos articulares (°) a los tres servos. Saturación en US_MIN..US_MAX para no forzar el servo contra su tope mecánico.
void escribirAngulos(const float ang[3]) {
  for (int j = 0; j < 3; j++) {
    int us = CENTRO_US[j] + SIGNO[j] * ang[j] * US_POR_GRADO;
    servos[j].writeMicroseconds(constrain(us, US_MIN, US_MAX));
  }
}

// Ángulo (°) de la trayectoria
void angulosEnFase(int c, float fase, float ang[3]) {
  float x = fase * N_PUNTOS;
  int i0 = (int)x % N_PUNTOS, i1 = (i0 + 1) % N_PUNTOS;
  float a = x - (int)x;   
  for (int j = 0; j < 3; j++) {
    int16_t v0 = pgm_read_word(&TRAY[c][i0][j]);
    int16_t v1 = pgm_read_word(&TRAY[c][i1][j]);
    ang[j] = 0.1 * (v0 + a * (v1 - v0));
  }
}

// Lleva la pierna despacio (2 s) de su pose actual a la pose 'destino'.
float pose[3] = {0, 0, 0};
void irA(const float destino[3]) {
  float inicio[3] = {pose[0], pose[1], pose[2]};
  for (int k = 1; k <= 100; k++) {
    float p[3];
    for (int j = 0; j < 3; j++) p[j] = inicio[j] + (destino[j] - inicio[j]) * k / 100.0;
    escribirAngulos(p);
    delay(20);
  }
  for (int j = 0; j < 3; j++) pose[j] = destino[j];
}

// Imprime una fila CSV con tiempo, fase y ángulos mandados
void registrar(uint32_t t, float fase, const float ang[3]) {
  Serial.print(t); Serial.print(','); Serial.print(fase, 3);
  for (int j = 0; j < 3; j++) { Serial.print(','); Serial.print(ang[j], 1); }
#ifdef LEER_POT
  for (int j = 0; j < 3; j++) { Serial.print(','); Serial.print(analogRead(PIN_POT[j])); }
#endif
#ifdef USAR_INA219
  Serial.print(','); Serial.print(ina219.getCurrent_mA() / 1000.0, 3);
#endif
  Serial.println();
}

// Prepara un ensayo (c = caso de marcha, o 99 = escalón): lleva la pierna a
// la primera pose, espera 1 s quieta e imprime el encabezado del CSV.
void empezar(int c) {
  float primera[3];
  if (c == 99) { primera[0] = primera[1] = primera[2] = 0; }
  else angulosEnFase(c, 0.0, primera);
  irA(primera);
  delay(1000);
  Serial.print("# caso "); Serial.println(c == 99 ? "escalon" : NOMBRES[c]);
  Serial.print("t_ms,fase,cadera,rodilla,tobillo");
#ifdef LEER_POT
  Serial.print(",pot_cadera,pot_rodilla,pot_tobillo");
#endif
#ifdef USAR_INA219
  Serial.print(",corriente_A");
#endif
  Serial.println();
  caso = c;
  ciclo_actual = 255;
  t_inicio = t_log = millis();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LED, OUTPUT);
  for (int j = 0; j < 3; j++) {
#ifdef ESP32
    servos[j].setPeriodHertz(50);
#endif
    servos[j].attach(PIN_SERVO[j], US_MIN, US_MAX);
    servos[j].writeMicroseconds(CENTRO_US[j]);
    delay(600);
  }
#ifdef USAR_INA219
  ina219.begin();
#endif
  escribirAngulos(pose);
  Serial.println("# 1=sano 2=crouch 3=crouch_exo_mejora e=escalon 0=parar | p/c/s/a/z/? calibrar");
}

// Imprime CENTRO_US y SIGNO
void imprimirCalibracion() {
  Serial.print("int CENTRO_US[3] = {");
  for (int j = 0; j < 3; j++) { Serial.print(CENTRO_US[j]); Serial.print(j < 2 ? ", " : "};\n"); }
  Serial.print("int SIGNO[3] = {");
  for (int j = 0; j < 3; j++) { Serial.print(SIGNO[j] > 0 ? "+1" : "-1"); Serial.print(j < 2 ? ", " : "};\n"); }
}

void comando(String linea) {
  linea.trim();
  if (linea.length() == 0) return;
  char k = linea.charAt(0);   // letra del comando
  int j = -1;                 // junta (0 cadera, 1 rodilla, 2 tobillo)
  float valor = 0;            // µs o grados, según el comando
  if (linea.length() > 2) {
    String resto = linea.substring(1);
    resto.trim();
    j = resto.toInt();
    int esp = resto.indexOf(' ');
    if (esp > 0) valor = resto.substring(esp + 1).toFloat();
  }
  bool junta_ok = (j >= 0 && j < 3);
  if (k >= '1' && k < '1' + N_CASOS && linea.length() == 1) empezar(k - '1');
  else if (k == 'e') empezar(99);
  else if (k == '0') { caso = -1; float cero[3] = {0, 0, 0}; irA(cero); Serial.println("# quieto"); }
  else if (k == 'z') { caso = -1; float cero[3] = {0, 0, 0}; irA(cero); Serial.println("# pose cero"); }
  else if (k == 'p' && junta_ok) {
    caso = -1;
    servos[j].writeMicroseconds(constrain((int)valor, US_MIN, US_MAX));
    Serial.print("# junta "); Serial.print(j); Serial.print(" pulso "); Serial.println((int)valor);
  }
  else if (k == 'c' && junta_ok) { CENTRO_US[j] = (int)valor; imprimirCalibracion(); }
  else if (k == 's' && junta_ok) { SIGNO[j] = -SIGNO[j]; imprimirCalibracion(); }
  else if (k == 'a' && junta_ok) {
    caso = -1;
    float destino[3] = {pose[0], pose[1], pose[2]};
    destino[j] = valor;
    irA(destino);
    Serial.print("# junta "); Serial.print(j); Serial.print(" a "); Serial.print(valor, 1); Serial.println(" grados");
  }
  else if (k == '?') imprimirCalibracion();
  else Serial.println("# comando no reconocido");
}

void loop() {
  if (Serial.available()) comando(Serial.readStringUntil('\n'));
  if (caso < 0) return;     // quieto: los servos mantienen la última pose

  uint32_t ahora = millis(), t = ahora - t_inicio;
  float ang[3], fase;
  if (caso == 99) {                       // escalón: 0,5 s en 0°, luego 60°, 1 s
    fase = 0;
    ang[0] = ang[2] = 0;
    ang[1] = (t >= 500) ? 60.0 : 0.0;
    if (t >= 1500) { caso = -1; Serial.println("# fin"); }
    digitalWrite(PIN_LED, t >= 500);      // LED encendido = escalón mandado
  } else {
    uint32_t T = PERIODO_MS[caso];        // zancada del prototipo (ms)
    uint8_t n = t / T;                    // número de ciclo
    if (n >= N_CICLOS) { caso = -1; Serial.println("# fin"); return; }
    if (n != ciclo_actual) {              // empieza un ciclo: marca para el video
      ciclo_actual = n;
      led = !led;
      digitalWrite(PIN_LED, led);
      Serial.println("#ciclo");
    }
    fase = (float)(t % T) / T;
    angulosEnFase(caso, fase, ang);
  }
  escribirAngulos(ang);
  for (int j = 0; j < 3; j++) pose[j] = ang[j];
  if (ahora - t_log >= PERIODO_LOG_MS) {
    t_log = ahora;
    registrar(t, fase, ang);
  }
}
