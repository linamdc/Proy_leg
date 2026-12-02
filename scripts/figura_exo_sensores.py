"""
Figura del exoesqueleto y de dónde van sus sensores, renderizada con MuJoCo
sobre el modelo del niño de 6 años (el mismo de las simulaciones).

  a) vista lateral de la pierna derecha: piezas del exo y sensores;
  b) vista frontal en 3/4: las dos piernas;
  c) planta del pie derecho vista desde abajo: los 4 FSR de la plantilla.

Los sensores se dibujan más grandes y con colores propios para que se vean
(solo en la imagen; el modelo no cambia). El encoder va DENTRO del motor, en
su eje: se señala el centro del motor.

Copiar y pegar en la terminal, desde la carpeta del repo (Proy_leg):
  python scripts/figura_exo_sensores.py
Sale resultados/fig_exo_sensores.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

import marcha_6y as m6

RESULTADOS = Path(__file__).resolve().parents[1] / "resultados"
LADO = "r"
TAM = 1300                 # px, imágenes cuadradas
ESCALA_SENSOR = 1.4        # los sensores se ven más grandes (solo en la imagen)
C_IMU, C_FSR, C_ENC = "#1a9e5c", "#eb6834", "#d4a017"
TINTA, SUAVE = "#3d3d3a", "#73726c"


def color(hexa, alfa=1.0):
    h = hexa.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [alfa]


def preparar():
    model, data = m6.cargar_modelo(True)
    mujoco.mj_resetDataKeyframe(model, data, 0)       # de pie, piernas extendidas
    mujoco.mj_forward(model, data)
    model.vis.global_.offwidth = model.vis.global_.offheight = TAM
    # solo los sensores (sin los puntos de vía de los músculos), más grandes y con color
    for i in range(model.nsite):
        n = model.site(i).name
        if n.startswith("imu_"):
            model.site_rgba[i] = color(C_IMU)
        elif n.startswith("fsr_"):
            model.site_rgba[i] = color(C_FSR)
        else:
            model.site_rgba[i] = [0, 0, 0, 0]
            continue
        model.site_size[i] *= ESCALA_SENSOR
    return model, data


def camara(lookat, distancia, azimut, elevacion):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distancia, azimut, elevacion
    return cam


def proyectar(model, cam, punto):
    """Píxel (u, v) de un punto del mundo en la imagen de la cámara libre."""
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    adelante = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * adelante
    derecha = np.cross(adelante, [0, 0, 1.0])
    derecha /= np.linalg.norm(derecha)
    arriba = np.cross(derecha, adelante)
    p = np.asarray(punto) - pos
    f = (TAM / 2) / np.tan(np.radians(model.vis.global_.fovy) / 2)
    z = p @ adelante
    return TAM / 2 + f * (p @ derecha) / z, TAM / 2 - f * (p @ arriba) / z


def render(model, data, cam):
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]           # el grupo 3 (piezas con masa, simples) no se ve
    opt.sitegroup[:] = [0, 1, 0, 0, 0, 0]
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0    # sin músculos, para ver el exo
    with mujoco.Renderer(model, TAM, TAM) as r:
        r.update_scene(data, camera=cam, scene_option=opt)
        return r.render()


def etiquetar(ax, model, cam, etiquetas):
    """etiquetas: (texto, punto 3D, (dx, dy) del texto en píxeles, color)."""
    for texto, punto, (dx, dy), col in etiquetas:
        u, v = proyectar(model, cam, punto)
        ax.annotate(texto, xy=(u, v), xytext=(u + dx, v + dy), fontsize=9.5, color=col, ha="center", va="center",
                    fontweight="bold" if col != TINTA else "normal",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1.2, alpha=0.95),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=0, shrinkB=2))


def main():
    model, data = preparar()
    s = lambda n: data.site_xpos[model.site(n).id].copy()
    g = lambda n: data.geom_xpos[model.geom(n).id].copy()
    L = LADO

    fig = plt.figure(figsize=(19, 10))
    eje_a = fig.add_axes([0.0, 0.03, 0.36, 0.87])
    eje_b = fig.add_axes([0.35, 0.03, 0.31, 0.87])
    eje_c = fig.add_axes([0.68, 0.43, 0.30, 0.45])
    eje_t = fig.add_axes([0.67, 0.02, 0.33, 0.36])
    for ax in (eje_a, eje_b):
        ax.axis("off")

    # a) lateral derecha
    cam = camara([0.02, -0.08, 0.30], 0.95, 90.0, -4.0)
    eje_a.imshow(render(model, data, cam))
    etiquetar(eje_a, model, cam, [
        ("Motor AK60-6\n(coaxial con la rodilla)", g(f"exo_muslo_{L}_anillo"), (-330, 40), TINTA),
        ("ENCODER 14 bits\n(dentro del motor, en el eje)", g(f"exo_muslo_{L}_eje"), (330, -40), C_ENC),
        ("IMU muslo", s(f"imu_muslo_{L}"), (300, -60), C_IMU),
        ("IMU pierna", s(f"imu_pierna_{L}"), (300, 30), C_IMU),
        ("Concha del muslo\ny correas", g(f"exo_muslo_{L}_concha"), (-290, -190), TINTA),
        ("Barra lateral", g(f"exo_muslo_{L}_barra_lat") + [0, 0, 0.06], (-310, 10), TINTA),
        ("Rodillera", g(f"exo_muslo_{L}_rodillera"), (300, 110), TINTA),
        ("Concha de la pierna", g(f"exo_pierna_{L}_concha"), (-320, 60), TINTA),
        ("Articulación del\ntobillo (libre)", g(f"exo_pierna_{L}_tobillo_lat"), (-300, 70), TINTA),
        ("FSR de la plantilla\n(talón, antepié, dedos)", s(f"fsr_antepie_a_{L}"), (260, 60), C_FSR),
    ])
    eje_a.set_title("a) Vista lateral, pierna derecha", loc="left", color=TINTA, fontsize=12)

    # b) frontal 3/4
    cam = camara([0.03, 0.0, 0.30], 1.25, 145.0, -8.0)
    eje_b.imshow(render(model, data, cam))
    etiquetar(eje_b, model, cam, [
        ("IMU muslo", s(f"imu_muslo_{L}"), (-200, -80), C_IMU),
        ("IMU pierna", s(f"imu_pierna_{L}"), (-200, 40), C_IMU),
        ("Motor + encoder", g(f"exo_muslo_{L}_anillo"), (-220, -10), C_ENC),
        ("Rodillera", g("exo_muslo_l_rodillera"), (200, -60), TINTA),
        ("Exo en las\ndos piernas", g("exo_muslo_l_motor") + [0, 0, 0.10], (190, -180), TINTA),
    ])
    eje_b.set_title("b) Vista frontal (3/4)", loc="left", color=TINTA, fontsize=12)

    # c) planta del pie derecho, vista desde abajo (x adelante hacia arriba)
    for nombre in (f"calcn_{L}", f"toes_{L}"):
        for i in range(model.ngeom):
            if model.geom_bodyid[i] != model.body(nombre).id or model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = model.geom_dataid[i]
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            v = data.geom_xpos[i] + model.mesh_vert[a:a + n] @ data.geom_xmat[i].reshape(3, 3).T
            eje_c.scatter(v[:, 1], v[:, 0], s=2, color="#c9c7bd", zorder=1)
    # En el pie derecho lo lateral es -y: antepie_a (y más negativo) es el lateral.
    # Vista desde abajo (la planta mirando a la cámara, punta arriba): el eje
    # horizontal es y del mundo, así que lateral queda a la izquierda.
    centro = s(f"fsr_talon_{L}")[1]
    for n_, texto in (("talon", "talón"), ("antepie_a", "antepié lateral\n(5.º metatarsiano)"),
                      ("antepie_b", "antepié medial\n(1.er metatarsiano)"), ("dedos", "dedos")):
        p = s(f"fsr_{n_}_{L}")
        eje_c.scatter(p[1], p[0], s=260, marker="s", color=C_FSR, edgecolor=TINTA, zorder=3)
        dx = 0.06 if p[1] > centro else -0.06
        eje_c.annotate(texto, (p[1], p[0]), xytext=(p[1] + dx, p[0]), ha="center", va="center", fontsize=9,
                       color=C_FSR, fontweight="bold", arrowprops=dict(arrowstyle="-", color=C_FSR))
    eje_c.set_aspect("equal")
    eje_c.set_xlim(centro - 0.12, centro + 0.12)
    eje_c.set_xticks([]), eje_c.set_yticks([])
    for lado in eje_c.spines.values():
        lado.set_visible(False)
    eje_c.text(0.5, -0.04, "lateral ←      → medial        (punta del pie hacia arriba)", transform=eje_c.transAxes,
               ha="center", fontsize=8.5, color=SUAVE)
    eje_c.set_title("c) Plantilla del pie derecho, vista desde abajo:\n4 FSR en los puntos de apoyo", loc="left",
                    color=TINTA, fontsize=12)

    # tabla resumen
    eje_t.axis("off")
    filas = [("Sensor\n(por pierna)", "Dónde", "Para qué"),
             ("4 FSR", "plantilla: talón, antepié\nmedial y lateral, dedos", "contacto inicial y despegue\n(> 10 % / < 5 % del peso)"),
             ("1 encoder 14 bits", "dentro del motor,\neje de la rodilla", "ángulo y velocidad: osc. tardía\ny seguridad (< 5° sin torque)"),
             ("2 IMU", "conchas de muslo y pierna,\ncara anterolateral", "respaldo, postura diaria,\ncaídas (no en el control)"),
             ("corriente\ndel motor", "driver del motor", "torque entregado,\nlímite ±6 N·m")]
    colores = [TINTA, C_FSR, C_ENC, C_IMU, SUAVE]
    for k, (fila, col) in enumerate(zip(filas, colores)):
        y = 1 - k * 0.2
        for x, texto in zip((0.0, 0.22, 0.58), fila):
            eje_t.text(x, y, texto, fontsize=8.6 if k else 9.2, color=col, va="top",
                       fontweight="bold" if (k == 0 or x == 0.0) else "normal")

    fig.suptitle("Exoesqueleto de rodilla y ubicación de los sensores (modelo MuJoCo del niño de 6 años). "
                 "Todos van sobre la piel o en el dispositivo, ninguno dentro del cuerpo",
                 x=0.01, ha="left", color=TINTA, fontsize=13)
    RESULTADOS.mkdir(exist_ok=True)
    fig.savefig(RESULTADOS / "fig_exo_sensores.png", dpi=130, facecolor="white")
    print(f"Figura guardada en {RESULTADOS / 'fig_exo_sensores.png'}")


if __name__ == "__main__":
    main()
