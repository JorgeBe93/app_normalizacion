"""
Demo — Normalización de Láminas H&E
Tesis de Maestría — Jorge Benítez
Universidad Comunera (UCOM) — Paraguay

Algoritmos implementados:
    - Reinhard (tiatoolbox)
    - Vahadane (wsi-normalizer)
    - ACD — Zheng et al. (2019) — eta=0.4, gamma=0.6
    - SCAN — Salvi et al. (2020)
"""

import io
import os
import html
import time
import zipfile
import tempfile
import numpy as np
import streamlit as st
from PIL import Image
from scipy.stats import rankdata
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Normalización H&E — UCOM",
    page_icon="🔬",
    layout="wide",
)

# ── Paleta UCOM ──────────────────────────────────────────────────────────────
LILA        = "#6247aa"
LILA_DARK   = "#4b3280"
LILA_LIGHT  = "#ede9fa"
VERDE       = "#2e8b57"
VERDE_DARK  = "#236b43"
BG          = "#ffffff"
BG2         = "#f5f4fb"
BORDER      = "#ddd8f0"
FG          = "#1a1a2e"
MUTED       = "#5a5a7a"
RED_WARN    = "#c0392b"
ORANGE      = "#e67e22"

# Lado mayor (px) de las vistas previas que se muestran en pantalla.
# Las descargas conservan siempre la resolución original.
PREVIEW_MAX = 768

# Cantidad de algoritmos destacados con estrella
N_DESTACADOS = 2


def md(contenido: str) -> None:
    """
    Renderiza HTML con st.markdown.

    Quita la sangría y las líneas vacías: si no, Markdown interpreta las
    líneas con 4+ espacios que siguen a una línea en blanco como un bloque
    de código y las muestra como texto literal (p. ej. '</span></div>').
    """
    limpio = "\n".join(l.strip() for l in contenido.splitlines() if l.strip())
    st.markdown(limpio, unsafe_allow_html=True)


# ── Estilos globales ─────────────────────────────────────────────────────────
md(f"""
<style>
    /* Fondo general blanco */
    .stApp, .main, section.main > div {{
        background-color: {BG} !important;
    }}
    header[data-testid="stHeader"] {{
        background-color: {BG} !important;
        border-bottom: 1px solid {BORDER} !important;
    }}

    /* Texto oscuro legible sobre fondo blanco */
    p, span, label, div, h1, h2, h3, h4, h5, h6,
    .stMarkdown, .stText {{
        color: {FG} !important;
    }}
    .stCaption, small {{
        color: {MUTED} !important;
        font-size: 0.84rem !important;
    }}
    hr {{
        border: none !important;
        border-top: 2px solid {LILA} !important;
        margin: 1.4rem 0 !important;
        opacity: 0.25 !important;
    }}

    /* File uploader */
    [data-testid="stFileUploader"] {{
        background: {LILA_LIGHT} !important;
        border: 2px dashed {LILA} !important;
        border-radius: 10px !important;
        padding: 10px !important;
    }}
    [data-testid="stFileUploader"] * {{
        color: {FG} !important;
    }}
    [data-testid="stFileUploader"] button {{
        background: {LILA} !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
    }}

    /* Botón primario — VERDE */
    .stButton > button[kind="primary"] {{
        background: {VERDE} !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.5rem !important;
        transition: background 0.2s !important;
        box-shadow: 0 2px 8px rgba(46,139,87,0.25) !important;
    }}
    .stButton > button[kind="primary"]:hover {{
        background: {VERDE_DARK} !important;
    }}

    /* Botón de descarga individual */
    .stDownloadButton > button {{
        width: 100% !important;
        background: {VERDE} !important;
        color: white !important;
        border: none !important;
        border-radius: 6px !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        transition: background 0.2s !important;
    }}
    .stDownloadButton > button:hover {{
        background: {VERDE_DARK} !important;
    }}

    /* Spinner */
    .stSpinner > div {{
        border-top-color: {LILA} !important;
    }}

    /* Alert */
    .stAlert {{
        background: {LILA_LIGHT} !important;
        border-left: 4px solid {LILA} !important;
        color: {FG} !important;
    }}

    /* Imagen */
    [data-testid="stImage"] img {{
        border-radius: 8px !important;
        border: 1px solid {BORDER} !important;
    }}

    /* Tabla */
    table {{
        background: #ffffff !important;
        border: 1px solid {BORDER} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
        width: 100% !important;
    }}
    thead tr th {{
        background: {LILA} !important;
        color: white !important;
        font-weight: 700 !important;
        padding: 10px 14px !important;
        font-size: 0.85rem !important;
    }}
    tbody tr td {{
        color: {FG} !important;
        padding: 8px 14px !important;
        border-bottom: 1px solid {BORDER} !important;
        font-size: 0.9rem !important;
    }}
    tbody tr:last-child td {{ border-bottom: none !important; }}
    tbody tr:nth-child(even) td {{ background: {LILA_LIGHT} !important; }}
</style>
""")


# ── Funciones de métricas ────────────────────────────────────────────────────
def mediana_lab(img: np.ndarray) -> np.ndarray:
    """Mediana del color en espacio CIELAB (se calcula una sola vez por imagen)."""
    lab = rgb2lab(img / 255.0)
    return np.median(lab.reshape(-1, 3), axis=0)

def delta_e_medianas(med1: np.ndarray, med2: np.ndarray) -> float:
    """ΔE CIEDE2000 entre dos colores medianos LAB."""
    return float(deltaE_ciede2000(med1.reshape(1, 1, 3), med2.reshape(1, 1, 3))[0, 0])

def a_gris(img: np.ndarray) -> np.ndarray:
    return np.mean(img, axis=2).astype(np.uint8)

def calcular_ssim(gris_fuente: np.ndarray, norm: np.ndarray) -> float:
    return float(structural_similarity(gris_fuente, a_gris(norm), data_range=255))

def elegir_destacados(metricas: dict, k: int = N_DESTACADOS):
    """
    Ranking multicriterio por suma de rangos (pesos iguales):
        - ΔE CIEDE2000    → menor es mejor
        - |1 − SSIM|      → más cercano a 1 es mejor
        - Tiempo          → menor es mejor
    Se ordena por la suma de rangos; los empates se desempatan por ΔE y luego
    por SSIM. Devuelve (puntajes por algoritmo, conjunto de los k mejores).
    """
    nombres = list(metricas)
    if not nombres:
        return {}, set()
    de = np.array([metricas[n]["delta_e"] for n in nombres])
    ss = np.array([abs(1.0 - metricas[n]["ssim"]) for n in nombres])
    tt = np.array([metricas[n]["tiempo"] for n in nombres])
    puntaje = rankdata(de) + rankdata(ss) + rankdata(tt)
    orden = sorted(range(len(nombres)), key=lambda i: (puntaje[i], de[i], ss[i]))
    puntajes = {nombres[i]: float(puntaje[i]) for i in range(len(nombres))}
    return puntajes, {nombres[i] for i in orden[:k]}


# ── Utilidades de imagen ─────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, max_entries=8)
def decodificar(datos: bytes) -> np.ndarray:
    """Decodifica un archivo subido a RGB uint8 (cacheado: no se repite en cada rerun)."""
    return np.array(Image.open(io.BytesIO(datos)).convert("RGB")).astype(np.uint8)

def vista_previa(img: np.ndarray) -> np.ndarray:
    """Reduce la imagen solo para mostrarla en pantalla (la descarga es full-res)."""
    h, w = img.shape[:2]
    escala = PREVIEW_MAX / max(h, w)
    if escala >= 1:
        return img
    return np.array(Image.fromarray(img).resize(
        (max(1, round(w * escala)), max(1, round(h * escala))), Image.LANCZOS
    ))

@st.cache_data(show_spinner=False, max_entries=8)
def vista_previa_subida(datos: bytes) -> np.ndarray:
    return vista_previa(decodificar(datos))

def img_a_bytes(img_array: np.ndarray) -> bytes:
    # compress_level=1: PNG sin pérdida, mucho más rápido de codificar
    buf = io.BytesIO()
    Image.fromarray(img_array).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()

def fmt_tiempo(segundos: float) -> str:
    if segundos < 60:
        return f"{segundos:.1f} seg"
    m = int(segundos // 60)
    s = segundos % 60
    return f"{m} min {s:.1f} seg"

def stripe(titulo: str) -> str:
    """Barra lila como encabezado de sección."""
    return f"""
    <div style="
        background: {LILA};
        color: white;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        padding: 7px 16px;
        border-radius: 6px 6px 0 0;
        margin-bottom: 0;
    ">{titulo}</div>
    """


# ── Carga de normalizadores (caché) ──────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def cargar_reinhard():
    from tiatoolbox.tools import stainnorm
    return stainnorm.get_normalizer("Reinhard")

@st.cache_resource(show_spinner=False)
def cargar_acd():
    from acd_zheng import StainNormalizerACD
    return StainNormalizerACD(eta=0.4, gamma=0.6)

@st.cache_resource(show_spinner=False)
def cargar_scan():
    from scan_salvi import StainNormalizerSCAN
    return StainNormalizerSCAN()


# ── Procesamiento ────────────────────────────────────────────────────────────
ALGORITMOS = ["Reinhard", "Vahadane", "ACD (Zheng)", "SCAN (Salvi)"]
REFS = {
    "Reinhard":    "tiatoolbox · transferencia LAB",
    "Vahadane":    "wsi-normalizer · factorización NMF",
    "ACD (Zheng)": "acd_zheng · η=0.4, γ=0.6 (tejido peniano)",
    "SCAN (Salvi)":"scan_salvi · KMeans + proyección",
}

def ejecutar_normalizacion(fuente_rgb: np.ndarray, target_rgb: np.ndarray) -> dict:
    """Ejecuta los 4 algoritmos y precalcula métricas, vistas previas y descargas."""
    resultados  = {}
    tiempos_alg = {}
    errores     = {}

    t_inicio_total = time.time()

    # Reinhard
    try:
        norm_r = cargar_reinhard()
        t0 = time.time()
        norm_r.fit(target_rgb)
        img_r = norm_r.transform(fuente_rgb.copy())
        tiempos_alg["Reinhard"] = time.time() - t0
        resultados["Reinhard"]  = np.clip(img_r, 0, 255).astype(np.uint8)
    except Exception as e:
        errores["Reinhard"] = str(e)

    # Vahadane
    try:
        from wsi_normalizer import imread as wsi_imread, VahadaneNormalizer
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta_f = os.path.join(tmpdir, "fuente.png")
            ruta_t = os.path.join(tmpdir, "target.png")
            Image.fromarray(fuente_rgb).save(ruta_f, compress_level=1)
            Image.fromarray(target_rgb).save(ruta_t, compress_level=1)
            norm_v = VahadaneNormalizer()
            t0 = time.time()
            norm_v.fit(wsi_imread(ruta_t))
            img_v = np.clip(norm_v.transform(wsi_imread(ruta_f)), 0, 255).astype(np.uint8)
            tiempos_alg["Vahadane"] = time.time() - t0
            resultados["Vahadane"]  = img_v
    except Exception as e:
        errores["Vahadane"] = str(e)

    # ACD (Zheng)
    try:
        norm_acd = cargar_acd()
        t0 = time.time()
        norm_acd.fit(target_rgb[np.newaxis, ...])
        raw = norm_acd.transform(fuente_rgb[np.newaxis, ...])
        img_acd = np.clip(raw[0], 0, 255).astype(np.uint8)
        tiempos_alg["ACD (Zheng)"] = time.time() - t0
        resultados["ACD (Zheng)"]  = img_acd
    except Exception as e:
        errores["ACD (Zheng)"] = str(e)

    # SCAN (Salvi)
    try:
        norm_scan = cargar_scan()
        t0 = time.time()
        norm_scan.fit(target_rgb)
        img_scan = norm_scan.transform(fuente_rgb.copy())
        tiempos_alg["SCAN (Salvi)"] = time.time() - t0
        resultados["SCAN (Salvi)"]  = img_scan
    except Exception as e:
        errores["SCAN (Salvi)"] = str(e)

    t_total = time.time() - t_inicio_total

    # ── Métricas: una sola vez por imagen ─────────────────────────────────────
    med_target  = mediana_lab(target_rgb)
    gris_fuente = a_gris(fuente_rgb)
    delta_e_baseline = delta_e_medianas(mediana_lab(fuente_rgb), med_target)

    metricas = {}
    for nombre, img in resultados.items():
        metricas[nombre] = {
            "delta_e": delta_e_medianas(mediana_lab(img), med_target),
            "ssim":    calcular_ssim(gris_fuente, img),
            "tiempo":  tiempos_alg.get(nombre, 0.0),
        }
    puntajes, destacados = elegir_destacados(metricas)

    # ── Vistas previas (reducidas) y archivos de descarga (full-res) ─────────
    previews = {n: vista_previa(img) for n, img in resultados.items()}
    archivos = {}
    for nombre, img in resultados.items():
        nombre_arch = (nombre.lower()
                       .replace(" ", "_")
                       .replace("(", "").replace(")", "")) + ".png"
        archivos[nombre] = (nombre_arch, img_a_bytes(img))

    buf_zip = io.BytesIO()
    # ZIP_STORED: los PNG ya están comprimidos, volver a comprimir solo cuesta tiempo
    with zipfile.ZipFile(buf_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("fuente_original.png", img_a_bytes(fuente_rgb))
        for nombre_arch, datos in archivos.values():
            zf.writestr(nombre_arch, datos)

    return {
        "t_total":          t_total,
        "errores":          errores,
        "metricas":         metricas,
        "puntajes":         puntajes,
        "destacados":       destacados,
        "delta_e_baseline": delta_e_baseline,
        "previews":         previews,
        "archivos":         archivos,
        "zip":              buf_zip.getvalue(),
    }


# ── Encabezado ───────────────────────────────────────────────────────────────
md(f"""
<div style="
    background: {LILA};
    border-radius: 10px;
    padding: 22px 28px;
    margin-bottom: 22px;
    display: flex;
    align-items: center;
    gap: 18px;
    box-shadow: 0 3px 14px rgba(98,71,170,0.18);
">
    <div style="
        background: white;
        border-radius: 50%;
        width: 50px; height: 50px;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0;
        font-size: 1.6rem;
    ">🔬</div>
    <div>
        <div style="color:white; font-size:1.45rem; font-weight:800; line-height:1.2;">
            Normalización de Tinciones H&amp;E
        </div>
        <div style="color:rgba(255,255,255,0.82); font-size:0.85rem; margin-top:3px;">
            Tesis de Maestría &nbsp;·&nbsp; Jorge Benítez &nbsp;·&nbsp;
            Universidad Comunera (UCOM) &nbsp;·&nbsp; Paraguay &nbsp;·&nbsp; 2026
        </div>
    </div>
</div>
""")

md(f"""
<div style="
    background: {LILA_DARK};
    color: rgba(255,255,255,0.88);
    font-size: 0.78rem;
    text-align: center;
    padding: 5px 20px;
    border-radius: 6px;
    margin-bottom: 24px;
    letter-spacing: 0.05em;
">
    Algoritmos: Reinhard &nbsp;·&nbsp; Vahadane &nbsp;·&nbsp; ACD Zheng (η=0.4, γ=0.6) &nbsp;·&nbsp; SCAN Salvi
</div>
""")


# ── Sección 1: Cargar imágenes ────────────────────────────────────────────────
md(stripe("① Cargar imágenes"))
md(f"""
<div style="background:{LILA_LIGHT}; border:1px solid {BORDER}; border-top:none;
            border-radius:0 0 8px 8px; padding:18px 18px 6px;">
</div>
""")

col_izq, col_der = st.columns(2)

with col_izq:
    md(f"<div style='color:{LILA_DARK}; font-weight:700; font-size:0.95rem; margin-bottom:4px;'>🔬 Patch fuente</div>")
    st.caption("Imagen a normalizar (parche de lámina H&E)")
    upload_fuente = st.file_uploader(
        "fuente", type=["png", "jpg", "tif", "tiff"],
        key="fuente", label_visibility="collapsed"
    )
    if upload_fuente:
        st.image(vista_previa_subida(upload_fuente.getvalue()),
                 caption="Patch fuente", width="stretch", output_format="JPEG")

with col_der:
    md(f"<div style='color:{LILA_DARK}; font-weight:700; font-size:0.95rem; margin-bottom:4px;'>🎯 Patch referencia (target)</div>")
    st.caption("Imagen hacia la cual se normalizará el color")
    upload_target = st.file_uploader(
        "target", type=["png", "jpg", "tif", "tiff"],
        key="target", label_visibility="collapsed"
    )
    if upload_target:
        st.image(vista_previa_subida(upload_target.getvalue()),
                 caption="Patch de referencia", width="stretch", output_format="JPEG")

md("<div style='height:12px'></div>")

# ── Botón normalizar ──────────────────────────────────────────────────────────
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    normalizar = st.button(
        "⚗️  Normalizar con los 4 algoritmos",
        width="stretch",
        type="primary",
    )

# Identificador del par de imágenes cargado: si cambia, los resultados previos
# dejan de mostrarse.
firma_actual = (
    (upload_fuente.file_id, upload_target.file_id)
    if upload_fuente and upload_target else None
)

if normalizar:
    if firma_actual is None:
        st.warning("⚠️  Cargá el patch fuente y el patch de referencia antes de normalizar.")
        st.stop()

    fuente_rgb = decodificar(upload_fuente.getvalue())
    target_rgb = decodificar(upload_target.getvalue())

    with st.spinner("⏳  Ejecutando algoritmos de normalización… por favor esperá"):
        st.session_state["resultado"] = ejecutar_normalizacion(fuente_rgb, target_rgb)
        st.session_state["firma"]     = firma_actual

# Los resultados se guardan en session_state: así se mantienen en pantalla
# cuando Streamlit vuelve a ejecutar el script (p. ej. al descargar).
res = st.session_state.get("resultado")
if res is not None and st.session_state.get("firma") == firma_actual:

    errores    = res["errores"]
    metricas   = res["metricas"]
    destacados = res["destacados"]
    delta_e_baseline = res["delta_e_baseline"]

    # ── Banner: tiempo total ───────────────────────────────────────────────────
    aviso_errores = (f"&nbsp;·&nbsp; ⚠ {len(errores)} con error" if errores else "")
    md(f"""
    <div style="
        background: #edf7f0;
        border: 1.5px solid #66bb8a;
        border-radius: 8px;
        padding: 12px 20px;
        margin: 16px 0;
        display: flex;
        align-items: center;
        gap: 12px;
    ">
        <span style="font-size:1.4rem;">✅</span>
        <div>
            <span style="color:#1a5c35; font-weight:700; font-size:0.97rem;">
                Normalización completada
            </span>
            <span style="color:#2e7d50; font-size:0.88rem; margin-left:10px;">
                Tiempo total: <strong>{fmt_tiempo(res["t_total"])}</strong>
                &nbsp;·&nbsp; {len(metricas)} algoritmos ejecutados con éxito
                {aviso_errores}
            </span>
        </div>
    </div>
    """)

    # ── Sección 2: Resultados ─────────────────────────────────────────────────
    md("<div style='height:6px'></div>")
    md(stripe("② Imágenes normalizadas"))
    md(f"""
    <div style="background:{BG2}; border:1px solid {BORDER}; border-top:none;
                border-radius:0 0 8px 8px; padding:10px 14px 4px;">
        <span style="color:{MUTED}; font-size:0.8rem;">
            ΔE CIEDE2000 baseline (sin normalizar): <strong style="color:{FG};">{delta_e_baseline:.4f}</strong>
            &nbsp;— diferencia de color fuente vs referencia antes de procesar
            &nbsp;·&nbsp; ⭐ = {N_DESTACADOS} mejores según menor ΔE, SSIM más cercano a 1 y menor tiempo
        </span>
    </div>
    """)

    md("<div style='height:12px'></div>")

    cols = st.columns(4)
    for col, nombre in zip(cols, ALGORITMOS):
        with col:
            destacado = nombre in destacados
            header_bg = LILA_DARK if destacado else LILA
            star = " ⭐" if destacado else ""

            # Header de tarjeta
            md(f"""
            <div style="
                background: {header_bg};
                border-radius: 8px 8px 0 0;
                padding: 8px 12px;
                text-align: center;
            ">
                <div style="color:white; font-weight:700; font-size:0.9rem;">{nombre}{star}</div>
                <div style="color:rgba(255,255,255,0.72); font-size:0.68rem;">{REFS[nombre]}</div>
            </div>
            """)

            if nombre in errores:
                md(f"""
                <div style="background:#fff0f0; border:1px solid #f8c8c8;
                            border-radius:0 0 8px 8px; padding:12px;
                            text-align:center; color:{RED_WARN}; font-size:0.8rem;">
                    ⚠ Error:<br>{html.escape(errores[nombre])}
                </div>
                """)
                continue

            m        = metricas[nombre]
            delta_e  = m["delta_e"]
            ssim_val = m["ssim"]

            # Imagen normalizada (vista previa reducida → carga rápida)
            st.image(res["previews"][nombre], width="stretch", output_format="JPEG")

            # Colores de métricas
            mejora_de   = delta_e < delta_e_baseline
            color_de    = VERDE  if mejora_de else RED_WARN
            icono_de    = "↓" if mejora_de else "↑"
            color_ssim  = VERDE if ssim_val >= 0.90 else (ORANGE if ssim_val >= 0.75 else RED_WARN)

            # Card de métricas
            md(f"""
            <div style="
                background: white;
                border: 1px solid {BORDER};
                border-radius: 0 0 8px 8px;
                padding: 10px;
                margin-top: -4px;
            ">
                <div style="display:flex; gap:4px; margin-bottom:8px;">
                    <div style="flex:1; background:{LILA_LIGHT}; border-radius:6px;
                                padding:8px 6px; text-align:center;">
                        <div style="color:{MUTED}; font-size:0.65rem; font-weight:700;
                                    text-transform:uppercase; letter-spacing:.04em;">
                            ΔE CIEDE2000
                        </div>
                        <div style="color:{color_de}; font-size:1.1rem; font-weight:700;
                                    font-variant-numeric:tabular-nums;">
                            {icono_de} {delta_e:.4f}
                        </div>
                        <div style="color:{MUTED}; font-size:0.63rem;">↓ menor es mejor</div>
                    </div>
                    <div style="flex:1; background:{LILA_LIGHT}; border-radius:6px;
                                padding:8px 6px; text-align:center;">
                        <div style="color:{MUTED}; font-size:0.65rem; font-weight:700;
                                    text-transform:uppercase; letter-spacing:.04em;">
                            SSIM
                        </div>
                        <div style="color:{color_ssim}; font-size:1.1rem; font-weight:700;
                                    font-variant-numeric:tabular-nums;">
                            {ssim_val:.4f}
                        </div>
                        <div style="color:{MUTED}; font-size:0.63rem;">↑ mayor es mejor</div>
                    </div>
                </div>
                <div style="text-align:center; color:{VERDE}; font-size:0.72rem; font-weight:600;">
                    ⏱ {fmt_tiempo(m["tiempo"])}
                </div>
            </div>
            """)

            # Botón descarga individual (full-res, sin volver a ejecutar el script)
            nombre_arch, bytes_img = res["archivos"][nombre]
            st.download_button(
                label="⬇ Descargar imagen",
                data=bytes_img,
                file_name=f"normalizado_{nombre_arch}",
                mime="image/png",
                key=f"dl_{nombre}",
                width="stretch",
                on_click="ignore",
            )

    md("<div style='height:16px'></div>")

    # ── Sección 3: Tabla comparativa ─────────────────────────────────────────
    md(stripe("③ Tabla comparativa de métricas"))
    md(f"""
    <div style="background:white; border:1px solid {BORDER}; border-top:none;
                border-radius:0 0 8px 8px; padding:4px 0;">
    </div>
    """)

    filas = [{"Algoritmo": "Baseline (sin normalizar)",
              "ΔE CIEDE2000": f"{delta_e_baseline:.4f}",
              "SSIM": "—", "Tiempo": "—", "Puntaje": "—"}]
    for nombre in ALGORITMOS:
        if nombre in metricas:
            m = metricas[nombre]
            filas.append({
                "Algoritmo":    nombre + (" ⭐" if nombre in destacados else ""),
                "ΔE CIEDE2000": f"{m['delta_e']:.4f}",
                "SSIM":         f"{m['ssim']:.4f}",
                "Tiempo":       fmt_tiempo(m["tiempo"]),
                "Puntaje":      f"{res['puntajes'][nombre]:g}",
            })
        else:
            filas.append({"Algoritmo": nombre, "ΔE CIEDE2000": "ERROR",
                          "SSIM": "ERROR", "Tiempo": "—", "Puntaje": "—"})
    st.table(filas)
    st.caption(
        "Puntaje = suma de rangos en ΔE (menor), |1 − SSIM| (menor) y tiempo (menor); "
        "cuanto más bajo, mejor. Empates: se prioriza menor ΔE y luego SSIM. "
        f"Los {N_DESTACADOS} de menor puntaje llevan ⭐."
    )

    # ── ZIP ───────────────────────────────────────────────────────────────────
    _, zip_col, _ = st.columns([1, 2, 1])
    with zip_col:
        st.download_button(
            label="📦 Descargar todas las imágenes (.zip)",
            data=res["zip"],
            file_name="normalizadas_HE.zip",
            mime="application/zip",
            width="stretch",
            on_click="ignore",
        )

# ── Pie de página ─────────────────────────────────────────────────────────────
md("<div style='height:24px'></div>")
md(f"""
<div style="
    border-top: 1px solid {BORDER};
    padding-top: 12px;
    text-align: center;
    color: {MUTED};
    font-size: 0.75rem;
">
    🔬 Tesis de Maestría · Jorge Benítez · Universidad Comunera (UCOM) · Paraguay · 2026<br>
    Algoritmos: Reinhard &nbsp;·&nbsp; Vahadane &nbsp;·&nbsp;
    ACD (Zheng et al. 2019) &nbsp;·&nbsp; SCAN (Salvi et al. 2020)
</div>
""")
