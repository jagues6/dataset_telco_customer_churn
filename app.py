"""
Simulador de fuga de clientes (churn) — ACA 1, Aprendizaje Automático, CUN.

La app NO entrena. Carga los modelos que el notebook dejó en `modelos/`
y el `esquema.json` que describe el formulario.

Contrato con el notebook
------------------------
  modelos/*.joblib   Pipelines completos (preprocesamiento + modelo)
  esquema.json       Campos del formulario, etiquetas y columnas derivadas
  metricas.json      (opcional, lo genera el paso 4) métricas en test
  logo_cun.png       Logo institucional para el encabezado
"""

import base64
import json
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
CARPETA_MODELOS = BASE / "modelos"
RUTA_ESQUEMA = BASE / "esquema.json"
RUTA_METRICAS = BASE / "metricas.json"
RUTA_LOGO = BASE / "logo_cun.png"

st.set_page_config(page_title="Predicción de fuga de clientes",
                   page_icon="📊", layout="wide")

# ------------------------------------------------------------------ marca
# Colores oficiales de la CUN, muestreados del logo institucional.
VERDE = "#047835"    # verde oscuro: textos de acento y botones
LIMA = "#7fbc03"     # verde lima: resaltados y estados activos
MAGENTA = "#e62782"  # acento de la identidad: riesgo y errores
TINTA = "#191919"
TINTA_2 = "#5f5f5f"
BORDE = "#e4e8dc"
SUPERFICIE = "#fbfcf8"

ESTILOS = f"""
<style>
/* La letra base sube de 12 a 14 pt. Streamlit mide en rem, así que mover la
   raíz escala títulos, tablas y controles a la vez y conserva proporciones. */
html {{ font-size: 18.7px; }}

.stApp {{ background: #ffffff; }}
[data-testid="stSidebar"] {{ display: none; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px; }}

/* Columnas a la misma altura. Streamlit intercala varios contenedores entre
   la columna y el contenido, y ninguno hereda altura: hay que estirarlos uno
   por uno hasta llegar al panel. */
[data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
[data-testid="stColumn"] {{ display: flex; flex-direction: column; }}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ height: 100%; }}
[data-testid="stElementContainer"]:has(.panel),
[data-testid="stMarkdown"]:has(.panel),
[data-testid="stMarkdown"]:has(.panel) > div,
[data-testid="stMarkdownContainer"]:has(.panel) {{
    flex: 1 1 auto; display: flex; flex-direction: column;
    align-items: stretch; min-height: 0;
}}

/* Bloques del formulario */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {SUPERFICIE}; border-color: {BORDE} !important;
    border-radius: 17px; padding: 2px 6px;
}}

h1, h2, h3 {{ color: {TINTA}; letter-spacing: -.015em; }}

/* Encabezado propio */
.cab {{ display:flex; align-items:center; gap:14px; margin-bottom:6px; }}
.cab img {{ height:46px; width:auto; display:block; }}
.cab .tt {{ font-size:1.18rem; font-weight:750; line-height:1.15; color:{TINTA}; }}
.cab .ss {{ font-size:.63rem; color:{TINTA_2}; margin-top:3px; }}

/* Bloque de grupo */
.gh {{ display:flex; align-items:center; gap:10px; margin:2px 0 10px; }}
.gn {{ width:26px; height:26px; border-radius:8px; background:{LIMA}; color:{TINTA};
      display:inline-flex; align-items:center; justify-content:center;
      font-size:.62rem; font-weight:800; flex:none; }}
.gt {{ font-size:.82rem; font-weight:720; color:{TINTA}; }}

/* Panel de resultado */
.panel {{ background:{SUPERFICIE}; border:1px solid {BORDE}; border-radius:17px;
         padding:22px; height:100%; display:flex; flex-direction:column; }}
.panel .rot {{ font-size:.54rem; text-transform:uppercase; letter-spacing:.1em;
              color:{TINTA_2}; font-weight:750; margin-bottom:12px; }}
.cifra {{ text-align:center; padding:22px 0 16px; }}
.cifra .n {{ font-size:3.1rem; font-weight:800; line-height:1; letter-spacing:-.035em; }}
.cifra .n small {{ font-size:1.3rem; font-weight:700; }}
.chip {{ display:inline-flex; align-items:center; gap:7px; border-radius:999px;
        padding:7px 18px; font-size:.72rem; font-weight:720; margin-top:12px; color:#fff; }}

.pista {{ height:13px; border-radius:999px; background:#eceee6; position:relative;
         border:1px solid #dfe3d6; margin-top:22px; }}
.lleno {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; }}
.marcau {{ position:absolute; top:-6px; bottom:-6px; width:2.5px; background:{TINTA};
          border-radius:2px; }}
.eti {{ display:flex; justify-content:space-between; font-size:.56rem; color:{TINTA_2};
       margin-top:8px; }}
.eti b {{ color:{TINTA}; }}

.nota {{ font-size:.62rem; color:#4f4f4f; line-height:1.45; margin-top:20px;
        background:#f1f7ea; border-radius:11px; padding:11px 13px;
        border-left:3px solid {LIMA}; }}
.fac {{ display:flex; align-items:center; gap:9px; margin-bottom:7px; font-size:.64rem; }}
.fac .b {{ width:7px; height:7px; border-radius:50%; flex:none; }}
.fac .t {{ flex:1; color:#2e2e2e; }}
.fac .v {{ font-weight:700; font-size:.6rem; }}
.accion {{ margin-top:20px; background:#fff; border:1px solid {BORDE}; border-radius:12px;
          padding:13px 15px; border-left:3px solid {LIMA}; }}
.accion .r {{ font-size:.54rem; text-transform:uppercase; letter-spacing:.09em;
             color:{VERDE}; font-weight:800; margin-bottom:5px; }}
.accion .x {{ font-size:.64rem; line-height:1.45; color:#2e2e2e; }}
.ctx {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:18px; }}
.ctx > div {{ background:#fff; border:1px solid {BORDE}; border-radius:11px;
             padding:10px 12px; text-align:center; }}
.ctx .l {{ font-size:.5rem; text-transform:uppercase; letter-spacing:.07em;
          color:{TINTA_2}; font-weight:750; }}
.ctx .v {{ font-size:1.05rem; font-weight:800; margin-top:3px; letter-spacing:-.02em; }}
.relleno {{ flex:1; }}

/* Tarjetas de la comparación */
.k {{ background:{SUPERFICIE}; border:1px solid {BORDE}; border-radius:16px; padding:17px 19px;
     height:100%; }}
.k.win {{ border-color:{LIMA}; border-width:2px; }}
.k .top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:13px; }}
.k .nom {{ font-size:.78rem; font-weight:720; color:{TINTA}; }}
.k .tag {{ background:{LIMA}; color:{TINTA}; font-size:.5rem; font-weight:800;
          padding:3px 9px; border-radius:999px; letter-spacing:.06em; }}
.k .um {{ font-size:.52rem; color:{TINTA_2}; font-weight:700; letter-spacing:.07em; }}
.k .fila {{ display:grid; grid-template-columns:repeat(4,1fr); gap:9px; }}
.k .l {{ font-size:.5rem; color:{TINTA_2}; text-transform:uppercase;
        letter-spacing:.07em; font-weight:700; }}
.k .v {{ font-size:1.05rem; font-weight:780; margin-top:3px; letter-spacing:-.02em; color:{TINTA}; }}
.k .v.alto {{ color:{VERDE}; }}

/* Matriz de confusión */
.rej {{ display:grid; grid-template-columns:auto 1fr 1fr; gap:7px; }}
.enc {{ font-size:.52rem; font-weight:750; text-align:center; color:{TINTA_2};
       padding-bottom:3px; line-height:1.25; }}
.lado {{ font-size:.52rem; font-weight:750; color:{TINTA_2}; display:flex;
        align-items:center; justify-content:flex-end; padding-right:6px;
        text-align:right; line-height:1.25; }}
.cel {{ border-radius:12px; padding:13px 8px; text-align:center; min-height:96px;
       display:flex; flex-direction:column; justify-content:center; color:#fff; }}
.cel .n {{ font-size:1.45rem; font-weight:800; line-height:1; }}
.cel .sg {{ font-size:.54rem; font-weight:800; letter-spacing:.08em; margin-top:4px; }}
.cel .tx {{ font-size:.5rem; line-height:1.2; margin-top:2px; opacity:.88; }}
.pie {{ font-size:.6rem; color:{TINTA_2}; margin-top:10px; }}
.pie b {{ color:{TINTA}; }}

/* Pasos de "cómo funciona" */
.paso {{ background:{SUPERFICIE}; border:1px solid {BORDE}; border-radius:15px;
        padding:16px 18px; height:100%; }}
.paso .k {{ font-size:.54rem; font-weight:800; color:{VERDE}; letter-spacing:.09em;
           background:none; border:none; padding:0; }}
.paso .h {{ font-size:.78rem; font-weight:730; margin:5px 0 6px; color:{TINTA}; }}
.paso .d {{ font-size:.62rem; color:#4a4a4a; line-height:1.45; }}

/* Botón primario en verde institucional */
.stButton > button[kind="primary"], .stDownloadButton > button {{
    background:{VERDE}; border-color:{VERDE};
}}
</style>
"""
st.markdown(ESTILOS, unsafe_allow_html=True)


NOMBRES_MODELO = {
    "regresion_logistica": "Regresión logística",
    "bosque_aleatorio": "Bosque aleatorio",
    "red_neuronal_mlp": "Red neuronal (MLP)",
}


# --------------------------------------------------------------- carga
@st.cache_resource
def cargar_modelos():
    """Carga todos los .joblib de la carpeta modelos/."""
    modelos = {}
    if not CARPETA_MODELOS.exists():
        return modelos
    for ruta in sorted(CARPETA_MODELOS.glob("*.joblib")):
        # El nombre de archivo no lleva tildes ni paréntesis. Se traduce al
        # nombre que usa el notebook, que es el mismo de metricas.json.
        nombre = NOMBRES_MODELO.get(
            ruta.stem, ruta.stem.replace("_", " ").capitalize())
        try:
            modelos[nombre] = joblib.load(ruta)
        except Exception as e:
            st.warning(f"No se pudo cargar {ruta.name}: {e}")
    return modelos


@st.cache_data
def cargar_json(ruta):
    if not Path(ruta).exists():
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def logo_en_base64():
    """
    El logo va incrustado para que el encabezado sea un solo bloque HTML.
    Se busca en la raíz y también en assets/, para que funcione sin importar
    dónde haya quedado el archivo en el repositorio.
    """
    for ruta in (RUTA_LOGO, BASE / "assets" / "logo_cun.png"):
        if ruta.exists():
            return base64.b64encode(ruta.read_bytes()).decode()
    return None


# ------------------------------------------------- variables derivadas
SERVICIOS_OPCIONALES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def derivar_variables(d: pd.DataFrame) -> pd.DataFrame:
    """
    Recalcula las 4 variables creadas en la sección 2.5 del notebook.

    El modelo espera 23 columnas, pero el formulario solo puede pedir las 19
    originales: nadie va a teclear `perfil_riesgo_alto` a mano. Este código es
    el mismo de la sección 2.5 y debe mantenerse sincronizado con ella.
    """
    d = d.copy()

    d["grupo_antiguedad"] = pd.cut(
        d["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 meses", "13-24 meses", "25-48 meses", "49-72 meses"],
    ).astype(str)

    d["servicios_adicionales"] = (d[SERVICIOS_OPCIONALES] == "Yes").sum(axis=1)

    d["perfil_riesgo_alto"] = (
        (d["Contract"] == "Month-to-month")
        & (d["PaymentMethod"] == "Electronic check")
    ).astype(int)

    promedio = np.where(
        d["tenure"] > 0,
        d["TotalCharges"] / d["tenure"].replace(0, np.nan),
        d["MonthlyCharges"],
    )
    d["variacion_precio"] = (d["MonthlyCharges"] - promedio).round(2)

    return d


# ------------------------------------------------------------ formulario
def dibujar_campo(nombre, campo):
    """Dibuja un control de entrada según el tipo declarado en el esquema."""
    etiqueta = campo.get("etiqueta", nombre)
    tipo = campo.get("tipo", "categoria")
    equivalencias = campo.get("equivalencias", {})

    if tipo == "entero":
        return st.number_input(
            etiqueta,
            min_value=int(campo["minimo"]), max_value=int(campo["maximo"]),
            value=int(campo["defecto"]), step=1, key=nombre,
        )

    if tipo == "decimal":
        return st.number_input(
            etiqueta,
            min_value=float(campo["minimo"]), max_value=float(campo["maximo"]),
            value=float(campo["defecto"]), step=0.05, format="%.2f", key=nombre,
        )

    if tipo == "binaria_numerica":
        elegido = st.radio(
            etiqueta, options=[0, 1],
            format_func=lambda v: equivalencias.get(str(v), str(v)),
            horizontal=True, key=nombre,
        )
        return int(elegido)

    # categoría: se muestra el texto en español, se envía el valor del archivo
    opciones = campo["opciones"]
    defecto = campo.get("defecto", opciones[0])
    return st.selectbox(
        etiqueta, options=opciones,
        index=opciones.index(defecto) if defecto in opciones else 0,
        format_func=lambda v: equivalencias.get(v, v),
        key=nombre,
    )


# Los 19 campos se reparten en tres bloques con sentido comercial, en vez de
# una rejilla plana: es el orden en que un asesor piensa al revisar una cuenta.
GRUPOS = [
    ("Quién es el cliente",
     ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure"]),
    ("Qué tiene contratado",
     ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
      "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
      "StreamingMovies"]),
    ("Cómo paga",
     ["Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
      "TotalCharges"]),
]


def construir_formulario(esquema):
    """Dibuja los tres bloques y devuelve un DataFrame de una fila."""
    campos = esquema["campos"]
    valores = {}
    asignados = set()

    for i, (titulo, nombres) in enumerate(GRUPOS, start=1):
        presentes = [n for n in nombres if n in campos]
        if not presentes:
            continue
        asignados.update(presentes)
        with st.container(border=True):
            st.markdown(
                f'<div class="gh"><span class="gn">{i}</span>'
                f'<span class="gt">{titulo}</span></div>',
                unsafe_allow_html=True,
            )
            columnas = st.columns(3)
            for j, nombre in enumerate(presentes):
                with columnas[j % 3]:
                    valores[nombre] = dibujar_campo(nombre, campos[nombre])

    # Red de seguridad: si el esquema trae un campo que no está en GRUPOS,
    # se dibuja igual en un bloque final en vez de perderse en silencio.
    sobrantes = [n for n in campos if n not in asignados]
    if sobrantes:
        with st.container(border=True):
            st.markdown('<div class="gh"><span class="gn">+</span>'
                        '<span class="gt">Otros datos</span></div>',
                        unsafe_allow_html=True)
            columnas = st.columns(3)
            for j, nombre in enumerate(sobrantes):
                with columnas[j % 3]:
                    valores[nombre] = dibujar_campo(nombre, campos[nombre])

    return pd.DataFrame([valores])


# --------------------------------------------------------------- apoyos
def normalizar(texto):
    """Minúsculas, sin tildes y sin signos: los nombres de archivo no llevan tildes."""
    sin_tildes = unicodedata.normalize("NFKD", str(texto))
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    return "".join(c for c in sin_tildes.lower() if c.isalnum())


def umbral_del_modelo(nombre, metricas):
    """Umbral ajustado en el paso 4 del notebook; 0,50 si no hay métricas."""
    if not metricas:
        return 0.50
    objetivo = normalizar(nombre)
    for clave, datos in metricas.items():
        if normalizar(clave) == objetivo or normalizar(clave) in objetivo \
           or objetivo in normalizar(clave):
            return float(datos.get("Umbral", 0.50))
    return 0.50


def coma(x, dec=2):
    """Formato decimal en español."""
    return f"{x:.{dec}f}".replace(".", ",")


def etiqueta_legible(nombre_crudo, esquema):
    """
    Convierte 'cat__Contract_Two year' en algo que una persona entienda.

    Los nombres vienen del ColumnTransformer: prefijo del bloque, nombre de la
    columna y, en las categóricas, el valor concreto tras un guion bajo.
    """
    etiquetas = {k: v.get("etiqueta", k) for k, v in esquema["campos"].items()}
    equivalencias = {k: v.get("equivalencias", {}) for k, v in esquema["campos"].items()}
    derivadas = {
        "grupo_antiguedad": "Grupo de antigüedad",
        "servicios_adicionales": "Servicios adicionales contratados",
        "perfil_riesgo_alto": "Mes a mes + cheque electrónico",
        "variacion_precio": "Variación del precio",
    }

    limpio = nombre_crudo.split("__")[-1]

    if limpio in etiquetas:
        return etiquetas[limpio]
    if limpio in derivadas:
        return derivadas[limpio]

    # categórica: columna_valor. Se busca el corte que coincide con una columna.
    for col in list(etiquetas) + list(derivadas):
        if limpio.startswith(col + "_"):
            valor = limpio[len(col) + 1:]
            nombre = etiquetas.get(col, derivadas.get(col, col))
            valor_es = equivalencias.get(col, {}).get(valor, valor)
            return f"{nombre}: {valor_es}"
    return limpio.replace("_", " ")


def factores_del_cliente(pipeline, fila, esquema, tope=5):
    """
    Aporte de cada variable para ESTE cliente. Solo tiene sentido exacto en la
    regresión logística, donde la predicción es una suma de coeficiente por
    valor. En el bosque y en la red neuronal no existe ese número: habría que
    aproximarlo con SHAP, que no se usó en este trabajo.
    """
    try:
        pasos = list(pipeline.named_steps.values())
        modelo = pasos[-1]
        if not hasattr(modelo, "coef_"):
            return None
        prep = pipeline[:-1]
        x = np.asarray(prep.transform(fila)).ravel()
        nombres = prep.get_feature_names_out()
        aportes = modelo.coef_[0] * x
        orden = np.argsort(-np.abs(aportes))[:tope]
        return [(etiqueta_legible(nombres[i], esquema), float(aportes[i])) for i in orden]
    except Exception:
        return None


def accion_sugerida(fila):
    """Recomendación construida con los datos del propio cliente."""
    f = fila.iloc[0]
    acciones = []
    if f.get("Contract") == "Month-to-month":
        acciones.append("migrarlo a <b>contrato anual</b>")
    if f.get("PaymentMethod") == "Electronic check":
        acciones.append("pasarlo a <b>débito automático</b>")
    if f.get("TechSupport") == "No" and f.get("InternetService") != "No":
        acciones.append("incluir <b>soporte técnico</b>")
    if not acciones:
        return ("Este cliente no presenta los factores de riesgo que el análisis "
                "identificó como determinantes. No requiere acción inmediata.")
    if len(acciones) == 1:
        lista = acciones[0]
    else:
        lista = ", ".join(acciones[:-1]) + " y " + acciones[-1]
    return (f"Ofrecer {lista}. Son los factores de mayor peso del modelo y "
            "todos están en manos de la empresa.")


# ------------------------------------------------------------------ app
modelos = cargar_modelos()
esquema = cargar_json(RUTA_ESQUEMA)
metricas = cargar_json(RUTA_METRICAS)

logo = logo_en_base64()
marca = f'<img src="data:image/png;base64,{logo}" alt="CUN">' if logo else ""
st.markdown(
    f'<div class="cab">{marca}<div>'
    f'<div class="tt">Predicción de fuga de clientes</div>'
    f'<div class="ss">ACA 1 — Aprendizaje Automático · Especialización en '
    f'Inteligencia Artificial, CUN · Dataset: Telco Customer Churn (IBM)</div>'
    f'</div></div>',
    unsafe_allow_html=True,
)

if not modelos:
    st.error("No hay modelos en `modelos/`. Ejecute la sección 3.7 del notebook.")
    st.stop()
if esquema is None:
    st.error("Falta `esquema.json`. Lo genera la sección 3.7 del notebook.")
    st.stop()

# --- barra de control: reemplaza la barra lateral ---
c1, c2, c3 = st.columns([2, 3, 1.4])
with c1:
    modelo_elegido = st.selectbox("Modelo", list(modelos))
por_defecto = umbral_del_modelo(modelo_elegido, metricas)
with c2:
    umbral = st.slider(
        "Umbral de decisión", 0.05, 0.95, por_defecto, 0.01,
        help="Probabilidad a partir de la cual se considera que el cliente se va. "
             "Bajarlo detecta más fugas, pero también señala más clientes que "
             "en realidad se iban a quedar. Arranca en el umbral que el notebook "
             "ajustó para este modelo.",
    )
with c3:
    st.metric("Modelos cargados", len(modelos))

if metricas:
    st.caption(f"Umbral ajustado en el notebook para {modelo_elegido.lower()}: "
               f"{coma(por_defecto)}. Los modelos se entrenaron en el notebook y "
               f"se cargan desde `modelos/*.joblib`: la app no reentrena.")

pestana_sim, pestana_mod, pestana_como = st.tabs(
    ["Simulador", "Comparación de modelos", "Cómo funciona"]
)

# ------------------------------------------------------------ simulador
with pestana_sim:
    izq, der = st.columns([1.55, 1])

    with izq:
        cliente = construir_formulario(esquema)

    with der:
        try:
            completo = derivar_variables(cliente)
            orden = esquema.get("orden_columnas")
            if orden:
                completo = completo[orden]

            probabilidad = float(modelos[modelo_elegido].predict_proba(completo)[0, 1])
            se_va = probabilidad >= umbral
            color = MAGENTA if se_va else VERDE
            veredicto = "Se va — cliente en riesgo" if se_va else "Se queda"

            factores = factores_del_cliente(modelos[modelo_elegido], completo, esquema)
            if factores:
                filas = "".join(
                    f'<div class="fac"><span class="b" style="background:'
                    f'{MAGENTA if a > 0 else LIMA}"></span>'
                    f'<span class="t">{n}</span>'
                    f'<span class="v" style="color:{MAGENTA if a > 0 else VERDE}">'
                    f'{"↑" if a > 0 else "↓"} riesgo</span></div>'
                    for n, a in factores
                )
                bloque_factores = (
                    f'<div class="rot" style="margin-top:22px">Qué pesa en este '
                    f'cliente</div>{filas}'
                )
            else:
                bloque_factores = (
                    f'<div class="nota">Este modelo no permite calcular el aporte '
                    f'de cada variable para un cliente concreto. Cambie a '
                    f'<b>regresión logística</b> para verlo: es la única de las tres '
                    f'cuya predicción es una suma de aportes legibles.</div>'
                )

            st.markdown(
                f'<div class="panel">'
                f'<div class="rot">Resultado</div>'
                f'<div class="cifra">'
                f'<div class="n" style="color:{color}">{coma(probabilidad * 100, 1)}'
                f'<small> %</small></div>'
                f'<div class="chip" style="background:{color}">● {veredicto}</div>'
                f'</div>'
                f'<div class="pista">'
                f'<div class="lleno" style="width:{probabilidad * 100:.1f}%;'
                f'background:{color}"></div>'
                f'<div class="marcau" style="left:{umbral * 100:.1f}%"></div>'
                f'</div>'
                f'<div class="eti"><span>0 %</span>'
                f'<span>umbral <b>{umbral * 100:.0f} %</b></span>'
                f'<span>100 %</span></div>'
                f'<div class="nota">La probabilidad '
                f'{"supera" if se_va else "no alcanza"} el umbral, así que el modelo '
                f'lo marca como <b>{"fuga" if se_va else "permanencia"}</b>. '
                f'Mueva el umbral arriba para ver cómo cambia la decisión sin '
                f'reentrenar nada.</div>'
                f'<div class="ctx">'
                f'<div><div class="l">Este cliente</div>'
                f'<div class="v" style="color:{color}">{coma(probabilidad * 100, 1)} %</div></div>'
                f'<div><div class="l">Media de la empresa</div>'
                f'<div class="v" style="color:{TINTA_2}">26,5 %</div></div>'
                f'</div>'
                f'{bloque_factores}'
                f'<div class="relleno"></div>'
                f'<div class="accion"><div class="r">Acción sugerida</div>'
                f'<div class="x">{accion_sugerida(cliente)}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            with st.expander("Variables que calculó la app"):
                derivadas = ["grupo_antiguedad", "servicios_adicionales",
                             "perfil_riesgo_alto", "variacion_precio"]
                # Se pasan a texto: la tabla mezcla cadenas y números y
                # Streamlit no puede convertir esa mezcla a Arrow.
                st.dataframe(
                    pd.DataFrame({
                        "variable": derivadas,
                        "valor": [str(completo[c].iloc[0]) for c in derivadas],
                    }),
                    width="stretch", hide_index=True,
                )

        except Exception as e:
            st.error(
                "El modelo no pudo procesar estos datos. Suele significar que el "
                "`esquema.json` y los modelos no corresponden a la misma versión "
                "del notebook."
            )
            st.exception(e)

# ------------------------------------------------------- comparación
with pestana_mod:
    st.subheader("Desempeño en el conjunto de prueba")

    if not metricas:
        st.info(
            "Falta `metricas.json`. Lo genera el paso 4 del notebook: sin él no "
            "se pueden mostrar las métricas ni las matrices de confusión."
        )
    else:
        st.caption(
            "1.409 clientes que ningún modelo vio durante el entrenamiento. "
            "Cada uno evaluado con el umbral que el notebook le ajustó."
        )

        # El elegido es el de mayor F1: es la métrica con la que se afinó todo.
        def f1_de(d):
            return float(d.get("F1", 0))
        ganador = max(metricas, key=lambda k: f1_de(metricas[k]))

        columnas = st.columns(len(metricas))
        for columna, (nombre, d) in zip(columnas, metricas.items()):
            gana = nombre == ganador
            etiqueta = ('<span class="tag">ELEGIDO</span>' if gana else
                        f'<span class="um">UMBRAL {coma(d.get("Umbral", 0.5))}</span>')

            def celda(rot, clave, resaltar=False):
                v = d.get(clave)
                txt = coma(float(v), 3) if v is not None else "—"
                return (f'<div><div class="l">{rot}</div>'
                        f'<div class="v{" alto" if resaltar else ""}">{txt}</div></div>')

            with columna:
                st.markdown(
                    f'<div class="k{" win" if gana else ""}">'
                    f'<div class="top"><span class="nom">{nombre}</span>{etiqueta}</div>'
                    f'<div class="fila">'
                    + celda("Sensib.", "Sensibilidad", gana)
                    + celda("Especif.", "Especificidad")
                    + celda("F1", "F1", gana)
                    + celda("ROC-AUC", "ROC-AUC")
                    + '</div></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.subheader("Matriz de confusión")
        st.caption(
            "Filas: lo que realmente pasó. Columnas: lo que predijo el modelo. "
            "En **verde** los aciertos, en **magenta** los errores."
        )

        def cuadro(valor, sigla, texto, color):
            return (f'<div class="cel" style="background:{color}">'
                    f'<div class="n">{valor}</div><div class="sg">{sigla}</div>'
                    f'<div class="tx">{texto}</div></div>')

        def matriz(d):
            enc = '<div class="enc">{}</div>'
            lado = '<div class="lado">{}</div>'
            return (
                '<div class="rej"><div></div>'
                + enc.format("Predice:<br>se queda") + enc.format("Predice:<br>se va")
                + lado.format("Real:<br>se quedó")
                + cuadro(d["VN"], "VN", "Verdaderos<br>negativos", VERDE)
                + cuadro(d["FP"], "FP", "Falsos<br>positivos", MAGENTA)
                + lado.format("Real:<br>se fue")
                + cuadro(d["FN"], "FN", "Falsos<br>negativos", MAGENTA)
                + cuadro(d["VP"], "VP", "Verdaderos<br>positivos", VERDE)
                + '</div>'
            )

        columnas = st.columns(len(metricas))
        for columna, (nombre, d) in zip(columnas, metricas.items()):
            if not all(k in d for k in ("VN", "FP", "FN", "VP")):
                continue
            with columna:
                st.markdown(f"**{nombre}**")
                st.markdown(matriz(d), unsafe_allow_html=True)
                total = d["VP"] + d["FN"]
                st.markdown(
                    f'<div class="pie">Detectó <b>{d["VP"]} de {total}</b> fugas '
                    f'({d["VP"] / total * 100:.0f} %) · <b>{d["FP"]}</b> '
                    f'falsas alarmas</div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.markdown(
            "**Los dos errores no cuestan lo mismo.** Un *falso positivo* es una "
            "promoción enviada a quien no se iba a ir: cuesta el valor de la "
            "promoción. Un *falso negativo* es un cliente que se va sin que nadie "
            "lo intente retener: cuesta todo lo que habría facturado. Por eso los "
            "modelos se ajustaron para detectar más fugas aunque suban las falsas "
            "alarmas."
        )

# -------------------------------------------------------- cómo funciona
with pestana_como:
    st.subheader("Del dato crudo a esta pantalla")
    st.caption(
        "Los cinco pasos del trabajo. Todo el entrenamiento ocurrió en el "
        "notebook; esta app solo carga el resultado."
    )

    PASOS = [
        ("01", "Explorar",
         "7.043 clientes y 19 variables. Se midió la tasa de fuga por categoría "
         "y apareció el hallazgo central: el contrato mes a mes multiplica el "
         "riesgo por quince frente al de dos años."),
        ("02", "Limpiar",
         "<code>TotalCharges</code> llegó como texto con 11 celdas vacías, todas "
         "de clientes con cero meses de antigüedad. Se documentó cada decisión y "
         "se crearon 4 variables nuevas a partir de los hallazgos."),
        ("03", "Modelar",
         "Tres algoritmos dentro de un <b>Pipeline</b>, para que el escalado y la "
         "codificación aprendieran solo del entrenamiento. Hiperparámetros por "
         "validación cruzada con GridSearchCV."),
        ("04", "Evaluar",
         "1.409 clientes reservados desde el principio y abiertos una sola vez. "
         "El umbral se ajustó con probabilidades fuera de muestra, nunca sobre "
         "el conjunto de prueba."),
        ("05", "Desplegar",
         "Los pipelines completos se guardaron en <code>.joblib</code> y esta app "
         "los carga tal cual. Lo que usted ve aquí es exactamente el modelo que "
         "se evaluó."),
    ]

    columnas = st.columns(5)
    for columna, (k, h, d) in zip(columnas, PASOS):
        with columna:
            st.markdown(
                f'<div class="paso"><div class="k">{k}</div>'
                f'<div class="h">{h}</div><div class="d">{d}</div></div>',
                unsafe_allow_html=True,
            )

    st.divider()
    izquierda, derecha = st.columns(2)
    with izquierda:
        st.markdown(
            "#### Por qué el umbral no es 0,50\n"
            "Solo el 26,5 % de los clientes se va. Un modelo que dijera «nadie se "
            "va» acertaría el 73,5 % de las veces y no serviría para nada. Por eso "
            "los modelos se afinaron con **F1**, que equilibra cuántas fugas se "
            "detectan contra cuántas falsas alarmas se generan, y el umbral se "
            "movió hasta maximizarlo."
        )
    with derecha:
        st.markdown(
            "#### Qué hace esta app y qué no\n"
            "No entrena nada: carga los pipelines que el notebook dejó guardados, "
            "incluido el preprocesamiento. Cuando usted llena el formulario, la app "
            "recalcula las 4 variables derivadas con el mismo código de la sección "
            "2.5 y entrega las 23 columnas que el modelo espera, en el mismo orden."
        )
