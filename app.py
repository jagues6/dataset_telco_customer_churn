"""
Simulador de fuga de clientes (churn) — ACA 1, Aprendizaje Automático, CUN.

La app NO entrena. Carga los modelos que el notebook dejó en `modelos/`
y el `esquema.json` que describe el formulario.

Contrato con el notebook
------------------------
  modelos/*.joblib   Pipelines completos (preprocesamiento + modelo)
  esquema.json       Campos del formulario, etiquetas y columnas derivadas
  metricas.json      (opcional, lo genera el paso 4) métricas en test
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
CARPETA_MODELOS = BASE / "modelos"
RUTA_ESQUEMA = BASE / "esquema.json"
RUTA_METRICAS = BASE / "metricas.json"

st.set_page_config(page_title="Predicción de fuga de clientes",
                   page_icon="📊", layout="wide")


# --------------------------------------------------------------- carga
@st.cache_resource
def cargar_modelos():
    """Carga todos los .joblib de la carpeta modelos/."""
    modelos = {}
    if not CARPETA_MODELOS.exists():
        return modelos
    for ruta in sorted(CARPETA_MODELOS.glob("*.joblib")):
        nombre = ruta.stem.replace("_", " ").capitalize()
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


def construir_formulario(esquema):
    """Reparte los campos en tres columnas y devuelve un DataFrame de una fila."""
    campos = esquema["campos"]
    nombres = list(campos)
    columnas = st.columns(3)
    valores = {}
    for i, nombre in enumerate(nombres):
        with columnas[i % 3]:
            valores[nombre] = dibujar_campo(nombre, campos[nombre])
    return pd.DataFrame([valores])


# ------------------------------------------------------------------ app
st.title("Predicción de fuga de clientes")
st.caption(
    "ACA 1 — Aprendizaje Automático · Especialización en Inteligencia Artificial, CUN · "
    "Dataset: Telco Customer Churn (IBM)"
)

modelos = cargar_modelos()
esquema = cargar_json(RUTA_ESQUEMA)
metricas = cargar_json(RUTA_METRICAS)

if not modelos:
    st.error("No hay modelos en `modelos/`. Ejecute la sección 3.7 del notebook.")
    st.stop()
if esquema is None:
    st.error("Falta `esquema.json`. Lo genera la sección 3.7 del notebook.")
    st.stop()

def umbral_del_modelo(nombre):
    """Umbral ajustado en el paso 4 del notebook; 0,50 si no hay métricas."""
    if not metricas:
        return 0.50
    for clave, datos in metricas.items():
        if clave.lower().replace(" ", "").replace("(", "").replace(")", "") in \
           nombre.lower().replace(" ", ""):
            return float(datos.get("Umbral", 0.50))
    return 0.50


with st.sidebar:
    st.header("Configuración")
    modelo_elegido = st.selectbox("Modelo", list(modelos))

    por_defecto = umbral_del_modelo(modelo_elegido)
    umbral = st.slider(
        "Umbral de decisión", 0.05, 0.95, por_defecto, 0.01,
        help="Probabilidad a partir de la cual se considera que el cliente se va. "
             "Bajarlo detecta más fugas, pero también señala más clientes que "
             "en realidad se iban a quedar. Arranca en el umbral que el notebook "
             "ajustó para este modelo.",
    )
    if metricas:
        st.caption(f"Umbral ajustado en el notebook: {por_defecto:.2f}".replace(".", ","))

    st.divider()
    st.caption(f"Modelos cargados: {len(modelos)}")
    st.caption(f"Campos del formulario: {len(esquema['campos'])}")
    st.caption("Los modelos se entrenaron en el notebook y se cargan "
               "desde `modelos/*.joblib`. La app no reentrena.")

pestana_simulador, pestana_modelos = st.tabs(["Simulador", "Comparación de modelos"])

with pestana_simulador:
    st.subheader("Datos del cliente")
    cliente = construir_formulario(esquema)

    if st.button("Calcular probabilidad de fuga", type="primary"):
        try:
            completo = derivar_variables(cliente)
            orden = esquema.get("orden_columnas")
            if orden:
                completo = completo[orden]

            probabilidad = modelos[modelo_elegido].predict_proba(completo)[0, 1]
            se_va = probabilidad >= umbral

            st.divider()
            izquierda, derecha = st.columns([1, 2])
            with izquierda:
                st.metric("Probabilidad de fuga", f"{probabilidad * 100:.1f} %")
                if se_va:
                    st.error("**Se va** — cliente en riesgo")
                else:
                    st.success("**Se queda**")
            with derecha:
                st.progress(float(probabilidad))
                st.caption(
                    f"Umbral actual: {umbral:.0%}. "
                    f"{'Supera' if se_va else 'No supera'} el corte."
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

with pestana_modelos:
    st.subheader("Desempeño en el conjunto de prueba")

    if metricas is None:
        st.info(
            "Todavía no hay `metricas.json`. Lo genera el paso 4 del notebook, "
            "cuando se evalúan los modelos sobre el conjunto de prueba."
        )
    else:
        st.caption(
            "1.409 clientes que ningún modelo vio durante el entrenamiento. "
            "Cada modelo se evaluó con el umbral que el notebook le ajustó."
        )

        COLUMNAS_METRICAS = ["Umbral", "Exactitud", "Precisión", "Sensibilidad",
                             "Especificidad", "F1", "ROC-AUC"]
        tabla = pd.DataFrame(metricas).T
        visibles = [c for c in COLUMNAS_METRICAS if c in tabla.columns]

        st.dataframe(
            tabla[visibles].style
                .highlight_max(subset=[c for c in visibles if c != "Umbral"],
                               axis=0, props="background-color:#2e7d32; color:white;")
                .format("{:.3f}"),
            width="stretch",
        )
        st.caption("En verde, el mejor valor de cada métrica.")

        st.divider()
        st.subheader("Matriz de confusión")
        st.caption(
            "Filas: lo que realmente pasó. Columnas: lo que predijo el modelo. "
            "La diagonal son los aciertos."
        )

        columnas = st.columns(len(metricas))
        for columna, (nombre, datos) in zip(columnas, metricas.items()):
            if not all(k in datos for k in ("VN", "FP", "FN", "VP")):
                continue
            with columna:
                st.markdown(f"**{nombre}**")
                st.dataframe(
                    pd.DataFrame(
                        [[datos["VN"], datos["FP"]], [datos["FN"], datos["VP"]]],
                        index=["Se quedó", "Se fue"],
                        columns=["Predice: se queda", "Predice: se va"],
                    ),
                    width="stretch",
                )
                total_fugas = datos["VP"] + datos["FN"]
                st.caption(
                    f"Detectó **{datos['VP']} de {total_fugas}** fugas "
                    f"({datos['VP'] / total_fugas * 100:.0f} %) · "
                    f"**{datos['FP']}** falsas alarmas"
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
