# Predicción de fuga de clientes (*churn*) — Telco Customer Churn

**ACA 1 — Aprendizaje Automático: Modelado Clásico y Redes Neuronales**
Especialización en Inteligencia Artificial · Corporación Unificada Nacional (CUN)
Docente: Hamilton Rivera Flor

**Eje temático:** Tema 2 — CRM & Retención de Clientes

## Integrantes

- JULIANA AMAYA OCAMPO
- CRISTIAN CAMILO CONTRERAS TORRES
- JOHN ALEXANDER GUEVARA SANTANA
- JOSE ANDERSON MORENO BUSTOS
- DIEGO ALEJANDRO OCAMPO CASTAÑO

## Entregables

| Entregable | Enlace |
|---|---|
| Notebook | [`notebook/ACA1_Churn_Notebook.ipynb`](notebook/ACA1_Churn_Notebook.ipynb) |
| App Streamlit | *(pendiente de desplegar)* |
| Póster | *(pendiente)* |
| Video | *(pendiente)* |

## El problema

Una empresa de telecomunicaciones vende servicios por suscripción mensual. Sus ingresos dependen de que el cliente siga pagando mes tras mes, y conseguir un cliente nuevo cuesta varias veces más que conservar uno existente.

El objetivo es **predecir qué clientes van a cancelar**, para poder actuar antes de perderlos.

Es un problema de **clasificación binaria supervisada**: 7.043 clientes, 19 variables predictoras y una columna `Churn` que dice si cada uno canceló.

## Estructura del repositorio

```
.
├── app.py                  Aplicación Streamlit (simulador)
├── requirements.txt        Dependencias — ojo con la versión de scikit-learn
├── esquema.json            Campos del formulario de la app
├── datos/
│   └── Telco-Customer-Churn.csv
├── modelos/                Modelos entrenados, los genera el notebook
│   ├── regresion_logistica.joblib
│   ├── bosque_aleatorio.joblib
│   └── red_neuronal_mlp.joblib
├── notebook/
│   └── ACA1_Churn_Notebook.ipynb
└── poster/
```

## El notebook

Cubre los cinco pasos de la metodología del curso:

| Paso | Contenido |
|:--:|---|
| **1** | Exploración y EDA — calidad de los datos, distribuciones, tasa de fuga por categoría |
| **2** | Limpieza y datos — correcciones justificadas, 4 variables nuevas, partición 80/20 estratificada |
| **3** | Modelado — `Pipeline`, tres algoritmos, validación cruzada y `GridSearchCV` |
| **4** | Métricas y evaluación — matriz de confusión, ROC, ajuste de umbral y elección del modelo |
| **5** | App Streamlit |

**El notebook se puede ejecutar sin configurar nada.** Descarga el CSV desde este mismo repositorio si no lo encuentra en disco, así que funciona en Google Colab, en Jupyter local o para cualquiera que lo abra.

### Hallazgos principales

- **26,5 %** de los clientes canceló.
- El **contrato mes a mes** multiplica el riesgo por quince frente al contrato a dos años (42,7 % contra 2,8 %).
- El **cheque electrónico** —pago manual— triplica el riesgo frente al pago automático (45,3 % contra 15,2 %).
- Un cliente **mes a mes que paga con cheque electrónico** cancela en el **53,7 %** de los casos. Son el 26 % de la base y concentran más de la mitad de las cancelaciones.
- El **género no predice nada**: segmentar la campaña de retención por género sería gastar presupuesto sin fundamento.

### Los tres modelos — resultados sobre el conjunto de prueba

1.409 clientes que ningún modelo vio durante el entrenamiento. El umbral de cada
modelo se ajustó con probabilidades *out-of-fold* del entrenamiento, nunca con prueba.

| Modelo | Umbral | Exactitud | Sensibilidad | Especificidad | F1 | ROC-AUC |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Regresión logística** ← elegido | 0,57 | 0,769 | 0,735 | 0,781 | **0,628** | 0,842 |
| Bosque aleatorio | 0,51 | 0,761 | 0,757 | 0,762 | 0,627 | 0,842 |
| Red neuronal (MLP) | 0,25 | 0,745 | **0,789** | 0,730 | 0,622 | 0,835 |

**Modelo elegido: regresión logística.** Los tres quedaron separados por menos de una
centésima de F1, así que la decisión se tomó por interpretabilidad —es el único que
explica *por qué* un cliente está marcado, que es lo que el equipo comercial necesita
para decidir qué ofrecerle— y porque genera menos falsas alarmas con el mismo nivel de
detección.

### Los tres hallazgos que más valen

1. **La exactitud habría llevado a la decisión equivocada.** La red neuronal con umbral
   0,50 era la más exacta y la que menos fugas detectaba. Decir "nadie se va" ya acierta
   el 73,5 % de las veces y no sirve para nada.
2. **Mover el umbral rescató a la red neuronal:** su F1 subió de 0,570 a 0,622 y su
   sensibilidad de 0,52 a 0,79, sin reentrenar.
3. **Las variables construidas se ganaron su lugar:** `perfil_riesgo_alto` quedó como la
   tercera variable más importante de 36 en el bosque aleatorio.

## Cómo correr la app en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Cómo desplegarla en Streamlit Cloud

1. Entre a [share.streamlit.io](https://share.streamlit.io) y conecte esta cuenta de GitHub.
2. *Create app* → *Deploy a public app from GitHub*.
3. Repositorio `jagues6/dataset_telco_customer_churn`, rama `main`, archivo `app.py`.

> **El error más común del despliegue** es que la versión de `scikit-learn` del `requirements.txt` no coincida con la que entrenó los modelos. Corra la sección 3.7 del notebook, mire la versión que imprime y escriba ese número exacto aquí.

> `app.py` está en la raíz a propósito: Streamlit Cloud inicializa las apps desde la raíz del repositorio aunque el archivo de entrada esté en una subcarpeta.

## Fuente de los datos

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — IBM Sample Data Sets, vía Kaggle.
