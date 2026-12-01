
import streamlit as st
import pandas as pd
import json
from pathlib import Path
from xgboost import XGBClassifier

# ==========================================
# 1. CONFIGURACIÓN DE LA APLICACIÓN
# ==========================================

st.set_page_config(
    page_title="SafeIndustry | Predicción de fallas",
    page_icon="⚙️",
    layout="wide"
)

# ==========================================
# 2. CARGA DEL MODELO Y CONFIGURACIÓN
# ==========================================

CARPETA = Path(__file__).parent


@st.cache_resource
def cargar_modelo():
    modelo = XGBClassifier()
    modelo.load_model(CARPETA / "modelo_safeindustry3.json")

    with open(CARPETA / "configuracion_modelo3.json", "r", encoding="utf-8") as archivo:
        configuracion = json.load(archivo)

    return modelo, configuracion


try:
    modelo, configuracion = cargar_modelo()
    umbral = configuracion["umbral"]
    variables = configuracion["variables"]

except Exception as error:
    st.error(f"No se pudo cargar el modelo: {error}")
    st.stop()

# ==========================================
# 3. ENCABEZADO
# ==========================================

st.title("⚙️ SafeIndustry")
st.subheader("Sistema inteligente de predicción de fallas")

st.divider()

# ==========================================
# 4. INGRESO DE VARIABLES
# ==========================================

st.header("Datos de operación de la máquina")

st.write(
    "Ingrese los valores actuales de la máquina para realizar "
    "una evaluación de posibles fallas durante los próximos 7 días."
)

with st.form("formulario_prediccion"):

    col1, col2 = st.columns(2)

    with col1:
        temperatura = st.number_input(
            "Temperatura (°C)",
            min_value=-100.0,
            max_value=500.0,
            value=71.2,
            step=0.1,
            help="Temperatura actual de operación."
        )

        vibracion = st.number_input(
            "Vibración (mm/s)",
            min_value=0.0,
            max_value=100.0,
            value=3.16,
            step=0.01,
            help="Nivel de vibración registrado."
        )

        horas = st.number_input(
            "Horas de operación",
            min_value=0,
            max_value=200000,
            value=4682,
            step=1,
            help="Horas acumuladas de funcionamiento."
        )

    with col2:
        dias = st.number_input(
            "Días desde el último mantenimiento",
            min_value=0,
            max_value=3650,
            value=86,
            step=1,
            help="Cantidad de días transcurridos desde el último mantenimiento."
        )

        presion = st.number_input(
            "Presión (bar)",
            min_value=0.0,
            max_value=100.0,
            value=6.43,
            step=0.01,
            help="Presión actual de operación."
        )

    st.divider()

    ejecutar = st.form_submit_button(
        "Analizar máquina",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 5. VENTANA DE RESULTADOS
# ==========================================

@st.dialog("Resultado del análisis")
def mostrar_resultado(probabilidad, prediccion, umbral):

    if prediccion:
        st.error("⚠️ POSIBLE FALLA DETECTADA")
        st.write("Se ha identificado una señal de alerta en la máquina.")
        st.write(
            "Se recomienda realizar una revisión a la maquinaria y tomar las medidas preventivas necesarias.")

    else:
        st.success("✅ SIN ALERTA DE FALLA")
        st.write("No se ha identificado una señal de alerta.")

    st.divider()

    st.metric(
        "Probabilidad estimada de falla",
        f"{probabilidad * 100:.2f}%"
    )

    st.progress(float(probabilidad))


# ==========================================
# 6. PROCESAMIENTO Y PREDICCIÓN
# ==========================================
if ejecutar:

    valores = {
        "temperatura_c": temperatura,
        "vibracion_mm_s": vibracion,
        "horas_operacion": horas,
        "dias_desde_mantencion": dias,
        "presion_bar": presion
    }

    datos = pd.DataFrame(
        [[valores[variable] for variable in variables]],
        columns=variables
    )

    probabilidad = modelo.predict_proba(datos)[0][1]

    prediccion = probabilidad >= umbral

    mostrar_resultado(probabilidad, prediccion, umbral)
