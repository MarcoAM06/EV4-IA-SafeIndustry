
# EV4 Aplicaciones de IA | Empresa: SafeIndustry

Sistema de predicción de fallas de maquinas industriales mediante Machine Learning.

## Descripción

Interfaz diseñada con Streamlit que utiliza el modelo XGBoost para estimar la posibilidad de que una máquina presente una falla durante los próximos 7 días.

## Tecnologías utilizadas

- Python 3.12
- Streamlit
- XGBoost
- Scikit-learn
- Pandas

## Variables de entrada

- Temperatura (°C)
- Vibración (mm/s)
- Horas de operación
- Días desde el último mantenimiento
- Presión (bar)

## Ejecución local

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Ejecutar la aplicación:

```bash
streamlit run app.py
```

## Modelo

El sistema utiliza un modelo XGBoost previamente entrenado y guardado en formato JSON.
