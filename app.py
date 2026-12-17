import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from io import BytesIO
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Simulador Didáctico de Forecasting — Helados Artika", layout="wide")
st.title("🍦 Simulador Didáctico de Forecasting — Helados Artika (2026–2027)")
st.markdown("""
Explora cómo funcionan los modelos de pronóstico sobre una serie con **tendencia creciente** y **estacionalidad clara (verano vs. invierno)**. 
Entrena con **2020–2024**, valida qué tan bien aciertan los modelos en **2025** y proyecta **2026–2027**.
""")

try:
    from prophet import Prophet
    prophet_available = True
except ImportError:
    prophet_available = False

# Parámetros simples en barra lateral
st.sidebar.header("⚙️ Parámetros del Negocio")
PRECIO_CAJA = st.sidebar.number_input("Precio de venta por caja (S/):", value=20.0, step=1.0)
COSTO_CAJA = st.sidebar.number_input("Costo de producción por caja (S/):", value=8.0, step=1.0)
NIVEL_SERVICIO = st.sidebar.selectbox("Nivel de Servicio (Stock de Seguridad):", [90, 95, 99], index=1)

def calcular_metricas(real, pred):
    mae = mean_absolute_error(real, pred)
    rmse = np.sqrt(mean_squared_error(real, pred))
    mape = np.mean(np.abs((real - pred) / real)) * 100
    sesgo = np.mean(pred - real)
    return {
        "MAE (Cajas)": round(mae, 1),
        "RMSE (Cajas)": round(rmse, 1),
        "MAPE (%)": round(mape, 2),
        "Sesgo (Cajas)": round(sesgo, 1)
    }

def correr_modelo(serie, steps, nombre_modelo, alpha_ic):
    z_bi = norm.ppf(1 - alpha_ic / 2)
    if nombre_modelo == "Holt-Winters":
        mod = ExponentialSmoothing(serie, seasonal='add', seasonal_periods=12, trend='add').fit()
        pred = mod.forecast(steps=steps)
        std = np.std(mod.resid, ddof=1)
        h = np.sqrt(np.arange(1, steps + 1))
        return pred, pred - z_bi * std * h, pred + z_bi * std * h

    elif nombre_modelo == "ARIMA":
        mod = ARIMA(serie, order=(1, 1, 1)).fit()
        fc = mod.get_forecast(steps=steps)
        ci = fc.conf_int(alpha=alpha_ic)
        return fc.predicted_mean, ci.iloc[:, 0], ci.iloc[:, 1]

    elif nombre_modelo == "SARIMA":
        mod = SARIMAX(serie, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc = mod.get_forecast(steps=steps)
        ci = fc.conf_int(alpha=alpha_ic)
        return fc.predicted_mean, ci.iloc[:, 0], ci.iloc[:, 1]

    elif nombre_modelo == "Prophet" and prophet_available:
        df_p = serie.reset_index()
        df_p.columns = ['ds', 'y']
        mod = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False, interval_width=1 - alpha_ic)
        mod.fit(df_p)
        fechas_fut = pd.date_range(start=serie.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq='MS')
        fc = mod.predict(pd.DataFrame({'ds': fechas_fut})).set_index('ds')
        return fc['yhat'], fc['yhat_lower'], fc['yhat_upper']

    raise ValueError("Modelo no disponible")

# 1. Carga de datos
st.subheader("1️⃣ Carga del Dataset Didáctico")
archivo = st.file_uploader("Sube el archivo dataset_helados_didactico.xlsx", type=["xlsx"])

if archivo:
    df = pd.read_excel(archivo, sheet_name="Datos_Mensuales")
    df['Fecha'] = pd.to_datetime(df['Fecha'])

    vista = st.radio("Selecciona qué quieres analizar:", ["Total Empresa (3 Sedes)", "Por Sede Individual"], horizontal=True)
    if vista == "Por Sede Individual":
        sede_sel = st.selectbox("Sede:", sorted(df['Sede'].unique()))
        df_f = df[df['Sede'] == sede_sel]
    else:
        sede_sel = "Total Empresa"
        df_f = df

    serie_mensual = df_f.groupby('Fecha')['Unidades_Cajas'].sum().asfreq('MS')

    # 2. Gráfico Histórico
    st.subheader(f"2️⃣ Historia de Ventas (2020–2025) — {sede_sel}")
    fig_hist = px.line(
        x=serie_mensual.index, y=serie_mensual.values,
        labels={'x': 'Mes', 'y': 'Cajas Vendidas'},
        title="Observa los picos en Verano (Ene–Mar) y las caídas en Invierno (Jun–Ago)"
    )
    fig_hist.update_traces(mode='lines+markers')
    st.plotly_chart(fig_hist, use_container_width=True)

    # 3. Evaluación de Modelos en 2025
    st.subheader("3️⃣ Prueba de Precisión: ¿Qué modelo predice mejor el año 2025?")
    modelos = ["ARIMA", "Holt-Winters", "SARIMA"] + (["Prophet"] if prophet_available else [])
    col1, col2 = st.columns(2)
    with col1:
        modelo_elegido = st.selectbox("Elige un modelo para inspeccionar:", modelos, index=2)
    with col2:
        confianza = st.slider("Nivel de Confianza del Intervalo (%):", 90, 99, 95)
    alpha_ic = 1 - confianza / 100.0

    train = serie_mensual.loc['2020-01-01':'2024-12-01']
    test = serie_mensual.loc['2025-01-01':'2025-12-01']

    tabla_comp = []
    preds_2025 = {}
    for m in modelos:
        p, li, ls = correr_modelo(train, len(test), m, alpha_ic)
        p.index, li.index, ls.index = test.index, test.index, test.index
        met = calcular_metricas(test, p)
        met["Modelo"] = m
        tabla_comp.append(met)
        preds_2025[m] = (p, li, ls)

    df_comp = pd.DataFrame(tabla_comp).set_index("Modelo")
    st.markdown("**Tabla Comparativa de Errores en 2025 (Menor MAE, RMSE y MAPE = Mejor modelo):**")
    st.dataframe(df_comp.style.highlight_min(subset=["MAE (Cajas)", "RMSE (Cajas)", "MAPE (%)"], color="#DCFCE7"), use_container_width=True)

    p_sel, li_sel, ls_sel = preds_2025[modelo_elegido]
    fig_val = go.Figure()
    fig_val.add_trace(go.Scatter(x=test.index, y=test.values, name="Venta Real 2025", mode="lines+markers", line=dict(width=3)))
    fig_val.add_trace(go.Scatter(x=test.index, y=p_sel.values, name=f"Pronóstico {modelo_elegido}", mode="lines+markers"))
    fig_val.add_trace(go.Scatter(x=test.index, y=ls_sel.values, name=f"Límite Superior ({confianza}%)", line=dict(dash="dash")))
    fig_val.add_trace(go.Scatter(x=test.index, y=li_sel.values, name=f"Límite Inferior ({confianza}%)", line=dict(dash="dash")))
    fig_val.update_layout(title=f"Comparación Real vs. {modelo_elegido} en 2025", xaxis_title="Mes (2025)", yaxis_title="Cajas")
    st.plotly_chart(fig_val, use_container_width=True)

    # 4. Pronóstico 2026-2027 y Decisiones de Negocio
    st.subheader(f"4️⃣ Pronóstico Futuro 2026–2027 con {modelo_elegido}")
    fechas_26_27 = pd.date_range(start='2026-01-01', periods=24, freq='MS')
    fc_fut, li_fut, ls_fut = correr_modelo(serie_mensual, 24, modelo_elegido, alpha_ic)

    rmse_val = df_comp.loc[modelo_elegido, "RMSE (Cajas)"]
    z_ss = norm.ppf(NIVEL_SERVICIO / 100.0)
    stock_seguridad = int(np.ceil(z_ss * rmse_val))

    df_out = pd.DataFrame({
        "Pronostico_Cajas": np.round(fc_fut.values).astype(int),
        "Limite_Inferior_Cajas": np.maximum(np.round(li_fut.values).astype(int), 0),
        "Limite_Superior_Cajas": np.round(ls_fut.values).astype(int),
        "Stock_Seguridad_Cajas": stock_seguridad,
        "Produccion_Total_Sugerida": np.round(fc_fut.values).astype(int) + stock_seguridad,
        "Ventas_Proyectadas_Soles": np.round(fc_fut.values * PRECIO_CAJA, 2),
        "Costo_Stock_Seguridad_Soles": round(stock_seguridad * COSTO_CAJA, 2)
    }, index=fechas_26_27)
    df_out.index.name = "Fecha"

    fig_fut = px.line(
        df_out, y=["Pronostico_Cajas", "Limite_Inferior_Cajas", "Limite_Superior_Cajas"],
        title=f"Proyección de Demanda 2026–2027 (Cajas) — {sede_sel}",
        labels={"value": "Cajas de Helado", "variable": "Escenario"}
    )
    st.plotly_chart(fig_fut, use_container_width=True)

    st.success(
        f"📦 **Regla de Inventario ({NIVEL_SERVICIO}% Nivel de Servicio, z = {z_ss:.3f}):** "
        f"Mantener **{stock_seguridad} cajas extra** como Stock de Seguridad en cámara de frío "
        f"(Costo de producción inmovilizado: **S/ {stock_seguridad * COSTO_CAJA:,.2f}**)."
    )

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
        df_out.to_excel(writer, sheet_name="Pronostico_2026_2027")
        df_comp.to_excel(writer, sheet_name="Evaluacion_2025")
    buffer.seek(0)

    st.download_button(
        label=f"⬇️ Descargar Resultados ({modelo_elegido} - {sede_sel}).xlsx",
        data=buffer,
        file_name=f"pronostico_helados_{modelo_elegido}_{sede_sel.replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )