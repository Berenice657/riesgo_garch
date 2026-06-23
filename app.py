import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import norm
from arch import arch_model

st.set_page_config(page_title="Análisis de Riesgo de Mercado | GJR-GARCH", layout="wide")

# Título 
st.title("Administración de Riesgo de Mercado")
st.markdown("""
### Evaluación del Riesgo Diario mediante el Modelo VaR Dinámico

Esta herramienta interactiva tiene como objetivo calcular el **Value at Risk (VaR)**, que representa la máxima pérdida económica esperada que podría sufrir un activo en un solo día. 

Para lograr una medición precisa, comparamos dos metodologías:
1. **VaR Histórico:** Un enfoque más tradicional que asume que el riesgo actual es un promedio del pasado, por lo que se mantiene plano y rígido.
2. **Modelo GJR-GARCH:** Un modelo econométrico avanzado que se ajusta día con día a la volatilidad real del mercado. Este método es especialmente útil en finanzas porque nos indica cómo las malas noticias suelen generar mucha más incertidumbre y caídas que las buenas noticias (efecto de asimetría).
""")

# Panel lateral 
st.sidebar.header("Parámetros del Modelo")
ticker = st.sidebar.text_input("Ticker del Activo (Yahoo Finance)", value="SPY")
start_date = st.sidebar.date_input("Fecha de Inicio de Análisis", pd.to_datetime("2020-01-01"))
end_date = st.sidebar.date_input("Fecha de Fin de Análisis", pd.to_datetime("today"))
conf_level = st.sidebar.slider("Nivel de Confianza (%)", min_value=90.0, max_value=99.9, value=95.0, step=0.1)

@st.cache_data
def load_data(ticker, start, end):
    # Convertimos las fechas a texto para evitar errores de compatibilidad en la nube
    start_str = start.strftime('%Y-%m-%d')
    end_str = end.strftime('%Y-%m-%d')
    
    # Usamos la API de Ticker.history que es mucho más estable en servidores virtuales
    try:
        ticker_obj = yf.Ticker(ticker)
        data = ticker_obj.history(start=start_str, end=end_str)
    except Exception:
        data = pd.DataFrame()
        
    # Plan B: Si history falla o viene vacío, intentamos con download tradicional
    if data.empty:
        data = yf.download(ticker, start=start_str, end=end_str)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

    if data.empty:
        return data

    # Cálculo de rendimientos logarítmicos
    data['Rendimientos'] = np.log(data['Close'] / data['Close'].shift(1))
    return data.dropna()

if ticker:
    try:
        df = load_data(ticker, start_date, end_date)
        
        # Validamos si el DataFrame viene vacío antes de hacer los cálculos del VaR
        if df.empty:
            st.error(f"⚠️ Yahoo Finance rechazó la conexión temporalmente para el activo '{ticker}'. Esto ocurre de forma común en servidores públicos de la nube. Intenta cambiar ligeramente las fechas o vuelve a cargar la página en unos minutos.")
        else:
            # 1. VaR Histórico
            alpha = 100 - conf_level
            var_historico = np.percentile(df['Rendimientos'], alpha)
            
            # 2. Estimación GJR-GARCH(1,1,1)
            returns_scaled = df['Rendimientos'] * 100 
            am = arch_model(returns_scaled, p=1, o=1, q=1, vol='GARCH', dist='Normal')
            res = am.fit(disp='off')
            
            df['Volatilidad_Condicional'] = res.conditional_volatility / 100
            
            # 3. VaR GJR-GARCH
            z_score = norm.ppf(alpha / 100)
            mean_return = df['Rendimientos'].mean()
            df['VaR_GARCH'] = mean_return + (z_score * df['Volatilidad_Condicional'])
            
            var_garch_actual = df['VaR_GARCH'].iloc[-1]
            precio_actual = df['Close'].iloc[-1].item()

            # Métricas principales
            st.header("Métricas de Riesgo (Último Día Operado)")
            col1, col2, col3 = st.columns(3)
            col1.metric("Precio de Cierre Actual", f"${precio_actual:.2f}")
            col2.metric(f"VaR Histórico Estático ({conf_level}%)", f"{var_historico:.4%}")
            col3.metric(f"VaR GJR-GARCH Dinámico ({conf_level}%)", f"{var_garch_actual:.4%}")
            
            # Resultados 
            st.markdown(f"""
            **Interpretación:**
            
            Si se mantiene una inversión en este activo, existe un **{conf_level}% de probabilidad** de que tu peor pérdida en un solo día no supere el **{abs(var_garch_actual):.2%}** de tu capital. 
            
            Al observar la gráfica, se observa la mejora de este modelo: mientras el VaR Histórico traza una línea recta de **{abs(var_historico):.2%}** dejando de lado si el mercado está en crisis o calmado, el VaR Dinámico (GJR-GARCH) reacciona inmediatamente, adaptándose en momentos de riesgo y ajustándose en periodos de calma.
            """)
            
            st.write("---")
            
            # Gráficas interactivas
            st.header("Análisis Visual del Comportamiento del Riesgo")
            tab1, tab2 = st.tabs(["Frontera de Pérdida Dinámica (VaR)", "Evolución de la Volatilidad"])
            
            with tab1:
                fig_var = go.Figure()
                fig_var.add_trace(go.Scatter(x=df.index, y=df['Rendimientos'], mode='lines', name='Rendimiento Diario', line=dict(color='#1f77b4', width=1)))
                fig_var.add_trace(go.Scatter(x=df.index, y=df['VaR_GARCH'], mode='lines', name=f'Límite de Riesgo GJR-GARCH ({conf_level}%)', line=dict(color='#d62728', width=1.5)))
                fig_var.update_layout(
                    title="Rendimientos del Activo vs. Límite de Pérdida Dinámica",
                    xaxis_title="Fecha",
                    yaxis_title="Porcentaje de Rendimiento / Riesgo",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_var, use_container_width=True)
                
            with tab2:
                fig_vol = px.line(
                    df, 
                    x=df.index, 
                    y='Volatilidad_Condicional', 
                    title="Cambios en la Volatilidad a lo Largo del Tiempo",
                    color_discrete_sequence=['#ff7f0e']
                )
                fig_vol.update_layout(
                    xaxis_title="Fecha",
                    yaxis_title="Nivel de Volatilidad (Sigma_t)"
                )
                st.plotly_chart(fig_vol, use_container_width=True)

            st.write("---")
            
            # Parámetros matemáticos
            st.header("Factores que Mueven el Riesgo")
            st.markdown("""
            El modelo matemático desglosa el riesgo calculando qué tanto le afectan diferentes factores al activo:
            
            * **Omega (mu):** El nivel mínimo de riesgo del activo a largo plazo cuando el mercado está en calma.
            * **Alpha (alpha):** La sensibilidad a corto plazo; reacción inmediata del precio ante una noticia reciente.
            * **Gamma (gamma):** Asimetría; mide cómo los impactos negativos generan más incertidumbre que las ganancias.
            * **Beta (beta):** Persistencia del pánico; el tiempo que tarda el mercado en tranquilizarse tras un susto.
            """)
            
            with st.expander("Ver Salida Estándar del Modelo"):
                st.text(res.summary().as_text())

    except Exception as e:
        st.error(f"Ocurrió un inconveniente al procesar los datos del ticker seleccionado. Detalles: {e}")