"""
Dashboard web interactivo con Dash/Plotly.

Visualiza en tiempo real: mapas de riesgo, NDVI, predicciones,
estado de drones, alertas y recomendaciones de tratamiento.

Autor: Diego Eduardo Martinez Cruz
"""

from __future__ import annotations

from loguru import logger


def create_app() -> "dash.Dash":
    """
    Crea la aplicación Dash con todas las visualizaciones.

    Returns:
        Instancia de Dash configurada.
    """
    try:
        import dash
        from dash import dcc, html
        import plotly.graph_objects as go
        import plotly.express as px

        app = dash.Dash(
            __name__,
            title="QuantumAgroBot Dashboard",
            suppress_callback_exceptions=True,
        )

        app.layout = html.Div([
            # Header
            html.Div([
                html.H1("🌾 QuantumAgroBot Dashboard", style={"color": "#2E7D32"}),
                html.P("Detección predictiva de enfermedades • IA + Cuántica",
                       style={"color": "#666"}),
            ], style={"textAlign": "center", "padding": "20px"}),

            # KPIs
            html.Div([
                _create_kpi_card("Salud del Campo", "87%", "↑ 5%", "#4CAF50"),
                _create_kpi_card("Estrés Detectado", "3.2%", "↓ 0.8%", "#FF9800"),
                _create_kpi_card("Predicción 14d", "5.1%", "R0=1.3", "#F44336"),
                _create_kpi_card("Ahorro Pesticida", "62%", "$45K", "#2196F3"),
            ], style={"display": "flex", "justifyContent": "space-around", "padding": "20px"}),

            # Gráficos principales
            html.Div([
                html.Div([
                    dcc.Graph(id="ndvi-map", figure=_create_ndvi_figure()),
                ], style={"width": "50%", "display": "inline-block"}),
                html.Div([
                    dcc.Graph(id="sir-curve", figure=_create_sir_figure()),
                ], style={"width": "50%", "display": "inline-block"}),
            ]),

            # Tabla de alertas
            html.Div([
                html.H3("🚨 Alertas Activas"),
                html.Table([
                    html.Tr([html.Th("Zona"), html.Th("Severidad"), html.Th("Enfermedad"), html.Th("Acción")]),
                    html.Tr([html.Td("Norte-A3"), html.Td("⚠️ Moderada"), html.Td("Roya café"), html.Td("Tratamiento en 48h")]),
                    html.Tr([html.Td("Centro-B1"), html.Td("🔴 Alta"), html.Td("Tizón temprano"), html.Td("Tratamiento inmediato")]),
                    html.Tr([html.Td("Sur-C2"), html.Td("🟡 Baja"), html.Td("Estrés hídrico"), html.Td("Ajustar riego")]),
                ], style={"width": "100%", "borderCollapse": "collapse"}),
            ], style={"padding": "20px"}),

            # Auto-refresh
            dcc.Interval(id="refresh", interval=30000),
        ], style={"fontFamily": "Arial, sans-serif", "maxWidth": "1400px", "margin": "auto"})

        return app

    except ImportError:
        logger.warning("Dash/Plotly no disponible. Dashboard no creado.")
        raise


def _create_kpi_card(title: str, value: str, delta: str, color: str) -> "html.Div":
    """Crea tarjeta KPI."""
    from dash import html
    return html.Div([
        html.H4(title, style={"marginBottom": "5px", "color": "#333"}),
        html.H2(value, style={"color": color, "marginBottom": "0"}),
        html.P(delta, style={"color": "#888"}),
    ], style={
        "textAlign": "center", "padding": "15px",
        "border": f"2px solid {color}", "borderRadius": "10px",
        "minWidth": "150px",
    })


def _create_ndvi_figure() -> "go.Figure":
    """Crea mapa NDVI de ejemplo."""
    import plotly.graph_objects as go
    import numpy as np
    rng = np.random.default_rng(42)
    z = rng.uniform(0.3, 0.9, (50, 50))
    fig = go.Figure(data=go.Heatmap(z=z, colorscale="RdYlGn", zmin=0, zmax=1))
    fig.update_layout(title="Mapa NDVI del Campo", height=400)
    return fig


def _create_sir_figure() -> "go.Figure":
    """Crea curva SIR de ejemplo."""
    import plotly.graph_objects as go
    import numpy as np
    days = np.arange(15)
    S = 95 * np.exp(-0.05 * days)
    I = 5 * np.exp(0.1 * days) * np.exp(-0.02 * days**2)
    R = 100 - S - I
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=S, name="Susceptible", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=days, y=I, name="Infectado", line=dict(color="red")))
    fig.add_trace(go.Scatter(x=days, y=R, name="Recuperado", line=dict(color="green")))
    fig.update_layout(title="Predicción SIR (14 días)", xaxis_title="Días", yaxis_title="%", height=400)
    return fig


def launch_dashboard(host: str = "0.0.0.0", port: int = 8050, debug: bool = False) -> None:
    """Lanza el dashboard web."""
    app = create_app()
    logger.info("Dashboard disponible en http://{}:{}", host, port)
    app.run(host=host, port=port, debug=debug)
