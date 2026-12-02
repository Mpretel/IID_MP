"""Figuras Plotly compartidas por el notebook y el dashboard.

Las funciones reciben DataFrames obtenidos del Data Warehouse (src.queries),
nunca de los EDF. Cada figura responde una pregunta concreta (ver docstrings).

Paleta de etapas (validada: CVD protan/deutan ΔE ≥ 9.2 y visión normal ΔE ≥ 19.5
en todos los pares, OKLab×100): W naranja; N1→N3 rampa azul de claro a oscuro
(profundidad del sueño); REM aqua. N1 y REM tienen contraste < 3:1 contra el
fondo, por eso todas las figuras llevan leyenda y tooltip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import config

STAGE_ORDER = config.SCORED_STAGES  # W, N1, N2, N3, REM
STAGE_COLORS = {"W": "#eb6834", "N1": "#86b6ef", "N2": "#2a78d6", "N3": "#104281", "REM": "#1baf7a"}
BANDS = list(config.FREQ_BANDS)

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
DIVERGING = [[0.0, "#256abf"], [0.5, "#f0efec"], [1.0, "#e34948"]]  # azul ↔ gris ↔ rojo
CHANNEL_INK = {"Fpz-Cz": INK, "Pz-Oz": INK_MUTED}

METRIC_LABELS = {
    "sample_entropy": "Sample Entropy",
    "delta_rel": "Potencia relativa delta",
    "sigma_rel": "Potencia relativa sigma",
}


def _style(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Estilo común: fondo claro, grilla y ejes recesivos, tipografía del sistema."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK), x=0.5, xanchor="center", y=0.98, yanchor="top"),
        template="plotly_white", height=height,
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=12, color=INK_SECONDARY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        margin=dict(l=60, r=20, t=80, b=50),
        hoverlabel=dict(bgcolor="white", font_color=INK),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="outside", tickcolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="outside", tickcolor=AXIS)
    return fig


def _with_alpha(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _scored(obs: pd.DataFrame) -> pd.DataFrame:
    return obs[obs["stage_code"].isin(STAGE_ORDER)]


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------


def hypnogram(obs: pd.DataFrame, recording_id: str) -> go.Figure:
    """¿Cómo se organiza el sueño a lo largo de la noche? Hipnograma de un registro."""
    rec = obs[(obs["recording_id"] == recording_id)].drop_duplicates("epoch_number").sort_values("epoch_number")
    y_order = ["N3", "N2", "N1", "REM", "W"]  # convención: vigilia arriba, sueño profundo abajo
    rec = rec.assign(level=rec["stage_code"].map({s: i for i, s in enumerate(y_order)}),
                     hour=rec["hours_since_sleep_onset"])
    scored = rec[rec["level"].notna()]
    fig = go.Figure(go.Scatter(
        x=scored["hour"], y=scored["level"], mode="lines", line=dict(color=INK_MUTED, width=1, shape="hv"),
        hoverinfo="skip", showlegend=False))
    for stage in STAGE_ORDER:
        part = scored[scored["stage_code"] == stage]
        fig.add_trace(go.Scatter(
            x=part["hour"], y=part["level"], mode="markers", name=stage,
            marker=dict(color=STAGE_COLORS[stage], size=6, symbol="square"),
            customdata=part[["epoch_number"]],
            hovertemplate=f"{stage}<br>%{{x:.2f}} h desde el inicio del sueño<br>época %{{customdata[0]}}<extra></extra>"))
    unscored = rec[rec["level"].isna()]
    if not unscored.empty:
        fig.add_trace(go.Scatter(
            x=unscored["hour"], y=[len(y_order) - 0.5] * len(unscored), mode="markers", name="Sin etapa (MOVE/?)",
            marker=dict(color=INK, size=7, symbol="x-thin", line=dict(width=1.5, color=INK)),
            hovertemplate="%{x:.2f} h · sin etapa asignada<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(y_order))), ticktext=y_order, range=[-0.5, len(y_order)])
    fig.update_xaxes(title="Horas desde el inicio del sueño")
    return _style(fig, f"Hipnograma · {recording_id}", height=340)


def metric_by_stage(obs: pd.DataFrame, metric: str) -> go.Figure:
    """¿Cómo cambia la distribución de una métrica entre etapas? Violin + box por canal."""
    data = _scored(obs)
    channels = sorted(data["channel"].unique())
    fig = make_subplots(rows=1, cols=len(channels), shared_yaxes=True, subplot_titles=channels,
                        horizontal_spacing=0.04)
    for col, channel in enumerate(channels, start=1):
        for stage in STAGE_ORDER:
            values = data.loc[(data["channel"] == channel) & (data["stage_code"] == stage), metric]
            fig.add_trace(go.Violin(
                x=[stage] * len(values), y=values, name=stage, legendgroup=stage, showlegend=col == 1,
                line=dict(color=STAGE_COLORS[stage], width=1.5), fillcolor=_with_alpha(STAGE_COLORS[stage], 0.45),
                box=dict(visible=True, fillcolor=SURFACE, line=dict(color=INK_SECONDARY, width=1)),
                meanline=dict(visible=False), points=False, spanmode="hard",
                hovertemplate=f"{stage} · {channel}<br>%{{y:.3f}}<extra></extra>"), row=1, col=col)
    fig.update_yaxes(title=METRIC_LABELS.get(metric, metric), row=1, col=1)
    fig = _style(fig, f"{METRIC_LABELS.get(metric, metric)} por etapa de sueño", height=450)
    fig.update_layout(legend_y=1.1, margin_t=110)  # leyenda por encima de los títulos de panel
    return fig


def band_power_by_stage(rel_power: pd.DataFrame, channel: str) -> go.Figure:
    """¿Qué bandas dominan cada etapa? Potencia relativa media, un panel por banda
    (ejes Y independientes: delta ~0.8 y beta ~0.02 no son legibles en una misma escala)."""
    data = rel_power[(rel_power["channel"] == channel) & rel_power["stage_code"].isin(STAGE_ORDER)]
    data = data.sort_values("stage_code", key=lambda s: s.map(STAGE_ORDER.index))
    fig = make_subplots(rows=1, cols=len(BANDS), subplot_titles=BANDS, horizontal_spacing=0.07)
    for col, band in enumerate(BANDS, start=1):
        fig.add_trace(go.Bar(
            x=data["stage_code"], y=data[band], showlegend=False,
            marker=dict(color=[STAGE_COLORS[s] for s in data["stage_code"]], cornerradius=3),
            hovertemplate=f"{band} · %{{x}}<br>%{{y:.3f}}<extra></extra>"), row=1, col=col)
    # Leyenda única con el color de cada etapa (los paneles son angostos para rotular las 5 barras).
    for stage in STAGE_ORDER:
        fig.add_trace(go.Bar(x=[None], y=[None], name=stage, marker=dict(color=STAGE_COLORS[stage]),
                             showlegend=True, hoverinfo="skip"), row=1, col=1)
    fig.update_layout(bargap=0.25, barmode="overlay")
    fig = _style(fig, f"Potencia relativa por banda y etapa · {channel}", height=400)
    fig.update_layout(margin=dict(t=110), legend=dict(y=1.16))
    fig.update_xaxes(showticklabels=False, ticks="")
    fig.update_yaxes(nticks=4, tickfont=dict(size=10))
    fig.update_yaxes(title="Potencia relativa media", row=1, col=1)
    return fig


def stage_band_heatmap(rel_power: pd.DataFrame, channel: str) -> go.Figure:
    """¿En qué etapa es cada banda relativamente más fuerte?

    Color: z-score de la potencia relativa media dentro de cada banda (columna),
    para que bandas de distinta magnitud sean comparables. Texto: valor real.
    """
    data = rel_power[(rel_power["channel"] == channel)].set_index("stage_code")
    stages = [s for s in STAGE_ORDER if s in data.index]  # el dashboard puede filtrar etapas
    data = data.loc[stages, BANDS]
    spread = data.std(ddof=0).replace(0, np.nan)  # con una sola etapa no hay contraste: z = 0
    z = ((data - data.mean()) / spread).fillna(0)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=BANDS, y=stages, colorscale=DIVERGING, zmid=0,
        text=data.values, texttemplate="%{text:.3f}", textfont=dict(color=INK, size=12),
        xgap=2, ygap=2,
        colorbar=dict(title=dict(text="z (por banda)", side="right"), thickness=12, outlinewidth=0),
        hovertemplate="%{y} · %{x}<br>media relativa %{text:.3f}<br>z = %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return _style(fig, f"Etapa × banda: potencia relativa · {channel}", height=380)


def delta_vs_entropy(obs: pd.DataFrame, channel: str) -> go.Figure:
    """¿Se asocian la actividad delta y la complejidad? Scatter coloreado por etapa.

    Se submuestrea por etapa (semilla fija) solo para la visualización.
    Asociación ≠ causalidad: ambas variables dependen de la etapa.
    """
    x, y, max_points_per_stage = "delta_rel", "sample_entropy", 3000
    data = _scored(obs[obs["channel"] == channel]).dropna(subset=[x, y])
    data = pd.concat([g.sample(min(len(g), max_points_per_stage), random_state=config.RANDOM_SEED)
                      for _, g in data.groupby("stage_code")])
    fig = go.Figure()
    for stage in STAGE_ORDER:
        part = data[data["stage_code"] == stage]
        fig.add_trace(go.Scattergl(
            x=part[x], y=part[y], mode="markers", name=stage,
            marker=dict(color=STAGE_COLORS[stage], size=5, opacity=0.55, line=dict(width=0)),
            customdata=part[["recording_id", "epoch_number", "channel"]],
            hovertemplate=(f"{stage}<br>{METRIC_LABELS.get(x, x)}: %{{x:.3f}}<br>{METRIC_LABELS.get(y, y)}: %{{y:.3f}}"
                           "<br>%{customdata[0]} · época %{customdata[1]} · %{customdata[2]}<extra></extra>")))
    fig.update_xaxes(title=METRIC_LABELS.get(x, x))
    fig.update_yaxes(title=METRIC_LABELS.get(y, y))
    return _style(fig, f"{METRIC_LABELS.get(x, x)} vs {METRIC_LABELS.get(y, y)} · {channel}", height=480)


def tukey_by_metric(view: pd.DataFrame, recording_id: str, channel: str) -> go.Figure:
    """¿Qué épocas marca Tukey en cada variable? Un panel por variable, una caja por etapa.

    `view`: salida de quality.tukey_view. La caja va de Q1 a Q3 y los bigotes llegan a la
    última época dentro de los límites de Tukey (Q1 − 1.5·IQR y Q3 + 1.5·IQR): los puntos fuera
    de los bigotes son las épocas que el pipeline marcó. No usa el Data Warehouse: muestra el
    control de calidad de la tabla tidy.
    """
    metrics = list(dict.fromkeys(view["metric"]))
    short = {"delta_abs": "Delta absoluta", "total_power": "Potencia total", "delta_rel": "Delta relativa",
             "alpha_rel": "Alfa relativa", "sample_entropy": "Sample Entropy",
             "rms": "RMS (µV)", "peak_to_peak": "Pico a pico (µV)"}
    titles = [short.get(m, m) + (" (log10 µV²)" if view.loc[view["metric"] == m, "log10"].iat[0] else "")
              for m in metrics]
    fig = make_subplots(rows=2, cols=4, subplot_titles=titles, horizontal_spacing=0.06, vertical_spacing=0.16)
    rng = np.random.default_rng(config.RANDOM_SEED)
    position = {stage: i for i, stage in enumerate(STAGE_ORDER)}
    for k, metric in enumerate(metrics):
        row, col = k // 4 + 1, k % 4 + 1
        part = view[view["metric"] == metric]
        limits = part.drop_duplicates("stage").set_index("stage")
        for stage in STAGE_ORDER:
            if stage not in limits.index:
                continue
            lim = limits.loc[stage]
            values = part.loc[part["stage"] == stage, "value"]
            inside = values[values.between(lim["low"], lim["high"])]
            fig.add_trace(go.Box(
                x=[position[stage]], q1=[lim["q1"]], median=[lim["median"]], q3=[lim["q3"]],
                lowerfence=[inside.min()], upperfence=[inside.max()], width=0.6, boxpoints=False,
                line=dict(color=STAGE_COLORS[stage], width=2), fillcolor=_with_alpha(STAGE_COLORS[stage], 0.12),
                hoverinfo="skip", showlegend=False), row=row, col=col)
        for flagged, name, color, size in [(False, "Época", _with_alpha(INK_MUTED, 0.35), 4),
                                           (True, "Marcada por Tukey", INK, 6)]:
            pts = part[part["is_outlier"] == flagged]
            fig.add_trace(go.Scattergl(
                x=pts["stage"].map(position) + rng.uniform(-0.22, 0.22, len(pts)), y=pts["value"],
                mode="markers", marker=dict(color=color, size=size), name=name,
                legendgroup=name, showlegend=(k == 0),
                customdata=pts[["stage", "epoch_number"]],
                hovertemplate="%{customdata[0]} · época %{customdata[1]}<br>%{y:.3f}<extra>" + name + "</extra>"),
                row=row, col=col)
        fig.update_xaxes(tickvals=list(position.values()), ticktext=STAGE_ORDER, row=row, col=col)
    fig = _style(fig, f"Outliers de Tukey por variable · {recording_id} {channel}", height=660)
    fig.update_layout(margin=dict(t=110), legend=dict(y=1.1))
    fig.update_annotations(font=dict(size=12, color=INK_SECONDARY))
    return fig


def sigma_vs_age(subjects: pd.DataFrame, metric: str = "sigma_rel", stage: str = "N2") -> go.Figure:
    """¿Cambia la métrica con la edad? Un punto por sujeto y canal (consulta n2_by_subject)."""
    fig = go.Figure()
    for channel, group in subjects.groupby("channel"):
        fig.add_trace(go.Scatter(
            x=group["age"], y=group[metric], mode="markers", name=channel, customdata=group["subject_id"],
            marker=dict(size=11, color=CHANNEL_INK.get(channel, INK), line=dict(color=SURFACE, width=2)),
            hovertemplate="Sujeto %{customdata}<br>%{x} años<br>%{y:.3f}<extra>" + channel + "</extra>"))
    fig.update_xaxes(title="Edad [años]")
    fig.update_yaxes(title=METRIC_LABELS.get(metric, metric), rangemode="tozero")
    return _style(fig, f"{METRIC_LABELS.get(metric, metric)} en {stage} según la edad de cada sujeto", height=420)


def cube_figure(cube: pd.DataFrame, metric: str = "sigma_rel", highlight: str = "N2") -> go.Figure:
    """¿Cómo se organiza el almacén? El cubo etapa × grupo etario × canal, con valores reales.

    Proyección isométrica dibujada en 2D: la cara frontal es el canal Fpz-Cz, la superior
    y la lateral muestran la profundidad (Pz-Oz). Es un esquema del modelo, no un gráfico
    para comparar valores: el corte `highlight` se resalta y el resto queda en gris.
    """
    stages = [s for s in STAGE_ORDER if s in set(cube["stage_code"])]
    ages = sorted(cube["age_group"].unique(), key=["<40", "40-64", "65+"].index)
    channels = sorted(cube["channel"].unique())
    values = cube.set_index(["stage_code", "age_group", "channel"])[metric]
    dx, dy = 0.55, 0.32                                  # desplazamiento por unidad de profundidad
    base, accent, line = "#ecebe6", "#2a78d6", SURFACE
    fig = go.Figure()

    def cell(xs, ys, color, hover=None):
        fig.add_trace(go.Scatter(x=xs + xs[:1], y=ys + ys[:1], mode="lines", fill="toself", fillcolor=color,
                                 line=dict(color=line, width=2), hoverinfo="text" if hover else "skip",
                                 text=hover, hoveron="fills", showlegend=False))

    n_ages = len(ages)
    for i, stage in enumerate(stages):                   # cara frontal: etapa × grupo etario
        for j, age in enumerate(ages):
            top = n_ages - j
            value = values.get((stage, age, channels[0]), np.nan)
            cell([i, i + 1, i + 1, i], [top - 1, top - 1, top, top], accent if stage == highlight else base,
                 f"{stage} · {age} · {channels[0]}<br>{value:.3f}")
            fig.add_annotation(x=i + 0.5, y=top - 0.5, text=f"{value:.3f}", showarrow=False,
                               font=dict(size=12, color="white" if stage == highlight else INK_SECONDARY))
    for i, stage in enumerate(stages):                   # cara superior: etapa × canal
        for k in range(len(channels)):
            x0, y0 = i + k * dx, n_ages + k * dy
            cell([x0, x0 + 1, x0 + 1 + dx, x0 + dx], [y0, y0, y0 + dy, y0 + dy],
                 _with_alpha(accent, 0.75) if stage == highlight else base)
    for j in range(n_ages):                              # cara lateral: grupo etario × canal
        for k in range(len(channels)):
            x0, y0 = len(stages) + k * dx, n_ages - j + k * dy
            cell([x0, x0 + dx, x0 + dx, x0], [y0 - 1, y0 - 1 + dy, y0 + dy, y0], "#dfded8")

    for i, stage in enumerate(stages):
        fig.add_annotation(x=i + 0.5, y=-0.28, text=f"<b>{stage}</b>" if stage == highlight else stage,
                           showarrow=False, font=dict(size=13, color=INK if stage == highlight else INK_SECONDARY))
    for j, age in enumerate(ages):
        fig.add_annotation(x=-0.1, y=n_ages - j - 0.5, text=age, showarrow=False, xanchor="right",
                           font=dict(size=13, color=INK_SECONDARY))
    for k, channel in enumerate(channels):
        fig.add_annotation(x=len(stages) + k * dx + dx + 0.08, y=n_ages + k * dy + dy / 2, text=channel,
                           showarrow=False, xanchor="left", font=dict(size=12, color=INK_SECONDARY))
    fig.add_annotation(x=len(stages) / 2, y=-0.68, text="Etapa", showarrow=False, font=dict(size=12, color=INK_MUTED))
    fig.add_annotation(x=-0.9, y=n_ages / 2, text="Grupo etario", showarrow=False, textangle=-90,
                       font=dict(size=12, color=INK_MUTED))
    fig.update_xaxes(visible=False, range=[-1.2, len(stages) + 2.3])
    fig.update_yaxes(visible=False, range=[-0.9, n_ages + 1.1], scaleanchor="x", scaleratio=1)
    return _style(fig, f"Cubo etapa × grupo etario × canal: {highlight} resaltada", height=460)


def mahalanobis_by_stage(view: pd.DataFrame, recording_id: str, channel: str) -> go.Figure:
    """¿Qué épocas marca la distancia de Mahalanobis? Una caja por etapa, en un registro y canal.

    `view`: salida de quality.mahalanobis_view. La caja va de Q1 a Q3 de la distancia y el
    bigote llega a la última época dentro del límite de Tukey; los puntos negros son las épocas marcadas.
    """
    rng = np.random.default_rng(config.RANDOM_SEED)
    position = {stage: i for i, stage in enumerate(STAGE_ORDER)}
    fig = go.Figure()
    for stage in STAGE_ORDER:
        values = view.loc[view["stage"] == stage, "distance"]
        if values.empty:
            continue
        limit = view.loc[view["stage"] == stage, "limit"].iat[0]
        fig.add_trace(go.Box(
            x=[position[stage]], q1=[values.quantile(0.25)], median=[values.median()], q3=[values.quantile(0.75)],
            lowerfence=[values.min()], upperfence=[values[values <= limit].max()], width=0.6, boxpoints=False,
            line=dict(color=STAGE_COLORS[stage], width=2), fillcolor=_with_alpha(STAGE_COLORS[stage], 0.12),
            hoverinfo="skip", showlegend=False))
    for flagged, name, color, size in [(False, "Época", _with_alpha(INK_MUTED, 0.35), 4),
                                       (True, "Outlier (multivariado)", INK, 6)]:
        pts = view[view["is_stat_outlier"] == flagged]
        fig.add_trace(go.Scattergl(
            x=pts["stage"].map(position) + rng.uniform(-0.22, 0.22, len(pts)), y=pts["distance"],
            mode="markers", marker=dict(color=color, size=size), name=name,
            customdata=pts[["stage", "epoch_number"]],
            hovertemplate="%{customdata[0]} · época %{customdata[1]}<br>distancia %{y:.2f}<extra>" + name + "</extra>"))
    fig.update_xaxes(tickvals=list(position.values()), ticktext=STAGE_ORDER)
    fig.update_yaxes(title="Distancia de Mahalanobis al centro de la etapa")
    return _style(fig, f"Outliers multivariados (Mahalanobis + Tukey) · {recording_id} {channel}", height=460)


def pca_biplot(pca: dict[str, pd.DataFrame], points_per_stage: int = 600) -> go.Figure:
    """¿Qué variables separan a las etapas? Izquierda: épocas en PC1-PC2 y centro de cada etapa.
    Derecha: círculo de correlaciones, el peso de cada variable en cada componente.

    `pca`: salida de multivariate.pca_by_stage. Se dibuja una submuestra fija de épocas por etapa
    (solo para que la figura sea legible) y los ejes cubren del percentil 0,5 al 99,5; los centros
    usan todas las épocas.
    """
    scores, loadings, variance = pca["scores"], pca["loadings"], pca["variance"]
    var = variance["varianza explicada"]
    fig = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42], horizontal_spacing=0.1,
                        subplot_titles=["Épocas y centro de cada etapa", "Peso de cada variable"])
    sample = pd.concat([g.sample(min(len(g), points_per_stage), random_state=config.RANDOM_SEED)
                        for _, g in scores.groupby("stage_code")])
    centers = scores.groupby("stage_code")[["PC1", "PC2"]].mean()
    label_side = {"N1": "bottom center", "REM": "top center"}
    for stage in STAGE_ORDER:
        part = sample[sample["stage_code"] == stage]
        fig.add_trace(go.Scattergl(
            x=part["PC1"], y=part["PC2"], mode="markers", name=stage, legendgroup=stage,
            marker=dict(color=STAGE_COLORS[stage], size=4, opacity=0.3, line=dict(width=0)), hoverinfo="skip"),
            row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[centers.loc[stage, "PC1"]], y=[centers.loc[stage, "PC2"]], mode="markers+text", text=[f"<b>{stage}</b>"],
            textposition=label_side.get(stage, "top center"), textfont=dict(color=INK, size=13),
            legendgroup=stage, showlegend=False,
            marker=dict(color=STAGE_COLORS[stage], size=16, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"Centro de {stage}<br>PC1 %{{x:.2f}} · PC2 %{{y:.2f}}<extra></extra>"), row=1, col=1)
    low, high = scores[["PC1", "PC2"]].quantile(0.005), scores[["PC1", "PC2"]].quantile(0.995)
    fig.update_xaxes(range=[low["PC1"], high["PC1"]], title=f"PC1 ({100 * var.iat[0]:.0f} % de la varianza)",
                     zeroline=True, zerolinecolor=AXIS, row=1, col=1)
    fig.update_yaxes(range=[low["PC2"], high["PC2"]], title=f"PC2 ({100 * var.iat[1]:.0f} % de la varianza)",
                     zeroline=True, zerolinecolor=AXIS, row=1, col=1)

    angle = np.linspace(0, 2 * np.pi, 200)
    fig.add_trace(go.Scatter(x=np.cos(angle), y=np.sin(angle), mode="lines", line=dict(color=AXIS, width=1),
                             hoverinfo="skip", showlegend=False), row=1, col=2)
    labels = {"total_power": "Potencia total", "delta_rel": "Delta rel.", "theta_rel": "Theta rel.",
              "alpha_rel": "Alfa rel.", "sigma_rel": "Sigma rel.", "beta_rel": "Beta rel.",
              "sample_entropy": "Sample Entropy"}
    tips = loadings[["PC1", "PC2"]]
    for variable, (pc1, pc2) in tips.iterrows():
        fig.add_annotation(x=pc1, y=pc2, ax=0, ay=0, xref="x2", yref="y2", axref="x2", ayref="y2",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5, arrowcolor=INK_SECONDARY)
        # Si hay flechas que terminan cerca, la de mayor PC2 lleva la etiqueta arriba y la de menor, abajo.
        near = tips[np.hypot(tips["PC1"] - pc1, tips["PC2"] - pc2) < 0.25]
        yanchor = ("middle" if len(near) == 1 else "bottom" if pc2 == near["PC2"].max()
                   else "top" if pc2 == near["PC2"].min() else "middle")
        fig.add_annotation(x=pc1, y=pc2, xref="x2", yref="y2", text=labels.get(variable, variable), showarrow=False,
                           xanchor="right" if pc1 < 0 else "left", yanchor=yanchor, xshift=-6 if pc1 < 0 else 6,
                           font=dict(size=11, color=INK))
    fig.update_xaxes(range=[-1.6, 1.6], title="PC1", zeroline=True, zerolinecolor=AXIS, row=1, col=2)
    fig.update_yaxes(range=[-1.15, 1.15], title="PC2", zeroline=True, zerolinecolor=AXIS,
                     scaleanchor="x2", scaleratio=1, row=1, col=2)
    fig = _style(fig, "PCA de las features por etapa de sueño", height=560)
    fig.update_layout(margin=dict(t=120), legend=dict(y=1.12))
    fig.update_annotations(selector=dict(text="Épocas y centro de cada etapa"), font=dict(size=12, color=INK_SECONDARY))
    fig.update_annotations(selector=dict(text="Peso de cada variable"), font=dict(size=12, color=INK_SECONDARY))
    return fig


def pca_scree(variance: pd.DataFrame) -> go.Figure:
    """¿Cuántas componentes retener? Izquierda: autovalor por componente (codo y criterio de Kaiser).
    Derecha: varianza explicada acumulada.

    `variance`: tabla `variance` de multivariate.pca_by_stage.
    """
    components = list(variance.index)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Autovalor por componente", "Varianza explicada acumulada"])
    fig.add_trace(go.Scatter(
        x=components, y=variance["autovalor"], mode="lines+markers", name="Autovalor",
        line=dict(color=STAGE_COLORS["N2"], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
        hovertemplate="%{x}: autovalor %{y:.2f}<extra></extra>", showlegend=False), row=1, col=1)
    fig.add_hline(y=1, line=dict(color=INK_MUTED, width=1.5, dash="dash"), row=1, col=1,
                  annotation_text="Kaiser: autovalor = 1", annotation_position="top right",
                  annotation_font=dict(size=11, color=INK_SECONDARY))
    fig.add_trace(go.Scatter(
        x=components, y=100 * variance["varianza acumulada"], mode="lines+markers", name="Acumulada",
        line=dict(color=STAGE_COLORS["N3"], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
        text=[f"{100 * v:.0f} %" for v in variance["varianza acumulada"]],
        textposition=["bottom right"] * (len(components) - 1) + ["bottom left"],
        hovertemplate="%{x}: %{y:.1f} % acumulado<extra></extra>", showlegend=False), row=1, col=2)
    fig.data[-1].mode = "lines+markers+text"
    fig.update_yaxes(title="Autovalor", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title="Varianza acumulada [%]", range=[0, 105], row=1, col=2)
    fig = _style(fig, "Elección de la cantidad de componentes", height=400)
    fig.update_annotations(font=dict(size=12, color=INK_SECONDARY))
    return fig
