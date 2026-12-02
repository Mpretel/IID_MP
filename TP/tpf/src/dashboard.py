"""Dashboard Streamlit: dinámica espectral y complejidad del EEG por etapa de sueño.

Lee exclusivamente el Data Warehouse (data/database/sleep_dw.sqlite), nunca los EDF.

Ejecutar desde la carpeta del trabajo (TP/tpf):
    streamlit run src/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permite `import src` con `streamlit run`

from src import config, plots, queries  # noqa: E402

st.set_page_config(page_title="EEG de sueño", layout="wide")


@st.cache_data(show_spinner="Leyendo el Data Warehouse...")
def load_data(db_mtime: float) -> pd.DataFrame:
    """Observaciones (época × canal) del DW. `db_mtime` invalida el caché si la base cambia."""
    return queries.load_observations()


def relative_power_table(obs: pd.DataFrame) -> pd.DataFrame:
    """Potencia relativa media por etapa y canal, con la misma forma que la consulta SQL."""
    cols = {f"{band}_rel": band for band in plots.BANDS}
    return (obs.groupby(["stage_code", "channel"], as_index=False)[list(cols)].mean()
            .rename(columns=cols))


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
if not config.DW_DB_PATH.exists():
    st.error("No se encontró `data/database/sleep_dw.sqlite`. Ejecutá primero el notebook "
             "`notebooks/TP_final.ipynb` (o el pipeline) para generar las bases.")
    st.stop()

obs = load_data(config.DW_DB_PATH.stat().st_mtime)
# La noche sale del nombre del registro, SC4ssN (ss = sujeto, N = noche): SC4041 es la noche 1 del sujeto 4.
obs = obs.assign(night=obs["recording_id"].str[-1].astype(int))

# ---------------------------------------------------------------------------
# Filtros (barra lateral)
# ---------------------------------------------------------------------------
st.sidebar.header("Filtros")
age_groups = [g for g in ["<40", "40-64", "65+"] if g in set(obs["age_group"])]
chosen_ages = st.sidebar.multiselect("Grupo etario", age_groups, default=age_groups)
subjects = sorted(obs.loc[obs["age_group"].isin(chosen_ages), "subject_id"].unique())
chosen_subjects = st.sidebar.multiselect("Sujeto", subjects, default=subjects,
                                         format_func=lambda s: f"Sujeto {s}")
night = st.sidebar.radio("Noche", ["Ambas", "Noche 1", "Noche 2"], horizontal=True)
chosen_nights = [1, 2] if night == "Ambas" else [int(night[-1])]
all_channels = sorted(obs["channel"].unique())
channel_choice = st.sidebar.radio("Canal", ["Ambos"] + all_channels, horizontal=True)
chosen_channels = all_channels if channel_choice == "Ambos" else [channel_choice]
chosen_stages = st.sidebar.multiselect("Etapas de sueño", plots.STAGE_ORDER, default=plots.STAGE_ORDER)
include_artifacts = st.sidebar.checkbox("Incluir épocas marcadas como artefacto", value=False)
st.sidebar.caption(f"Artefactos: ≥ {config.ARTIFACT_MIN_CLIPPED_SAMPLES} muestras saturadas, "
                   f"señal plana (SD < {config.ARTIFACT_MIN_STD_UV} µV) o valores no finitos.")
include_outliers = st.sidebar.checkbox("Incluir outliers", value=True)
st.sidebar.caption("Outliers: épocas cuya distancia de Mahalanobis al centro de su registro, canal y etapa, "
                   "con 7 métricas, supera Q3 + 1,5·IQR. El análisis las incluye; desmarcar permite ver cuánto cambian los resultados.")

selection = obs[obs["subject_id"].isin(chosen_subjects) & obs["night"].isin(chosen_nights)
                & obs["channel"].isin(chosen_channels)]
base = selection
if not include_artifacts:
    base = base[~base["is_artifact"]]
if not include_outliers:
    base = base[~base["is_stat_outlier"]]
data = base[base["stage_code"].isin(chosen_stages)]

# ---------------------------------------------------------------------------
# Encabezado e indicadores
# ---------------------------------------------------------------------------
st.title("Complejidad y actividad espectral del EEG a través de las etapas del sueño")
st.markdown("En toda la muestra, **el EEG se vuelve más regular a medida que el sueño NREM se profundiza**, y "
            "**la potencia sigma de N2 es menor a mayor edad**. Datos: Sleep-EDF Expanded (PhysioNet), épocas de 30 s, "
            "18 sujetos de 26 a 101 años. Los resultados son descriptivos.")

if data.empty:
    st.warning("No hay observaciones para la combinación de filtros elegida.")
    st.stop()

# Con ambos canales cada época aparece dos veces: las épocas y las horas se cuentan una sola vez.
n_epochs = len(data[["recording_id", "epoch_number"]].drop_duplicates())
in_channel = "" if len(chosen_channels) > 1 else f" en {chosen_channels[0]}"
k1, k2, k3, k4 = st.columns(4)
k1.metric("Épocas" + in_channel + ("" if include_artifacts else ", sin artefactos"), f"{n_epochs:,}".replace(",", "."))
k2.metric("Registros", data["recording_id"].nunique())
k3.metric("Horas", f"{n_epochs * config.EPOCH_DURATION_S / 3600:.1f}".replace(".", ","))
k4.metric("Épocas con artefacto" + in_channel, f"{100 * selection['is_artifact'].mean():.1f} %".replace(".", ","))

# ---------------------------------------------------------------------------
# Pregunta 1: etapas
# ---------------------------------------------------------------------------
st.header("Pregunta 1 · Cuanto más profundo el sueño NREM, más regular el EEG")
st.caption("¿Cómo varían la complejidad y la actividad espectral del EEG entre las etapas de sueño?")

st.plotly_chart(plots.metric_by_stage(data, "sample_entropy"), width="stretch", theme=None)
st.caption("Sample Entropy mide la impredecibilidad temporal de la señal: cuanto más baja, más regular es el EEG.")

st.subheader("La potencia se concentra en delta al llegar a N3")
rel = relative_power_table(data)
for channel in chosen_channels:
    st.plotly_chart(plots.band_power_by_stage(rel, channel), width="stretch", theme=None)
for column, channel in zip(st.columns(len(chosen_channels)), chosen_channels):
    column.plotly_chart(plots.stage_band_heatmap(rel, channel), width="stretch", theme=None)

st.subheader("Más delta, menos complejidad")
for column, channel in zip(st.columns(len(chosen_channels)), chosen_channels):
    column.plotly_chart(plots.delta_vs_entropy(data, channel), width="stretch", theme=None)
st.caption("Asociación descriptiva, no causal: ambas variables dependen de la etapa de sueño. "
           "Las diferencias observadas no implican significancia estadística.")

# ---------------------------------------------------------------------------
# Pregunta 2: edad
# ---------------------------------------------------------------------------
st.header("Pregunta 2 · Con la edad cae la actividad sigma de N2")
st.caption("¿Cómo difiere la potencia sigma en N2 entre personas de distintas edades? Cada punto es un sujeto. Elegí otra etapa o métrica para "
           "hacer otro corte del cubo.")
s1, s2 = st.columns(2)
chosen_stage = s1.selectbox("Etapa", plots.STAGE_ORDER, index=plots.STAGE_ORDER.index("N2"))
chosen_metric = s2.selectbox("Métrica", ["sigma_rel", "delta_rel", "sample_entropy"],
                            format_func=lambda m: plots.METRIC_LABELS.get(m, m))
by_subject = (base[base["stage_code"] == chosen_stage]
              .groupby(["subject_id", "age", "channel"], as_index=False)[chosen_metric].mean())
if by_subject.empty:
    st.info("La selección no tiene épocas de esta etapa.")
else:
    st.plotly_chart(plots.sigma_vs_age(by_subject, chosen_metric, chosen_stage), width="stretch", theme=None)
st.caption("Son 18 sujetos: es una tendencia descriptiva, no una estimación del efecto de la edad.")

st.subheader("Cómo se distribuye la noche")
hyp_recording = st.selectbox("Registro para el hipnograma", sorted(base["recording_id"].unique()))
st.plotly_chart(plots.hypnogram(base, hyp_recording), width="stretch", theme=None)

with st.expander("Ver datos filtrados"):
    st.dataframe(data, width="stretch", hide_index=True)
