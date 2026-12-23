import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tifffile
import pandas as pd
from pathlib import Path

# ---------- PAGE SETTINGS ----------

st.set_page_config(
    page_title="Urban Heat Hotspot Analyzer",
    page_icon="🌡️",
    layout="wide"
)

st.title("Urban Heat Hotspot Analyzer")
st.caption(
    "Historical Trends | Hotspot Detection | "
    "Day-Night Comparison | Automatic Insights"
)

DATA_DIR = Path(__file__).parent / "Data"


# ---------- READ TIFF DATA ----------

def read_tiff(file):
    data = np.asarray(tifffile.imread(file), dtype=np.float64)
    data[~np.isfinite(data)] = np.nan

    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    elif data.ndim == 3:
        if data.shape[-1] > 100 and data.shape[0] <= 24:
            data = np.moveaxis(data, 0, -1)
    else:
        raise ValueError("TIFF must contain 2D or 3D raster data.")

    valid = [
        i for i in range(data.shape[-1])
        if np.isfinite(data[:, :, i]).any()
    ]

    if not valid:
        raise ValueError("No valid numerical data found.")

    return data[:, :, valid]


def find_file(keyword):
    if DATA_DIR.exists():
        for file in DATA_DIR.iterdir():
            if (
                file.suffix.lower() in (".tif", ".tiff")
                and keyword in file.name.lower()
            ):
                return file
    return None


# ---------- STATISTICS ----------

def get_stats(array, percentile):
    valid = array[np.isfinite(array)]

    if valid.size == 0:
        return None

    threshold = np.percentile(valid, percentile)
    count = int(np.sum(valid >= threshold))

    return {
        "mean": float(np.mean(valid)),
        "maximum": float(np.max(valid)),
        "threshold": float(threshold),
        "count": count,
        "percentage": count / valid.size * 100
    }


# ---------- HEATMAP ----------

def show_heatmap(array, title, threshold):
    fig, ax = plt.subplots(figsize=(7, 4))

    image = ax.imshow(array, cmap="inferno")
    fig.colorbar(image, ax=ax, label="Dataset intensity")

    mask = np.isfinite(array) & (array >= threshold)

    if mask.any():
        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors="cyan",
            linewidths=0.7
        )

    ax.set_title(title)
    ax.set_xlabel("Column (pixel index)")
    ax.set_ylabel("Row (pixel index)")
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ---------- SETTINGS ----------

st.sidebar.header("Analysis Settings")

percentile = st.sidebar.slider(
    "Hotspot threshold percentile",
    70, 99, 90
)

st.sidebar.caption(
    "Higher percentile = stricter selection "
    "of high-intensity pixels."
)


# ---------- DATASET SELECTION ----------

st.subheader("1. Select Dataset")

day_file = find_file("daytime")
night_file = find_file("nighttime")

uploaded_day = st.file_uploader(
    "Upload daytime TIFF",
    type=["tif", "tiff"],
    key="day"
)

uploaded_night = st.file_uploader(
    "Upload nighttime TIFF",
    type=["tif", "tiff"],
    key="night"
)


def load_data(uploaded, local):
    source = uploaded if uploaded is not None else local

    if source is None:
        return None

    return read_tiff(source)


datasets = {}
errors = []

for name, uploaded, local in [
    ("Daytime", uploaded_day, day_file),
    ("Nighttime", uploaded_night, night_file)
]:
    try:
        result = load_data(uploaded, local)
        if result is not None:
            datasets[name] = result
    except Exception as error:
        errors.append(f"{name}: {error}")

for error in errors:
    st.error(error)

if not datasets:
    st.warning(
        "No readable TIFF found. Add files to the Data folder "
        "or upload them above."
    )
    st.stop()

st.caption(
    "Without an upload, the app searches the Data folder "
    "for daytime and nighttime TIFF filenames."
)


# ---------- LAYER SELECTION ----------

st.subheader("2. Select Raster Layer")

selected_name = st.selectbox("Dataset", list(datasets.keys()))
selected_data = datasets[selected_name]

layer_index = st.selectbox(
    "Layer",
    range(selected_data.shape[-1]),
    format_func=lambda i: f"Layer {i + 1}"
)

current_layer = selected_data[:, :, layer_index]
stats = get_stats(current_layer, percentile)

if stats is None:
    st.error("No valid values in this layer.")
    st.stop()

st.write(
    f"Raster shape: {selected_data.shape[0]} rows × "
    f"{selected_data.shape[1]} columns × "
    f"{selected_data.shape[-1]} layers"
)

st.caption(
    "Layer numbers are displayed unless the time information "
    "is confirmed from the dataset."
)


# ---------- INTENSITY SUMMARY ----------

st.subheader("3. Heat Intensity Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Average Intensity", f"{stats['mean']:.3f}")
c2.metric("Maximum Intensity", f"{stats['maximum']:.3f}")
c3.metric("Hotspot Pixels", f"{stats['count']:,}")
c4.metric("Hotspot Percentage", f"{stats['percentage']:.2f}%")

st.caption(
    f"{percentile}th-percentile threshold: "
    f"{stats['threshold']:.3f}. "
    "Values retain the dataset's original units."
)


# ---------- HEATMAP ----------

st.subheader("4. Heatmap and Hotspot Detection")

show_heatmap(
    current_layer,
    f"{selected_name}: Layer {layer_index + 1}",
    stats["threshold"]
)

st.caption(
    "Cyan outlines indicate pixels at or above the selected "
    "intensity threshold."
)


# ---------- HISTORICAL TRENDS ----------

st.subheader("5. Historical Trend Analysis")

if selected_data.shape[-1] >= 2:

    means, maxima, percentages = [], [], []

    for i in range(selected_data.shape[-1]):
        result = get_stats(selected_data[:, :, i], percentile)

        if result is None:
            means.append(np.nan)
            maxima.append(np.nan)
            percentages.append(np.nan)
        else:
            means.append(result["mean"])
            maxima.append(result["maximum"])
            percentages.append(result["percentage"])

    source = (
        (uploaded_day or day_file)
        if selected_name == "Daytime"
        else (uploaded_night or night_file)
    )

    filename = getattr(source, "name", "") if source else ""

    if "2013" in filename and "2024" in filename \
            and len(means) == 12:
        labels = list(range(2013, 2025))
        index_name = "Year"
    else:
        labels = list(range(1, len(means) + 1))
        index_name = "Layer"

    trend_df = pd.DataFrame({
        index_name: labels,
        "Mean Intensity": means,
        "Maximum Intensity": maxima,
        "High-Intensity Pixels (%)": percentages
    })

    st.write("**Average and Maximum Intensity**")
    st.line_chart(
        trend_df.set_index(index_name)[
            ["Mean Intensity", "Maximum Intensity"]
        ]
    )

    st.dataframe(trend_df, use_container_width=True)

    st.download_button(
        "Download Trend Analysis CSV",
        trend_df.to_csv(index=False).encode("utf-8"),
        "urban_heat_trend.csv",
        "text/csv"
    )

else:
    st.info("Historical trends require multiple valid layers.")


# ---------- DAY-NIGHT COMPARISON ----------

st.subheader("6. Daytime vs Nighttime")

if "Daytime" in datasets and "Nighttime" in datasets:

    day_data = datasets["Daytime"]
    night_data = datasets["Nighttime"]

    if day_data.shape[:2] == night_data.shape[:2]:

        left, right = st.columns(2)

        with left:
            day_layer = st.selectbox(
                "Daytime layer",
                range(day_data.shape[-1]),
                key="day_layer"
            )

        with right:
            night_layer = st.selectbox(
                "Nighttime layer",
                range(night_data.shape[-1]),
                key="night_layer"
            )

        day_map = day_data[:, :, day_layer]
        night_map = night_data[:, :, night_layer]

        day_stats = get_stats(day_map, percentile)
        night_stats = get_stats(night_map, percentile)

        left, right = st.columns(2)

        with left:
            st.metric(
                "Daytime Average",
                f"{day_stats['mean']:.3f}"
            )
            show_heatmap(
                day_map, "Daytime Intensity",
                day_stats["threshold"]
            )

        with right:
            st.metric(
                "Nighttime Average",
                f"{night_stats['mean']:.3f}"
            )
            show_heatmap(
                night_map, "Nighttime Intensity",
                night_stats["threshold"]
            )

        st.caption(
            "Compare the two averages and heatmaps to explore "
            "differences in day and night intensity."
        )

    else:
        st.info(
            "The two datasets have different spatial dimensions. "
            "Direct comparison is unavailable."
        )

else:
    st.info(
        "Both daytime and nighttime TIFF files are needed "
        "for this comparison."
    )


# ---------- AUTOMATIC INSIGHTS ----------

st.subheader("7. Automatic Insights")

valid_count = int(np.isfinite(current_layer).sum())
total_pixels = current_layer.size

st.write(f"- Total pixel positions: {total_pixels:,}")
st.write(f"- Valid pixels: {valid_count:,}")
st.write(f"- Average intensity: {stats['mean']:.3f}")
st.write(f"- Maximum intensity: {stats['maximum']:.3f}")
st.write(
    f"- {stats['count']:,} pixels "
    f"({stats['percentage']:.2f}%) meet the selected "
    f"{percentile}th-percentile threshold."
)

st.info(
    "This dashboard analyses existing satellite-derived "
    "surface heat-intensity data. It does not directly "
    "measure ground-level air temperature."
)