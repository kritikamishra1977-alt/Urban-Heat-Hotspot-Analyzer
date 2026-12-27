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

CITIES = ["Delhi", "Lucknow", "Pune", "Kolkata"]


# ---------- READ TIFF DATA ----------

def read_tiff(file):
    data = np.asarray(
        tifffile.imread(file),
        dtype=np.float64
    )

    data[~np.isfinite(data)] = np.nan

    if data.ndim == 2:
        data = data[:, :, np.newaxis]

    elif data.ndim == 3:
        if data.shape[-1] > 100 and data.shape[0] <= 24:
            data = np.moveaxis(data, 0, -1)

    else:
        raise ValueError(
            "TIFF must contain 2D or 3D raster data."
        )

    valid = [
        i for i in range(data.shape[-1])
        if np.isfinite(data[:, :, i]).any()
    ]

    if not valid:
        raise ValueError(
            "No valid numerical data found."
        )

    return data[:, :, valid]


# ---------- AUTOMATIC CITY DATASET DETECTION ----------

def normalize(text):
    return "".join(
        ch.lower() for ch in str(text)
        if ch.isalnum()
    )


def find_file(city, period):

    if not DATA_DIR.exists():
        return None

    city_key = normalize(city)

    candidates = []

    for file in DATA_DIR.rglob("*"):

        if not file.is_file():
            continue

        if file.suffix.lower() not in (".tif", ".tiff"):
            continue

        relative_parts = file.relative_to(
            DATA_DIR
        ).parts

        normalized_parts = [
            normalize(part) for part in relative_parts
        ]

        # Check city name in folder or filename
        city_found = any(
            city_key in part
            for part in normalized_parts
        )

        if not city_found:
            continue

        # Check daytime or nighttime
        if period == "Daytime":

            period_found = any(
                "daytime" in part or part == "day"
                for part in normalized_parts
            )

        else:

            period_found = any(
                "nighttime" in part or part == "night"
                for part in normalized_parts
            )

        if period_found:
            candidates.append(file)

    return sorted(candidates)[0] if candidates else None


# ---------- LOAD DATA ----------

@st.cache_data(show_spinner="Loading satellite dataset...")
def load_data(file_path):
    return read_tiff(str(file_path))


# ---------- STATISTICS ----------

def get_stats(array, percentile):

    valid = array[np.isfinite(array)]

    if valid.size == 0:
        return None

    threshold = np.percentile(
        valid, percentile
    )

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

    image = ax.imshow(
        array,
        cmap="inferno"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Dataset intensity"
    )

    mask = (
        np.isfinite(array) &
        (array >= threshold)
    )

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


# ---------- CITY SELECTION ----------

st.sidebar.header("Analysis Settings")

st.sidebar.subheader("Select City")

selected_city = st.sidebar.selectbox(
    "Choose your city",
    CITIES
)

st.sidebar.caption(
    f"Currently selected: {selected_city}"
)


# ---------- HOTSPOT SETTINGS ----------

percentile = st.sidebar.slider(
    "Hotspot threshold percentile",
    70, 99, 90
)

st.sidebar.caption(
    "Higher percentile = stricter selection "
    "of high-intensity pixels."
)


# ---------- AUTOMATIC DATASET LOADING ----------

st.subheader("1. City Dataset")

day_file = find_file(
    selected_city,
    "Daytime"
)

night_file = find_file(
    selected_city,
    "Nighttime"
)

datasets = {}
errors = []

for name, file in [
    ("Daytime", day_file),
    ("Nighttime", night_file)
]:

    if file is None:
        continue

    try:
        datasets[name] = load_data(str(file))

    except Exception as error:
        errors.append(f"{name}: {error}")


for error in errors:
    st.error(error)


if not datasets:

    st.warning(
        f"No readable TIFF dataset found for {selected_city}. "
        "Please check the Data folder and filenames."
    )

    st.stop()


available = list(datasets.keys())

st.success(
    f"{selected_city} dataset loaded successfully!"
)

st.caption(
    "Datasets are automatically loaded from the project Data folder."
)


# ---------- SELECT DAY OR NIGHT ----------

st.subheader("2. Select Analysis Type")

selected_name = st.selectbox(
    "Choose dataset",
    available,
    format_func=lambda x: (
        "☀️ Daytime" if x == "Daytime"
        else "🌙 Nighttime"
    )
)

selected_data = datasets[selected_name]


# ---------- LAYER SELECTION ----------

st.subheader("3. Select Raster Layer")

layer_index = st.selectbox(
    "Select Layer",
    range(selected_data.shape[-1]),
    format_func=lambda i: f"Layer {i + 1}"
)

current_layer = selected_data[:, :, layer_index]

stats = get_stats(
    current_layer,
    percentile
)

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

st.subheader("4. Heat Intensity Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Average Intensity",
    f"{stats['mean']:.3f}"
)

c2.metric(
    "Maximum Intensity",
    f"{stats['maximum']:.3f}"
)

c3.metric(
    "Hotspot Pixels",
    f"{stats['count']:,}"
)

c4.metric(
    "Hotspot Percentage",
    f"{stats['percentage']:.2f}%"
)

st.caption(
    f"{percentile}th-percentile threshold: "
    f"{stats['threshold']:.3f}. "
    "Values retain the dataset's original units."
)


# ---------- HEATMAP ----------

st.subheader("5. Heatmap and Hotspot Detection")

show_heatmap(
    current_layer,
    f"{selected_city} - {selected_name}: "
    f"Layer {layer_index + 1}",
    stats["threshold"]
)

st.caption(
    "Cyan outlines indicate pixels at or above "
    "the selected intensity threshold."
)


# ---------- HISTORICAL TRENDS ----------

st.subheader("6. Historical Trend Analysis")

if selected_data.shape[-1] >= 2:

    means = []
    maxima = []
    percentages = []

    for i in range(selected_data.shape[-1]):

        result = get_stats(
            selected_data[:, :, i],
            percentile
        )

        if result is None:

            means.append(np.nan)
            maxima.append(np.nan)
            percentages.append(np.nan)

        else:

            means.append(result["mean"])
            maxima.append(result["maximum"])
            percentages.append(result["percentage"])

    source = (
        day_file
        if selected_name == "Daytime"
        else night_file
    )

    filename = source.name if source else ""

    if (
        "2013" in filename
        and "2024" in filename
        and len(means) == 12
    ):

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

    st.dataframe(
        trend_df,
        use_container_width=True
    )

    st.download_button(
        "Download Trend Analysis CSV",

        trend_df.to_csv(
            index=False
        ).encode("utf-8"),

        f"{selected_city}_urban_heat_trend.csv",

        "text/csv"
    )

else:

    st.info(
        "Historical trends require multiple valid layers."
    )


# ---------- DAY-NIGHT COMPARISON ----------

st.subheader("7. Daytime vs Nighttime Comparison")

if (
    "Daytime" in datasets
    and "Nighttime" in datasets
):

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

        day_stats = get_stats(
            day_map,
            percentile
        )

        night_stats = get_stats(
            night_map,
            percentile
        )

        left, right = st.columns(2)

        with left:

            st.metric(
                "Daytime Average",
                f"{day_stats['mean']:.3f}"
            )

            show_heatmap(
                day_map,
                f"{selected_city} - Daytime",
                day_stats["threshold"]
            )

        with right:

            st.metric(
                "Nighttime Average",
                f"{night_stats['mean']:.3f}"
            )

            show_heatmap(
                night_map,
                f"{selected_city} - Nighttime",
                night_stats["threshold"]
            )

        st.caption(
            "Compare the two averages and heatmaps "
            "to explore day and night intensity differences."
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

st.subheader("8. Automatic Insights")

valid_count = int(
    np.isfinite(current_layer).sum()
)

total_pixels = current_layer.size

st.write(
    f"- Selected city: {selected_city}"
)

st.write(
    f"- Selected analysis: {selected_name}"
)

st.write(
    f"- Total pixel positions: {total_pixels:,}"
)

st.write(
    f"- Valid pixels: {valid_count:,}"
)

st.write(
    f"- Average intensity: {stats['mean']:.3f}"
)

st.write(
    f"- Maximum intensity: {stats['maximum']:.3f}"
)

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