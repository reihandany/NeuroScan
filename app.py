import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "saved_models" / "Skenario1_MobileNetV2_NoAug_best.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)

SCENARIOS = [
    (
        "Skenario1_MobileNetV2_NoAug_best_report.txt",
        "MobileNetV2 tanpa augmentasi",
    ),
    (
        "Skenario2_MobileNetV2_Aug_best_report.txt",
        "MobileNetV2 dengan augmentasi",
    ),
    (
        "Skenario3_EfficientNetB0_NoAug_best_report.txt",
        "EfficientNetB0 tanpa augmentasi",
    ),
    (
        "Skenario4_EfficientNetB0_Aug_best_report.txt",
        "EfficientNetB0 dengan augmentasi",
    ),
]

MODEL_SCENARIO_NAMES = {
    "Skenario1_MobileNetV2_NoAug_best": "MobileNetV2 tanpa augmentasi",
    "Skenario2_MobileNetV2_Aug_best": "MobileNetV2 dengan augmentasi",
    "Skenario3_EfficientNetB0_NoAug_best": "EfficientNetB0 tanpa augmentasi",
    "Skenario4_EfficientNetB0_Aug_best": "EfficientNetB0 dengan augmentasi",
}

CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "Tidak ada tumor",
    "pituitary": "Pituitary",
}


def load_class_names():
    with CLASS_NAMES_PATH.open(encoding="utf-8") as file:
        class_mapping = json.load(file)

    expected_indices = {str(index) for index in range(4)}
    if not isinstance(class_mapping, dict) or set(class_mapping) != expected_indices:
        raise ValueError("class_names.json harus memetakan indeks 0 sampai 3.")

    class_names = [class_mapping[str(index)] for index in range(4)]
    if len(set(class_names)) != len(class_names):
        raise ValueError("Setiap indeks harus memiliki nama kelas yang unik.")
    return class_names


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def read_comparison_data():
    sources = (
        BASE_DIR / "hasil_evaluasi_4_skenario.csv",
        BASE_DIR / "results" / "test_summary.csv",
    )
    for source in sources:
        if not source.is_file():
            continue

        data = pd.read_csv(source)
        if "Skenario" not in data.columns and "model" in data.columns:
            data["Skenario"] = data["model"].map(
                lambda name: MODEL_SCENARIO_NAMES.get(Path(str(name)).stem, str(name))
            )
        elif "Skenario" not in data.columns:
            raise ValueError(f"Kolom skenario/model tidak ditemukan di {source.name}.")

        metric_columns = [
            column
            for column in data.select_dtypes(include="number").columns
            if data[column].notna().any()
        ]
        if not metric_columns:
            raise ValueError(f"Tidak ada kolom metrik numerik di {source.name}.")
        return data, source, metric_columns

    return None, None, []


def read_classification_report(report_text):
    row_pattern = re.compile(
        r"^\s*(glioma|meningioma|no_tumor|pituitary|macro avg|weighted avg)"
        r"\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$",
        re.MULTILINE,
    )
    rows = [
        {
            "Kelas": match.group(1),
            "Precision": float(match.group(2)),
            "Recall": float(match.group(3)),
            "F1-score": float(match.group(4)),
            "Support": int(match.group(5)),
        }
        for match in row_pattern.finditer(report_text)
    ]
    return pd.DataFrame(rows)


def normalize_probabilities(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Model menghasilkan nilai prediksi yang tidak valid.")

    total = float(values.sum())
    if np.all((values >= 0) & (values <= 1)) and np.isclose(total, 1.0):
        return values

    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def render_results():
    st.markdown(
        '<div class="section-heading"><span class="eyebrow">ANALISIS MODEL</span>'
        '<h2>Perbandingan performa</h2></div>',
        unsafe_allow_html=True,
    )
    try:
        comparison, source, metric_columns = read_comparison_data()
    except (OSError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Gagal membaca data evaluasi: {error}")
        return

    if comparison is None:
        st.warning(
            "File hasil_evaluasi_4_skenario.csv atau results/test_summary.csv "
            "belum tersedia."
        )
    else:
        st.caption(f"Sumber data: {source.relative_to(BASE_DIR)}")
        if "Accuracy" in comparison.columns:
            best_row = comparison.loc[comparison["Accuracy"].idxmax()]
            summary_columns = st.columns(3)
            summary_columns[0].metric(
                "Model terbaik",
                str(best_row["Skenario"]).replace("MobileNetV2 ", "MobileNetV2 "),
            )
            summary_columns[1].metric(
                "Akurasi tertinggi",
                f"{float(best_row['Accuracy']):.2%}",
            )
            if "F1_macro" in comparison.columns:
                summary_columns[2].metric(
                    "F1 macro tertinggi",
                    f"{float(comparison['F1_macro'].max()):.2%}",
                )
        display_data = comparison.rename(
            columns={
                "Accuracy": "Akurasi",
                "Precision_macro": "Precision macro",
                "Recall_macro": "Recall macro",
                "F1_macro": "F1 macro",
                "AUC_macro_ovr": "AUC macro OvR",
                "test_loss": "Test loss",
                "test_accuracy": "Akurasi",
            }
        )
        st.dataframe(display_data, width="stretch", hide_index=True)

        metric_labels = {
            "Accuracy": "Akurasi",
            "Precision_macro": "Precision macro",
            "Recall_macro": "Recall macro",
            "F1_macro": "F1 macro",
            "AUC_macro_ovr": "AUC macro OvR",
            "test_loss": "Test loss",
            "test_accuracy": "Akurasi",
        }
        selected_metric = st.selectbox(
            "Metrik pada grafik",
            metric_columns,
            format_func=lambda metric: metric_labels.get(metric, metric),
        )
        chart = px.bar(
            comparison,
            x="Skenario",
            y=selected_metric,
            text=selected_metric,
            title=f"Perbandingan {metric_labels.get(selected_metric, selected_metric)}",
            labels={
                "Skenario": "Skenario",
                selected_metric: metric_labels.get(selected_metric, selected_metric),
            },
            color="Skenario",
            color_discrete_sequence=["#6366f1", "#14b8a6", "#f59e0b", "#ec4899"],
        )
        chart.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        if "loss" not in selected_metric.lower():
            chart.update_layout(yaxis_range=[0, 1])
        chart.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font={"family": "Manrope", "color": "#334155"},
            title_font={"size": 18, "color": "#16243a"},
            legend={"orientation": "h", "y": -0.25},
            margin={"l": 20, "r": 20, "t": 70, "b": 80},
        )
        st.plotly_chart(chart, width="stretch")

    st.markdown(
        '<div class="section-heading"><span class="eyebrow">LAPORAN</span>'
        '<h2>Detail klasifikasi</h2></div>',
        unsafe_allow_html=True,
    )
    for report_name, scenario_name in SCENARIOS:
        report_path = BASE_DIR / "results" / report_name
        with st.expander(scenario_name):
            if not report_path.is_file():
                st.warning(f"Laporan belum ditemukan: {report_path.name}")
                continue

            try:
                report_text = report_path.read_text(encoding="utf-8")
            except OSError as error:
                st.error(f"Gagal membaca {report_path.name}: {error}")
                continue

            accuracy_match = re.search(r"Test Accuracy:\s*([0-9.]+)", report_text)
            loss_match = re.search(r"Test Loss:\s*([0-9.]+)", report_text)
            metrics = st.columns(2)
            if accuracy_match:
                metrics[0].metric(
                    "Test accuracy", f"{float(accuracy_match.group(1)):.4f}"
                )
            if loss_match:
                metrics[1].metric("Test loss", f"{float(loss_match.group(1)):.4f}")

            report_table = read_classification_report(report_text)
            if not report_table.empty:
                report_table["Kelas"] = report_table["Kelas"].replace(
                    CLASS_DISPLAY_NAMES
                )
                st.dataframe(report_table, width="stretch", hide_index=True)

            confusion_matrix = re.search(
                r"Confusion Matrix:\s*(\[\[.*?\]\])", report_text, re.DOTALL
            )
            if confusion_matrix:
                st.code("Confusion matrix:\n" + confusion_matrix.group(1))


def render_prediction(class_names):
    st.markdown(
        '<div class="section-heading"><span class="eyebrow">AI DIAGNOSTIK</span>'
        '<h2>Prediksi citra MRI</h2></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="model-note"><span class="pulse-dot"></span>'
        '<div><strong>Model aktif</strong><small>MobileNetV2 • Tanpa augmentasi</small></div></div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Pilih gambar MRI",
        type=("jpg", "jpeg", "png"),
        help="Gambar akan diubah ke RGB dan diubah ukurannya menjadi 224 × 224.",
    )
    if uploaded_file is None:
        return

    try:
        image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        st.error(f"File tidak dapat dibaca sebagai gambar: {error}")
        return

    upload_column, preview_column = st.columns([1, 1.25], gap="large")
    with preview_column:
        st.image(image, caption="Citra yang diunggah", width="stretch")
    with upload_column:
        st.markdown("#### Siap untuk dianalisis")
        st.caption(
            "Model akan mengklasifikasikan citra ke empat kategori "
            "dan menampilkan tingkat keyakinannya."
        )
        predict_clicked = st.button(
            " Jalankan prediksi",
            type="primary",
            width="stretch",
        )
    if not predict_clicked:
        return

    if not MODEL_PATH.is_file():
        st.error(f"File model tidak ditemukan: {MODEL_PATH.relative_to(BASE_DIR)}")
        return

    try:
        model = get_model()
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        st.error(f"Model gagal dimuat: {error}")
        return

    model_input_shape = getattr(model, "input_shape", None)
    if (
        isinstance(model_input_shape, tuple)
        and len(model_input_shape) == 4
        and model_input_shape[1:3] not in (IMAGE_SIZE, tuple(reversed(IMAGE_SIZE)))
        and model_input_shape[1:3] != (None, None)
    ):
        st.error(
            f"Bentuk input model tidak didukung: {model_input_shape[1:3]}, "
            f"dibutuhkan {IMAGE_SIZE}."
        )
        return

    resized_image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(resized_image, dtype=np.float32)
    model_input = np.expand_dims(preprocess_input(image_array), axis=0)
    prediction = np.asarray(model.predict(model_input, verbose=0))
    if prediction.ndim != 2 or prediction.shape[0] != 1:
        st.error("Model mengembalikan bentuk output prediksi yang tidak didukung.")
        return
    if prediction.shape[1] != len(class_names):
        st.error(
            "Jumlah output model tidak cocok dengan jumlah label di class_names.json."
        )
        return

    try:
        probabilities = normalize_probabilities(prediction[0])
    except ValueError as error:
        st.error(str(error))
        return

    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    st.success(
        f"Prediksi: {CLASS_DISPLAY_NAMES.get(predicted_class, predicted_class)} "
        f"({float(probabilities[predicted_index]):.1%})"
    )

    probability_data = pd.DataFrame(
        {
            "Kelas": [
                CLASS_DISPLAY_NAMES.get(class_name, class_name)
                for class_name in class_names
            ],
            "Probabilitas": probabilities,
        }
    ).sort_values("Probabilitas", ascending=False)
    probability_chart = px.bar(
        probability_data,
        x="Probabilitas",
        y="Kelas",
        text="Probabilitas",
        orientation="h",
        range_x=[0, 1],
        labels={"Probabilitas": "Probabilitas"},
        color="Kelas",
        color_discrete_sequence=["#6366f1", "#14b8a6", "#f59e0b", "#ec4899"],
    )
    probability_chart.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    probability_chart.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Manrope", "color": "#334155"},
        showlegend=False,
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
    )
    st.plotly_chart(probability_chart, width="stretch")
    st.caption(
        "Untuk tujuan pembelajaran dan penelitian, bukan diagnosis medis."
    )


def main():
    st.set_page_config(
        page_title="NeuroScan — Klasifikasi Tumor Otak MRI",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] { font-family: "Manrope", sans-serif; }
        .stApp {
            background:
                radial-gradient(circle at 92% 8%, rgba(45, 212, 191, 0.14), transparent 22rem),
                radial-gradient(circle at 8% 46%, rgba(129, 140, 248, 0.10), transparent 24rem),
                #f7f9fc;
        }
        #MainMenu, footer, header, [data-testid="stToolbar"] { visibility: hidden; }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero {
            position: relative;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: space-between;
            min-height: 178px;
            margin-bottom: 1.25rem;
            padding: 2rem 2.25rem;
            border-radius: 24px;
            color: white;
            background: linear-gradient(135deg, #153b66 0%, #1d4e89 55%, #4f46e5 100%);
            box-shadow: 0 18px 45px rgba(27, 62, 111, 0.20);
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 260px;
            height: 260px;
            right: -70px;
            top: -150px;
            border: 42px solid rgba(255,255,255,.09);
            border-radius: 50%;
        }
        .hero-copy { position: relative; z-index: 1; max-width: 760px; }
        .brand {
            display: inline-flex;
            align-items: center;
            gap: .55rem;
            margin-bottom: .65rem;
            font-size: .78rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
            color: #a7f3d0;
        }
        .hero h1 {
            margin: 0;
            color: white;
            font-size: clamp(2rem, 4vw, 3.25rem);
            line-height: 1.08;
            letter-spacing: -.045em;
        }
        .hero p {
            margin: .75rem 0 0;
            color: #dbeafe;
            font-size: .96rem;
        }
        .hero-icon {
            position: relative;
            z-index: 1;
            display: grid;
            place-items: center;
            width: 108px;
            height: 108px;
            margin-right: .25rem;
            border: 1px solid rgba(255,255,255,.25);
            border-radius: 28px;
            background: rgba(255,255,255,.12);
            backdrop-filter: blur(10px);
            font-size: 3.8rem;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.18);
        }
        .section-heading { margin: .25rem 0 1rem; }
        .section-heading .eyebrow {
            color: #6366f1;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .16em;
        }
        .section-heading h2 {
            margin: .18rem 0 0;
            color: #16243a;
            font-size: 1.55rem;
            letter-spacing: -.025em;
        }
        .model-note {
            display: flex;
            align-items: center;
            gap: .75rem;
            margin-bottom: 1rem;
            padding: .8rem 1rem;
            border: 1px solid #dbe5ef;
            border-radius: 14px;
            background: white;
        }
        .model-note strong, .model-note small { display: block; }
        .model-note strong { color: #1e293b; font-size: .86rem; }
        .model-note small { margin-top: 1px; color: #64748b; }
        .pulse-dot {
            width: 11px;
            height: 11px;
            border-radius: 50%;
            background: #22c55e;
            box-shadow: 0 0 0 5px rgba(34,197,94,.12);
        }
        [data-testid="stTabs"] {
            background: white;
            border: 1px solid #e5eaf1;
            border-radius: 18px;
            padding: .55rem .75rem 1.25rem;
            box-shadow: 0 12px 35px rgba(33, 55, 82, 0.06);
        }
        [data-testid="stTab"] {
            border-radius: 10px;
            color: #64748b;
            font-weight: 700;
        }
        [data-testid="stTab"][aria-selected="true"] {
            color: #4f46e5;
            background: #eef2ff;
        }
        [data-testid="stFileUploader"] section {
            border: 2px dashed #c7d2fe;
            border-radius: 18px;
            background: #fafaff;
        }
        [data-testid="stFileUploader"] section:hover {
            border-color: #818cf8;
            background: #f5f3ff;
        }
        [data-testid="stButton"] button {
            min-height: 48px;
            border: 0;
            border-radius: 12px;
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
            color: white;
            font-weight: 800;
            box-shadow: 0 10px 22px rgba(99,102,241,.22);
        }
        [data-testid="stButton"] button:hover {
            background: linear-gradient(135deg, #4f46e5, #7c3aed);
            color: white;
            box-shadow: 0 12px 28px rgba(99,102,241,.30);
        }
        [data-testid="stMetric"] {
            padding: 1rem;
            border: 1px solid #e7edf5;
            border-radius: 16px;
            background: white;
        }
        [data-testid="stExpander"] {
            border: 1px solid #e5eaf1;
            border-radius: 14px;
            background: white;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary * {
            color: #334155 !important;
            font-weight: 700;
            opacity: 1 !important;
        }
        [data-testid="stExpander"] summary svg {
            color: #6366f1;
            fill: #6366f1;
        }
        [data-testid="stFileUploader"] label,
        [data-testid="stFileUploader"] p,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] button {
            color: #334155 !important;
            opacity: 1 !important;
        }
        [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] p {
            color: #334155 !important;
        }
        [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] small {
            color: #64748b !important;
        }
        [data-testid="stFileUploader"] [data-testid="baseButton-secondary"] {
            color: #334155 !important;
            background: white !important;
            border: 1px solid #dbe3ee !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        .stCaption,
        .stCaption p,
        .stMarkdown p,
        .stMarkdown small {
            color: #475569 !important;
        }
        [data-testid="stHeading"] h1,
        [data-testid="stHeading"] h2,
        [data-testid="stHeading"] h3,
        [data-testid="stHeading"] h4,
        [data-testid="stHeading"] h5,
        [data-testid="stHeading"] h6 {
            color: #16243a !important;
        }
        .stMarkdown h1,
        .stMarkdown h2,
        .stMarkdown h3,
        .stMarkdown h4,
        .stMarkdown h5,
        .stMarkdown h6 {
            color: #16243a !important;
        }
        .upload-column-copy h4,
        .upload-column-copy p,
        .upload-column-copy small {
            color: #334155 !important;
        }
        [data-testid="stSuccess"] {
            border: 0;
            border-left: 5px solid #10b981;
            border-radius: 12px;
            background: #ecfdf5;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        .stDataFrame {
            border: 1px solid #edf0f5;
            border-radius: 14px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero">
          <div class="hero-copy">
            <div class="brand"><span>✦</span> NeuroScan AI</div>
            <h1>Klasifikasi Tumor Otak dari Citra MRI</h1>
            <p>Analisis citra berbasis deep learning untuk mendukung pembelajaran dan riset medis.</p>
          </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        class_names = load_class_names()
    except (OSError, json.JSONDecodeError, ValueError) as error:
        st.error(f"Mapping kelas tidak dapat dimuat: {error}")
        st.stop()

    prediction_tab, results_tab = st.tabs(["Prediksi", "Hasil evaluasi"])
    with prediction_tab:
        render_prediction(class_names)
    with results_tab:
        render_results()


if __name__ == "__main__":
    main()
