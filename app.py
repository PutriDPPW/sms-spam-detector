
import joblib
import pandas as pd
import streamlit as st


# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="wide"
)


# ============================================================
# MEMUAT MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load("model_sms_spam.pkl")


model = load_model()


# ============================================================
# FUNGSI KATEGORI RISIKO
# ============================================================

def kategori_risiko(skor):
    if skor >= 0.80:
        return "High"
    elif skor >= 0.40:
        return "Medium"
    else:
        return "Low"


# ============================================================
# JUDUL DAN PENJELASAN
# ============================================================

st.title("📩 SMS Spam Detector")

st.write(
    """
    Upload a CSV or Excel file containing SMS messages.
    The system will predict whether each message is spam or ham,
    calculate its spam probability, and sort the results from the
    highest spam score to the lowest.
    """
)


# ============================================================
# UPLOAD FILE
# ============================================================

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)


# ============================================================
# PROSES FILE
# ============================================================

if uploaded_file is not None:

    try:

        # Membaca file berdasarkan jenisnya
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("File uploaded successfully.")

        st.subheader("Uploaded Data Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        if df.empty:
            st.warning("The uploaded file does not contain any data.")

        else:

            # User memilih kolom yang berisi teks SMS
            text_column = st.selectbox(
                "Select the column containing SMS text",
                options=df.columns.tolist()
            )

            if st.button(
                "Run Prediction",
                type="primary"
            ):

                # Salin data agar data asli tidak berubah
                result = df.copy()

                # Bersihkan data teks kosong
                text_data = (
                    result[text_column]
                    .fillna("")
                    .astype(str)
                )

                # Prediksi kelas
                result["prediction"] = model.predict(text_data)

                # Ambil probabilitas semua kelas
                probabilities = model.predict_proba(text_data)

                # Cari posisi kelas spam
                spam_index = list(model.classes_).index("spam")

                # Ambil skor spam
                result["spam_score"] = probabilities[:, spam_index]

                # Ubah skor menjadi persentase
                result["spam_percentage"] = (
                    result["spam_score"] * 100
                ).round(2)

                # Tambahkan kategori risiko
                result["risk_category"] = result[
                    "spam_score"
                ].apply(kategori_risiko)

                # Urutkan skor spam tertinggi
                result = result.sort_values(
                    by="spam_score",
                    ascending=False
                ).reset_index(drop=True)

                # Tambahkan nomor prioritas
                result.insert(
                    0,
                    "priority_rank",
                    range(1, len(result) + 1)
                )

                # Hitung ringkasan
                total_data = len(result)

                total_spam = (
                    result["prediction"] == "spam"
                ).sum()

                total_ham = (
                    result["prediction"] == "ham"
                ).sum()

                spam_percentage_total = (
                    total_spam / total_data * 100
                    if total_data > 0
                    else 0
                )

                st.success(
                    f"Prediction completed for {total_data} messages."
                )

                # ====================================================
                # RINGKASAN HASIL
                # ====================================================

                st.subheader("Prediction Summary")

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Messages",
                    total_data
                )

                col2.metric(
                    "Predicted Spam",
                    total_spam
                )

                col3.metric(
                    "Predicted Ham",
                    total_ham
                )

                col4.metric(
                    "Spam Percentage",
                    f"{spam_percentage_total:.2f}%"
                )

                # ====================================================
                # FILTER HASIL
                # ====================================================

                st.subheader("Prediction Results")

                filter_option = st.selectbox(
                    "Filter results",
                    [
                        "All",
                        "Spam only",
                        "Ham only",
                        "High risk",
                        "Medium risk",
                        "Low risk"
                    ]
                )

                filtered_result = result.copy()

                if filter_option == "Spam only":
                    filtered_result = result[
                        result["prediction"] == "spam"
                    ]

                elif filter_option == "Ham only":
                    filtered_result = result[
                        result["prediction"] == "ham"
                    ]

                elif filter_option == "High risk":
                    filtered_result = result[
                        result["risk_category"] == "High"
                    ]

                elif filter_option == "Medium risk":
                    filtered_result = result[
                        result["risk_category"] == "Medium"
                    ]

                elif filter_option == "Low risk":
                    filtered_result = result[
                        result["risk_category"] == "Low"
                    ]

                # ====================================================
                # TAMPILKAN TABEL
                # ====================================================

                display_columns = [
                    "priority_rank",
                    text_column,
                    "prediction",
                    "spam_percentage",
                    "risk_category"
                ]

                st.dataframe(
                    filtered_result[display_columns],
                    use_container_width=True,
                    hide_index=True
                )

                # ====================================================
                # DOWNLOAD HASIL
                # ====================================================

                csv_data = result.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="hasil_prediksi_sms_streamlit.csv",
                    mime="text/csv"
                )

    except Exception as error:
        st.error(
            f"An error occurred while processing the file: {error}"
        )
