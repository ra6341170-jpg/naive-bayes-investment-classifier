import math
import streamlit as st
import pandas as pd
from fractions import Fraction

# ── Konfigurasi halaman ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Naïve Bayes — Klasifikasi Investasi",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
div[data-testid="stButton"] > button[kind="primary"] {
    background: #1E3A8A;
    background-image: none;
    border: 1px solid #1E3A8A;
    border-radius: 6px;
    color: #ffffff;
    box-shadow: none;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: #0F172A;
    border-color: #0F172A;
    color: #ffffff;
}
</style>
""", unsafe_allow_html=True)

# ── Muat data ────────────────────────────────────────────────────────────────
try:
    df = pd.read_csv("dataset_training_investasi.csv", sep=";")
    assert len(df) > 0, "Data training kosong!"
except FileNotFoundError:
    st.error("File 'dataset_training_investasi.csv' tidak ditemukan.")
    st.stop()
except AssertionError as e:
    st.error(str(e)); st.stop()

columns      = df.columns.tolist()
features     = columns[:-1]
target       = columns[-1]
classes      = sorted(df[target].unique())   # ['Tidak', 'Ya']
class_counts = df[target].value_counts()
n_rows       = len(df)

# ── Helper: fraksi sebagai string ────────────────────────────────────────────
def frac_str(num: int, den: int) -> str:
    if den == 0:
        return "0"
    f = Fraction(num, den)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)

def frac_float(num: int, den: int) -> float:
    return num / den if den != 0 else 0.0

# ── Fungsi Naïve Bayes (tanpa Laplace) ──────────────────────────────────────
def naive_bayes_predict(sample: dict):
    scores = {}
    for cls in classes:
        prior     = class_counts[cls] / n_rows
        log_score = math.log(prior)
        for feat in features:
            count    = len(df[(df[target] == cls) & (df[feat] == sample[feat])])
            denom    = class_counts[cls]
            # Hindari log(0): pakai 1e-9 jika count nol
            likelihood = count / denom if count > 0 else 1e-9
            log_score += math.log(likelihood)
        scores[cls] = log_score
    max_s = max(scores.values())
    exps  = {c: math.exp(s - max_s) for c, s in scores.items()}
    total = sum(exps.values())
    probs = {c: v / total for c, v in exps.items()}
    return max(probs, key=probs.get), probs, scores

# ── Fungsi evaluasi ──────────────────────────────────────────────────────────
def compute_evaluation():
    y_true, y_pred = [], []
    for _, row in df.iterrows():
        sample = {f: row[f] for f in features}
        pred, _, _ = naive_bayes_predict(sample)
        y_true.append(row[target])
        y_pred.append(pred)
    cm = {a: {p: 0 for p in classes} for a in classes}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Data Uji")
    st.markdown("Masukkan atribut nasabah untuk diklasifikasikan.")
    st.divider()
    umur        = st.selectbox("Umur",             sorted(df["Umur"].unique()))
    status      = st.selectbox("Status",           sorted(df["Status"].unique()))
    penghasilan = st.selectbox("Penghasilan",      sorted(df["Penghasilan"].unique()))
    hutang      = st.selectbox("Hutang Konsumtif", sorted(df["Hutang Konsumtif"].unique()))
    st.divider()
    btn_predict = st.button("Klasifikasikan", type="primary", use_container_width=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("Naïve Bayes — Klasifikasi Investasi")
st.markdown(
    "<p style='color: #64748B; margin-top: -0.75rem;'>"
    "Implementasi algoritma Naïve Bayes untuk klasifikasi keputusan investasi nasabah"
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_data, tab_rekap, tab_klasifikasi, tab_evaluasi = st.tabs([
    "Dataset", "Rekap Peluang", "Klasifikasi", "Evaluasi Model"
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATASET
# ═════════════════════════════════════════════════════════════════════════════
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Data",   n_rows)
    c2.metric("Jumlah Fitur", len(features))
    c3.metric("Jumlah Kelas", len(classes))

    st.subheader("Tabel Data Training")
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Distribusi Kelas")
    col_a, col_b = st.columns(2)
    for i, cls in enumerate(classes):
        cnt = class_counts[cls]
        pct = cnt / n_rows * 100
        (col_a if i == 0 else col_b).metric(f"Investasi {cls}", f"{cnt} data", f"{pct:.1f}%")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — REKAP PELUANG (mengikuti alur slide dosen)
# ═════════════════════════════════════════════════════════════════════════════
with tab_rekap:
    st.subheader("Prior Kelas P(C)")
    prior_rows = []
    for cls in classes:
        cnt = class_counts[cls]
        prior_rows.append({
            "Kelas":       f"Investasi {cls}",
            "Jumlah":      cnt,
            "Probabilitas": frac_str(cnt, n_rows),
        })
    # Baris total
    prior_rows.append({"Kelas": "Jumlah", "Jumlah": n_rows, "Probabilitas": "1"})
    st.dataframe(pd.DataFrame(prior_rows), use_container_width=True, hide_index=True)

    st.subheader("Probabilitas Kondisional P(xᵢ | C) per Fitur")
    st.caption("Format: jumlah kejadian / jumlah data kelas — tanpa Laplace Smoothing")

    for feat in features:
        st.markdown(f"**{feat}**")
        values = sorted(df[feat].unique())
        rows = []
        for val in values:
            row = {feat: val}
            for cls in classes:
                cnt   = len(df[(df[target] == cls) & (df[feat] == val)])
                denom = class_counts[cls]
                row[f"Jumlah {cls}"]        = cnt
                row[f"P({feat}={val}|{cls})"] = frac_str(cnt, denom)
            rows.append(row)
        # Baris total (jumlah per kelas)
        total_row = {feat: "Jumlah"}
        for cls in classes:
            total_row[f"Jumlah {cls}"]           = class_counts[cls]
            total_row[f"P({feat}=...|{cls})"]     = "—"
            # rename agar tidak bentrok key
        # Buat baris total dengan key yang konsisten
        total_row2 = {feat: "Jumlah"}
        for cls in classes:
            total_row2[f"Jumlah {cls}"] = class_counts[cls]
            # Ambil semua key probabilitas dari baris pertama
            for k in list(rows[0].keys()):
                if k.startswith(f"P(") and f"|{cls})" in k:
                    total_row2[k] = "—"
        rows.append(total_row2)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — KLASIFIKASI
# ═════════════════════════════════════════════════════════════════════════════
with tab_klasifikasi:
    if not btn_predict:
        st.info("Isi atribut nasabah di sidebar, lalu klik **Klasifikasikan**.")
    else:
        sample = dict(zip(features, [umur, status, penghasilan, hutang]))
        prediction, probabilities, scores = naive_bayes_predict(sample)
        confidence = probabilities[prediction] * 100

        # Ringkasan hasil
        col_pred, col_conf = st.columns(2)
        with col_pred:
            with st.container(border=True):
                st.metric("Keputusan Investasi", prediction)
        with col_conf:
            with st.container(border=True):
                st.metric("Tingkat Keyakinan", f"{confidence:.2f}%")

        # Input nasabah
        st.subheader("Data Nasabah yang Diklasifikasikan")
        c1, c2, c3, c4 = st.columns(4)
        for col, (k, v) in zip([c1, c2, c3, c4], sample.items()):
            col.metric(k, v)

        # Tabel perhitungan per kelas (mengikuti alur slide)
        st.subheader("Perhitungan Probabilitas")
        st.caption("P(C | x) ∝ P(C) × P(x₁|C) × P(x₂|C) × … × P(xₙ|C)")

        detail_rows = []
        for cls in classes:
            cnt_cls = class_counts[cls]
            row = {"Kelas": f"Investasi {cls}"}
            row["P(C)"] = frac_str(cnt_cls, n_rows)
            prod_num, prod_den = cnt_cls, n_rows   # mulai dari prior
            for feat in features:
                cnt_feat = len(df[(df[target] == cls) & (df[feat] == sample[feat])])
                row[f"P({feat}={sample[feat]}|C)"] = frac_str(cnt_feat, cnt_cls)
                prod_num *= cnt_feat
                prod_den *= cnt_cls
            # Hasil = perkalian semua probabilitas (desimal)
            row["Hasil Perkalian"] = f"{frac_float(prod_num, prod_den):.6f}"
            detail_rows.append(row)

        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)

        # Probabilitas akhir (ternormalisasi)
        st.subheader("Probabilitas Akhir (Normalisasi)")
        prob_cols = st.columns(len(classes))
        for col, cls in zip(prob_cols, classes):
            col.metric(
                f"Investasi {cls}",
                f"{probabilities[cls]*100:.2f}%",
                delta="Probabilitas Tertinggi" if cls == prediction else None,
            )
        for cls in classes:
            st.progress(probabilities[cls], text=f"Investasi {cls}: {probabilities[cls]*100:.2f}%")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — EVALUASI MODEL
# ═════════════════════════════════════════════════════════════════════════════
with tab_evaluasi:
    cm = compute_evaluation()
    total_tp    = sum(cm[c][c] for c in classes)
    overall_acc = total_tp / n_rows

    # KPI
    st.subheader("Akurasi Model")
    k1, k2, k3 = st.columns(3)
    with k1:
        with st.container(border=True):
            st.metric("Akurasi", f"{overall_acc*100:.2f}%")
    with k2:
        with st.container(border=True):
            st.metric("Klasifikasi Benar", f"{total_tp} data")
    with k3:
        with st.container(border=True):
            st.metric("Total Data", f"{n_rows} data")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    st.caption("Baris = kelas aktual · Kolom = kelas klasifikasi · Diagonal = klasifikasi benar")

    cm_df = pd.DataFrame(cm).T.reindex(index=classes, columns=classes).fillna(0).astype(int)
    cm_df.index.name = "Aktual \\ Klasifikasi"

    styled_cm = cm_df.style.apply(
        lambda col: [
            ("background-color: #d4edda; font-weight: bold; color: #155724"
             if col.name == cm_df.index[i]
             else ("background-color: #f8d7da; color: #721c24" if col.iloc[i] > 0 else "background-color: #fafafa"))
            for i in range(len(col))
        ], axis=0
    ).set_properties(**{"text-align": "center", "font-size": "1.1rem", "padding": "10px 20px"})

    col_cm, col_leg = st.columns([2, 1])
    with col_cm:
        st.dataframe(styled_cm, use_container_width=True)
    with col_leg:
        st.markdown("**Keterangan:**")
        st.markdown("Klasifikasi benar (diagonal)")
        st.markdown("Klasifikasi salah (off-diagonal)")
        st.divider()
        for cls in classes:
            tp_v      = cm[cls][cls]
            total_cls = sum(cm[cls].values())
            st.markdown(f"**Kelas {cls}:** {tp_v}/{total_cls} benar")
