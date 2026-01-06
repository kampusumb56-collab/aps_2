import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "centroids" not in st.session_state:
    st.session_state.centroids = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader("Upload Dataset CSV", type=["csv"])

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(min(len(a), len(b)))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append([sum(p[1][i] for p in cluster)/len(cluster) for i in range(dim)])
    return centroids

def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

def deskripsi_cluster(skor):
    if skor >= 0.30:
        return {
            "Karakteristik": """
• Pendidikan: nilai normalisasi tinggi (pendidikan orang tua rendah)
• Pekerjaan: cukup stabil
• Penghasilan: cukup untuk kebutuhan dasar
• Anggota keluarga: jumlah tanggungan sedang
• Tempat tinggal: cukup layak
""",
            "Tingkat Kerentanan": f"Skor kerentanan {skor:.2f} → Rendah (Sedikit Lebih Baik)",
            "Penyebab": """
• Pendidikan orang tua rendah → kurang perhatian belajar anak
• Motivasi pendidikan keluarga belum kuat
• Kurangnya keterlibatan dalam kegiatan sekolah
""",
            "Solusi": """
• Program motivasi pendidikan & bimbingan belajar
• Edukasi orang tua tentang pentingnya pendidikan
• Penguatan peran wali kelas & guru BK
• Akses kegiatan ekstrakurikuler
"""
        }
    else:
        return {
            "Karakteristik": """
• Pendidikan: relatif baik
• Pekerjaan: stabil
• Penghasilan: mencukupi
""",
            "Tingkat Kerentanan": f"Skor kerentanan {skor:.2f} → Sangat Rendah (Lebih Baik)",
            "Penyebab": "• Faktor lingkungan",
            "Solusi": "• Monitoring berkala"
        }

# =====================================================
# LOAD DATASET DAN PROSES K-MEANS
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)
    dataset = [[float(x) for x in row] for row in df_raw.values]

    df = pd.DataFrame(dataset)

    if not st.session_state.locked:
        if st.button("🚀 Proses K-Means"):
            random.seed(42)
            centroids = init_centroids(dataset, K)
            for _ in range(MAX_ITER):
                clusters, labels = assign_clusters(dataset, centroids)
                new_centroids = compute_centroids(clusters, len(dataset[0]))
                if centroids == new_centroids:
                    break
                centroids = new_centroids

            pca = PCA(n_components=2)
            data_2d = pca.fit_transform(dataset)
            centroids_2d = pca.transform(centroids)

            st.session_state.df = df
            st.session_state.labels = labels
            st.session_state.data_2d = data_2d
            st.session_state.centroids_2d = centroids_2d
            st.session_state.locked = True

# =====================================================
# TAMPILKAN HASIL FINAL
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    hasil = df.copy()
    hasil["Cluster"] = [l + 1 for l in labels]

    st.subheader("🎯 Analisis Cluster")

    cluster_idx = st.selectbox("Pilih Cluster:", options=sorted(hasil["Cluster"].unique()))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]
    skor = df_cluster.drop(columns=["Cluster"]).values.mean()
    kategori = kategori_kerentanan(skor)
    deskripsi = deskripsi_cluster(skor)

    st.markdown(f"""
### 📌 Ringkasan Cluster {cluster_idx}
- Jumlah Data : **{len(df_cluster)}**
- Skor Rata-rata : **{skor:.2f}**
- Tingkat Kerentanan : **{kategori}**
""")

    st.subheader("📈 PCA Scatter Plot Semua Cluster (Highlight Terpilih)")
    fig_pca, ax_pca = plt.subplots()
    ax_pca.scatter(data_2d[:,0], data_2d[:,1], alpha=0.3)
    ax_pca.scatter(centroids_2d[:,0], centroids_2d[:,1], marker="*", s=350, c="black")
    st.pyplot(fig_pca)

    # =====================================================
    # 🔽 TAMPILAN TURUN KE BAWAH + FONT DIPERBESAR
    # =====================================================
    st.markdown(f"""
<div style="font-size:20px; line-height:1.7">

🧬 <b>Karakteristik Cluster</b><br>
{deskripsi["Karakteristik"]}

<br>⚠️ <b>Tingkat Kerentanan</b><br>
{deskripsi["Tingkat Kerentanan"]}

<br>⚠️ <b>Penyebab Potensial Anak Putus Sekolah</b><br>
{deskripsi["Penyebab"]}

<br>💡 <b>Solusi dan Rekomendasi Kebijakan</b><br>
{deskripsi["Solusi"]}

</div>
""", unsafe_allow_html=True)

    st.subheader("⬇️ Unduh Anggota Cluster")
    st.download_button(
        label=f"📥 Unduh Data Cluster {cluster_idx} (CSV)",
        data=df_cluster.to_csv(index=False).encode("utf-8"),
        file_name=f"anggota_cluster_{cluster_idx}.csv",
        mime="text/csv"
    )
