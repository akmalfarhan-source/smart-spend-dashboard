import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Spend Dashboard",
    page_icon="💰",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
    .main { background-color: #F7F6F2; }
    .block-container { padding: 2rem 3rem; }
    .metric-card {
        background: white; border-radius: 16px; padding: 1.25rem 1.5rem;
        border: 1px solid #E8E5DE; margin-bottom: 1rem;
    }
    .metric-label { font-size: 12px; color: #888; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
    .metric-value { font-size: 28px; font-weight: 700; color: #1A1A1A; }
    .metric-sub { font-size: 13px; color: #888; margin-top: 2px; }
    .section-header { font-size: 20px; font-weight: 700; color: #1A1A1A;
        margin: 2rem 0 1rem; padding-bottom: 0.5rem; border-bottom: 2px solid #E8E5DE; }
    .insight-box { background: #FFFBF0; border-left: 4px solid #F5A623;
        border-radius: 0 12px 12px 0; padding: 1rem 1.25rem; margin: 1rem 0;
        font-size: 14px; color: #444; line-height: 1.7; }
    .header-title { font-size: 36px; font-weight: 800; color: #1A1A1A; line-height: 1.2; }
    .header-sub { font-size: 16px; color: #666; margin-top: 6px; }
    .tag { display: inline-block; background: #1A1A1A; color: white; font-size: 11px;
        font-weight: 600; padding: 3px 10px; border-radius: 99px; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)


# ── Load & preprocess data ────────────────────────────────────
@st.cache_data
def load_data():
    url = "https://drive.google.com/uc?export=download&id=1n7t9XudgUGaJkETkJaSJAPSvvRE7VMOF"
    df = pd.read_csv(url)
    df.drop_duplicates(inplace=True)
    missing_values = df.isnull().sum()
    less = missing_values[missing_values < 2000].index
    numeric_features = df[less].select_dtypes(include=['number']).columns
    df[numeric_features] = df[numeric_features].fillna(df[numeric_features].median())
    categorical_features = df[less].select_dtypes(include=['object']).columns
    for column in categorical_features:
        df[column] = df[column].fillna(df[column].mode()[0])
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)
    return df

df = load_data()

COLOR_MAIN   = "#1A1A1A"
COLOR_BLUE   = "#4C72B0"
COLOR_ORANGE = "#DD8452"
COLOR_GREEN  = "#2ecc71"
COLOR_RED    = "#e74c3c"
COLORS_3     = [COLOR_GREEN, COLOR_BLUE, COLOR_RED]

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


# ══════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="header-title">💰 Smart Spend</div>
<div class="header-sub">Dashboard Analisis & Insight Keuangan Pengguna</div>
<br>
""", unsafe_allow_html=True)
st.markdown('<span class="tag">Data Science</span><span class="tag">Sistem Rekomendasi</span><span class="tag">Literasi Keuangan</span>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# METRIC CARDS
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📊 Ringkasan Dataset</div>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Total Responden</div>
        <div class="metric-value">{len(df):,}</div>
        <div class="metric-sub">setelah data cleaning</div>
    </div>""", unsafe_allow_html=True)

with m2:
    avg_income = df['pendapatan_bulanan'].mean()
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Rata-rata Pendapatan</div>
        <div class="metric-value">Rp {avg_income/1e6:.1f}jt</div>
        <div class="metric-sub">per bulan</div>
    </div>""", unsafe_allow_html=True)

with m3:
    avg_saving = df['tabungan_bulanan'].mean()
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Rata-rata Tabungan</div>
        <div class="metric-value">Rp {avg_saving/1e6:.1f}jt</div>
        <div class="metric-sub">per bulan</div>
    </div>""", unsafe_allow_html=True)

with m4:
    avg_literasi = df['skor_literasi_keuangan'].mean()
    st.markdown(f"""<div class="metric-card">
        <div class="metric-label">Rata-rata Literasi Keuangan</div>
        <div class="metric-value">{avg_literasi:.1f}</div>
        <div class="metric-sub">skor rata-rata</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">🔍 Exploratory Data Analysis</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Distribusi Keuangan", "Breakdown Pengeluaran", "Distribusi Demografi", "Literasi & Rasio Tabungan"])

with tab1:
    col1, col2, col3 = st.columns(3)
    for col, kolom, label in zip(
        [col1, col2, col3],
        ['pendapatan_bulanan', 'total_pengeluaran', 'tabungan_bulanan'],
        ['Pendapatan Bulanan', 'Total Pengeluaran', 'Tabungan Bulanan']
    ):
        with col:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.hist(df[kolom], bins=30, color=COLOR_BLUE, alpha=0.85, edgecolor='white')
            ax.set_title(label, fontsize=12, fontweight='bold', color=COLOR_MAIN)
            ax.set_xlabel('Rupiah', fontsize=10, color='#666')
            ax.set_ylabel('Frekuensi', fontsize=10, color='#666')
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x/1e6:.0f}jt'))
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

with tab2:
    pengeluaran_cols = [
        'pengeluaran_makanan_pokok', 'pengeluaran_lauk_pauk', 'pengeluaran_sayur_buah',
        'pengeluaran_jajan_makan_luar', 'pengeluaran_rokok_tembakau',
        'pengeluaran_perumahan_listrik', 'pengeluaran_pakaian', 'pengeluaran_kesehatan',
        'pengeluaran_pendidikan', 'pengeluaran_transportasi',
        'pengeluaran_komunikasi', 'pengeluaran_hiburan_rekreasi', 'cicilan_hutang'
    ]
    label_map = {
        'pengeluaran_makanan_pokok': 'Makanan Pokok',
        'pengeluaran_lauk_pauk': 'Lauk Pauk',
        'pengeluaran_sayur_buah': 'Sayur & Buah',
        'pengeluaran_jajan_makan_luar': 'Jajan/Makan Luar',
        'pengeluaran_rokok_tembakau': 'Rokok/Tembakau',
        'pengeluaran_perumahan_listrik': 'Perumahan & Listrik',
        'pengeluaran_pakaian': 'Pakaian',
        'pengeluaran_kesehatan': 'Kesehatan',
        'pengeluaran_pendidikan': 'Pendidikan',
        'pengeluaran_transportasi': 'Transportasi',
        'pengeluaran_komunikasi': 'Komunikasi',
        'pengeluaran_hiburan_rekreasi': 'Hiburan & Rekreasi',
        'cicilan_hutang': 'Cicilan Hutang',
    }
    avg_pengeluaran = df[pengeluaran_cols].mean().sort_values(ascending=True)
    avg_pengeluaran.index = [label_map[c] for c in avg_pengeluaran.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [COLOR_BLUE if v < avg_pengeluaran.median() else COLOR_ORANGE for v in avg_pengeluaran.values]
    bars = ax.barh(avg_pengeluaran.index, avg_pengeluaran.values, color=colors, edgecolor='white')
    ax.set_title('Rata-rata Pengeluaran per Kategori', fontsize=13, fontweight='bold', color=COLOR_MAIN)
    ax.set_xlabel('Rupiah', fontsize=10, color='#666')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'Rp {x/1e3:.0f}rb'))
    for bar in bars:
        ax.text(bar.get_width() + avg_pengeluaran.max()*0.01, bar.get_y() + bar.get_height()/2,
                f'Rp {bar.get_width()/1e3:.0f}rb', va='center', fontsize=8, color='#444')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("""<div class="insight-box">
    💡 <b>Insight:</b> Kategori dengan pengeluaran tertinggi mencerminkan prioritas kebutuhan responden.
    Pengeluaran non-esensial seperti hiburan dan rokok bisa menjadi area penghematan potensial.
    </div>""", unsafe_allow_html=True)

with tab3:
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['status_pekerjaan'].value_counts()
        bars = ax.barh(counts.index, counts.values, color=COLOR_BLUE, alpha=0.85)
        ax.set_title('Distribusi Status Pekerjaan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_xlabel('Jumlah', fontsize=10, color='#666')
        for bar in bars:
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                    str(int(bar.get_width())), va='center', fontsize=9, color='#444')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['klasifikasi_wilayah'].value_counts()
        ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
               colors=[COLOR_BLUE, COLOR_ORANGE, COLOR_GREEN][:len(counts)],
               wedgeprops={'edgecolor': 'white', 'linewidth': 2}, startangle=140)
        ax.set_title('Klasifikasi Wilayah', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['pendidikan_terakhir'].value_counts()
        ax.bar(counts.index, counts.values, color=COLOR_ORANGE, alpha=0.85, edgecolor='white')
        ax.set_title('Distribusi Pendidikan Terakhir', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_ylabel('Jumlah', fontsize=10, color='#666')
        plt.xticks(rotation=15, ha='right', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        fig, ax = plt.subplots(figsize=(5, 4))
        counts = df['jumlah_tanggungan'].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color=COLOR_BLUE, alpha=0.85, edgecolor='white')
        ax.set_title('Distribusi Jumlah Tanggungan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_xlabel('Jumlah Tanggungan', fontsize=10, color='#666')
        ax.set_ylabel('Frekuensi', fontsize=10, color='#666')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with tab4:
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df['skor_literasi_keuangan'], bins=20, color=COLOR_GREEN, alpha=0.85, edgecolor='white')
        ax.set_title('Distribusi Skor Literasi Keuangan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_xlabel('Skor', fontsize=10, color='#666')
        ax.set_ylabel('Frekuensi', fontsize=10, color='#666')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.hist(df['rasio_tabungan_persen'], bins=20, color=COLOR_ORANGE, alpha=0.85, edgecolor='white')
        ax.set_title('Distribusi Rasio Tabungan (%)', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_xlabel('Persen (%)', fontsize=10, color='#666')
        ax.set_ylabel('Frekuensi', fontsize=10, color='#666')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("""<div class="insight-box">
    💡 <b>Insight:</b> Skor literasi keuangan dan rasio tabungan mencerminkan kemampuan finansial responden secara keseluruhan.
    Skor literasi yang rendah berkorelasi dengan rasio tabungan yang kecil.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PERTANYAAN BISNIS
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">💼 Jawaban Pertanyaan Bisnis</div>', unsafe_allow_html=True)

# ── Pertanyaan 1 ──────────────────────────────────────────────
st.subheader("Pertanyaan 1: PNS/ASN vs Buruh/Pekerja Harian")
st.caption("Apakah PNS/ASN memiliki rata-rata tabungan bulanan lebih tinggi dibandingkan Buruh/Pekerja Harian?")

kelompok = ['PNS/ASN', 'Buruh/Pekerja Harian']
df_p1 = df[df['status_pekerjaan'].isin(kelompok)]

if len(df_p1) > 0:
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5, 4))
        rata_rata = df_p1.groupby('status_pekerjaan')['tabungan_bulanan'].mean()
        bars = ax.bar(rata_rata.index, rata_rata.values,
                      color=[COLOR_BLUE, COLOR_ORANGE], width=0.45, edgecolor='white', linewidth=1.5)
        ax.set_title('Rata-rata Tabungan Bulanan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_ylabel('Tabungan Bulanan', fontsize=10, color='#666')
        ax.set_ylim(0, rata_rata.max() * 1.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'Rp {x/1e6:.1f}jt'))
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + rata_rata.max()*0.02,
                    f'Rp {h:,.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(5, 4))
        data_pns   = df_p1[df_p1['status_pekerjaan'] == 'PNS/ASN']['tabungan_bulanan']
        data_buruh = df_p1[df_p1['status_pekerjaan'] == 'Buruh/Pekerja Harian']['tabungan_bulanan']
        bp = ax.boxplot([data_pns, data_buruh],
                        labels=['PNS/ASN', 'Buruh/Pekerja Harian'],
                        patch_artist=True,
                        medianprops=dict(color='red', linewidth=2.5),
                        whiskerprops=dict(linewidth=1.3),
                        capprops=dict(linewidth=1.3),
                        boxprops=dict(linewidth=1.3))
        for patch, color in zip(bp['boxes'], ['#AEC6E8', '#F5C6A0']):
            patch.set_facecolor(color)
        ax.set_title('Distribusi Tabungan Bulanan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
        ax.set_ylabel('Tabungan Bulanan', fontsize=10, color='#666')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'Rp {x/1e6:.1f}jt'))
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("""<div class="insight-box">
    💡 <b>Kesimpulan:</b> PNS/ASN memiliki rata-rata tabungan bulanan yang <b>lebih tinggi</b> dibandingkan
    Buruh/Pekerja Harian. Jenis pekerjaan berpengaruh signifikan terhadap kemampuan menabung.
    </div>""", unsafe_allow_html=True)

# ── Pertanyaan 2 ──────────────────────────────────────────────
st.subheader("Pertanyaan 2: Tanggungan & Kondisi Keuangan")
st.caption("Berapa persentase responden dengan rasio tabungan rendah yang memiliki tanggungan 3 orang atau lebih?")

df['kategori_tabungan'] = pd.cut(df['rasio_tabungan_persen'],
    bins=[-999, 10, 20, 999],
    labels=['Perlu Perbaikan (<10%)', 'Cukup (10-20%)', 'Sehat (>20%)'])

df_p2 = df[df['kategori_tabungan'] == 'Perlu Perbaikan (<10%)'].copy()

def kategori_tanggungan(x):
    if x == 0:    return '0 (Tidak Ada)'
    elif x <= 2:  return '1-2 Orang'
    else:         return '3+ Orang'

df_p2['kategori_tanggungan'] = df_p2['jumlah_tanggungan'].apply(kategori_tanggungan)

order  = ['0 (Tidak Ada)', '1-2 Orang', '3+ Orang']
counts = df_p2['kategori_tanggungan'].value_counts().reindex(order, fill_value=0)
pcts   = (counts / counts.sum() * 100).round(1)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index, counts.values, color=COLORS_3, edgecolor='white', linewidth=1.5)
    ax.set_title('Jumlah Responden per Kategori Tanggungan\n(Rasio Tabungan < 10%)', fontsize=11, fontweight='bold', color=COLOR_MAIN)
    ax.set_ylabel('Jumlah Responden', fontsize=10, color='#666')
    ax.set_ylim(0, counts.max() * 1.2)
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + counts.max()*0.02,
                f'{pct}%', ha='center', va='bottom', fontsize=11, fontweight='bold', color='#333')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(counts.values, labels=counts.index, autopct='%1.1f%%',
           startangle=140, colors=COLORS_3,
           wedgeprops={'edgecolor': 'white', 'linewidth': 2},
           textprops={'fontsize': 10})
    ax.set_title('Proporsi Kategori Tanggungan', fontsize=12, fontweight='bold', color=COLOR_MAIN)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

st.markdown("""<div class="insight-box">
💡 <b>Kesimpulan:</b><br>
• <b>1-2 Orang</b> — Terbesar. Hampir separuh yang rasio tabungannya rendah menanggung 1-2 orang.<br>
• <b>0 Tanggungan</b> — Sepertiga justru tidak punya tanggungan. Masalah keuangan bisa karena gaya hidup atau kurangnya literasi keuangan.<br>
• <b>3+ Orang</b> — Justru paling sedikit. Banyak tanggungan tidak selalu berarti kondisi keuangan buruk.
</div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# KESIMPULAN
# ══════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">📝 Kesimpulan</div>', unsafe_allow_html=True)
st.markdown("""<div class="insight-box">
<b>1. Jenis pekerjaan sangat memengaruhi kemampuan menabung.</b>
PNS/ASN lebih unggul karena pendapatan tetap dan cenderung lebih besar dibandingkan Buruh/Pekerja Harian.<br><br>
<b>2. Kondisi keuangan yang buruk bisa dialami siapa saja.</b>
Baik yang punya banyak tanggungan maupun yang hidup sendiri sama-sama rentan. Literasi keuangan menjadi kunci utama.<br><br>
<b>3. Dataset ini kaya fitur.</b>
Dengan 26 kolom termasuk breakdown pengeluaran per kategori dan skor literasi keuangan, model clustering dapat memberikan rekomendasi yang sangat personal.
</div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.caption("Smart Spend · Capstone Project Data Science · 2026")
