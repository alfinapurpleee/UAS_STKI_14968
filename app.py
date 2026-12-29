import streamlit as st
import numpy as np
import pandas as pd
import os, re, math
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer
import faiss

st.set_page_config(page_title="Sistem & STKI Gen Z", page_icon="💳", layout="wide")

# ==============================================================================
# KORPUS 20 JURNAL ILMIAH ASLI (SCOPUS & SINTA)
# ==============================================================================
KORPUS_20 = [
    {"doc_id": "JRN_01", "judul": "Impact of Cashless Payments on Impulse Buying Behaviour of Gen Z", "penulis": "Manisha Goyal", "tahun": 2024, "isi": "This study investigates the effect of cashless payments on Generation Z impulse buying behavior in Mumbai. Ease, speed, and frictionless checkout significantly trigger impulsive purchases, especially for food, beverages, and fashion. Delayed gratification and spending limits are suggested to curb impulse spending."},
    {"doc_id": "JRN_02", "judul": "The Role of Digital Payments in Overspending Behavior: A Mental Accounting Perspective", "penulis": "Shah, Khan, & Khan", "tahun": 2024, "isi": "The paper examines how individuals are susceptible to payment biases in digital payment behavior utilizing mental accounting theory. Digital payments exert a substantial impact on overspending compared to cash, while digital financial literacy (DFL) moderates individual spending behavior."},
    {"doc_id": "JRN_03", "judul": "Systematic Literature Review and Bibliometric Analysis on Adoption of Digital Payments", "penulis": "Parul Gaur, Ankit Saxena", "tahun": 2025, "isi": "A comprehensive bibliometric analysis of 835 Scopus publications on digital payment adoption. The pain of paying phenomenon shows consumers are less mindful when paying cashlessly, increasing overspending risk. Machine learning, fraud detection, and RAG chatbots emerge as essential technological trends."},
    {"doc_id": "JRN_04", "judul": "Unpacking Impulsive Buying among Generation Z Fast Fashion Consumers: The Role of Cashless Payments, FoMO, and Self-Control", "penulis": "Lokahita Regina Pramesti et al.", "tahun": 2026, "isi": "Analyzes the influence of cashless payments and FoMO on impulsive buying in Gen Z fast fashion consumers. Cashless payments weaken consumers perception of financial loss (pain of paying). FoMO is the dominant factor driving immediate checkout on digital platforms."},
    {"doc_id": "JRN_05", "judul": "Cashless Payment Usage Among Generation Z: The Roles of Multidimensional Digital Financial Literacy, Trust, and Gender", "penulis": "Marghita Setyo Utami, Maulida Nurul Innayah", "tahun": 2026, "isi": "Examines multidimensional digital financial literacy and trust on cashless payment usage among Gen Z in Banyumas. Digital financial literacy across legal framework, awareness, experience, skills, and knowledge significantly encourages cashless adoption such as QRIS and e-wallets."},
    {"doc_id": "JRN_06", "judul": "QRIS Dan Fenomena Cashless Society: Efisiensi Pembayaran Digital Terhadap Perspektif Gen Z", "penulis": "Luthfia Sabrina, Nurul Inayah, Muhammad Syahbudi", "tahun": 2026, "isi": "Menganalisis tingkat efisiensi sistem pembayaran digital QRIS pada Gen Z di Medan. Dimensi efisiensi mencakup kecepatan transaksi, kemudahan penggunaan, biaya transaksi rendah, serta kenyamanan dan keandalan sistem tanpa perlu uang kembalian dalam kerangka Technology Acceptance Model (TAM)."},
    {"doc_id": "JRN_07", "judul": "The Impact of Service Digitalization and Cashless Payments on Operational Efficiency: A Millennial and Gen Z Consumer Perspective", "penulis": "Nurul Aziz Pratiwi, Minhajuddin, Kenny Nabila Putri", "tahun": 2026, "isi": "Investigates service digitalization and cashless payments on operational efficiency among Millennials and Gen Z. Digitalization of services and cashless systems jointly explain 75.8 percent of operational efficiency, saving transaction time and reducing manual administrative friction."},
    {"doc_id": "JRN_08", "judul": "Mental Accounting and Consumptive Behavior as Dual Mediators between Financial Literacy and E-Money in Financial Management", "penulis": "Enggar Nursasi, Bunyamin", "tahun": 2026, "isi": "Examines mental accounting and consumptive behavior as dual mediators between financial literacy, e-money usage, and financial management. Mental accounting serves as a cognitive control mechanism for budget categorization, while e-money transaction records support financial discipline."},
    {"doc_id": "JRN_09", "judul": "The Effect of Cashless Lifestyle on the Consumption Behavior of Generation Z", "penulis": "Nazla Annindya Renanta et al.", "tahun": 2026, "isi": "Assesses the impact of a cashless lifestyle on Gen Z consumption behavior. Financial literacy and self-control significantly moderate the relationship between cashless lifestyle and spending behavior, preventing unplanned impulsive spending from digital promotions."},
    {"doc_id": "JRN_10", "judul": "Peran Financial Attitude Dalam Membentuk Perilaku Keuangan Gen Z di Era Cashless Society", "penulis": "Ermika Sahfitri Br Tarigan, Wardayani", "tahun": 2026, "isi": "Mengkaji peran financial attitude dalam membentuk perilaku keuangan Generasi Z pengguna transaksi non-tunai di era cashless society. Sikap keuangan positif berpengaruh signifikan dalam membatasi perilaku konsumtif dan mengarahkan perencanaan anggaran tabungan digital."},
    {"doc_id": "JRN_11", "judul": "Pengaruh Literasi Keuangan, Penggunaan E-money, dan Pengendalian Diri terhadap Perilaku Konsumtif Generasi Z di Kota Bandung", "penulis": "Rista Asmaya Sari, Rola Manjaleni", "tahun": 2025, "isi": "Menganalisis pengaruh literasi keuangan, penggunaan e-money, dan pengendalian diri terhadap perilaku konsumtif Generasi Z di Bandung. Literasi keuangan berpengaruh negatif, sedangkan penggunaan e-money meningkatkan perilaku konsumtif secara signifikan. Pengendalian diri menjadi moderator efektif."},
    {"doc_id": "JRN_12", "judul": "Implementasi Algoritma Random Forest Dalam Klasifikasi Risiko Gagal Bayar Kartu Kredit Pada Nasabah Bank", "penulis": "Nur Hazizah, Sharipuddin, Ayu Feranika", "tahun": 2025, "isi": "Menerapkan algoritma Random Forest untuk mengklasifikasikan risiko gagal bayar kartu kredit nasabah bank menggunakan 30.000 data. Model menghasilkan akurasi 82 persen dengan variabel penentu utama status pembayaran historis, batas kredit limit, dan jumlah tagihan bulanan."},
    {"doc_id": "JRN_13", "judul": "Perbandingan Random Forest dan XGBoost dalam Prediksi Status Pinjaman Menggunakan Cross Validation dan Analisis Feature Importance", "penulis": "Josin Bahaswan, Sopingi, Herliyani Hasanah", "tahun": 2026, "isi": "Membandingkan kinerja Random Forest dan XGBoost pada prediksi status kredit pinjaman nasabah menggunakan pipeline Nested Cross Validation dan SMOTE. XGBoost mengungguli Random Forest dengan akurasi 91.67 persen berbanding 90.13 persen dengan fitur utama skor kredit dan rasio hutang."},
    {"doc_id": "JRN_14", "judul": "Analisis Sentimen Penggunaan Paylater pada Generasi Z di Twitter menggunakan Metode Naive Bayes Classifier", "penulis": "M. Bucci Ryando, Muchamad Iqbal, Kurnia Syahidah", "tahun": 2025, "isi": "Menganalisis sentimen publik Twitter mengenai penggunaan PayLater di kalangan Generasi Z dengan algoritma Naive Bayes dan text mining. Ditemukan dominasi opini kritis terkait jebakan hutang konsumtif, kesulitan manajemen keuangan pribadi, dan fenomena gestun saldo."},
    {"doc_id": "JRN_15", "judul": "Pengaruh Cashless Lifestyle, Promosi Digital Payment, dan Kemudahan Transaksi Terhadap Perilaku Impulsive Buying di Kalangan Gen Z", "penulis": "Eva Yulianti, Wardayani", "tahun": 2026, "isi": "Meneliti pengaruh gaya hidup cashless, promosi digital payment seperti cashback dan voucher, serta kemudahan transaksi terhadap impulsive buying Generasi Z di Medan. Ketiga faktor secara simultan berpengaruh positif dan signifikan terhadap belanja spontan tanpa perencanaan."},
    {"doc_id": "JRN_16", "judul": "The Role of Digital Financial Literacy in Moderating the Influence of Digital Payments on Overspending Behavior Among Generation Z in Surabaya", "penulis": "Kaisya Dinsa Novfrida, Ira Wikartika, Fani Khoirotunisa", "tahun": 2026, "isi": "Investigates perceived ease of use and usefulness of digital payments on overspending behavior among Gen Z in Surabaya. Perceived ease of use and usefulness significantly increase overspending, while digital financial literacy weakens the negative effect of ease of use."},
    {"doc_id": "JRN_17", "judul": "Application of The Random Forest Algorithm in Classifying the Tendency of Impulsive Purchasing Behavior Among Gen Z Consumers in E-Commerce Based on Flash Sale Features", "penulis": "Syifa Nurfadhilah, Mulkan Azhari", "tahun": 2026, "isi": "Applies Random Forest to classify Gen Z impulsive buying tendencies during e-commerce flash sales. Random Forest achieves 83.16 percent accuracy, with feature importance identifying limited stock urgency and discount depth as dominant stimuli."},
    {"doc_id": "JRN_18", "judul": "Retrieval-Augmented Large Language Model Using FAISS for Stock Recommendation on LQ45 Index Based on Technical and Fundamental Analysis", "penulis": "Murtiyoso, Imam Tahyudin, Berlilana", "tahun": 2026, "isi": "Proposes a Retrieval-Augmented Generation (RAG) framework utilizing FAISS vector similarity search and LLaMA model for structured financial prediction. Demonstrates that grounding LLMs on numerical and fundamental data effectively eliminates hallucinations."},
    {"doc_id": "JRN_19", "judul": "Komparasi Algoritme Random Forest dan XGBoosting dalam Klasifikasi Performa UMKM", "penulis": "Moh. Erkamim et al.", "tahun": 2023, "isi": "Membandingkan Random Forest dan XGBoosting dalam mengklasifikasikan performa kesehatan keuangan UMKM di masa krisis. XGBoosting unggul dengan F1-score 0.950 berbanding Random Forest 0.944, dengan fitur penting modal, liabilitas, laba rugi, dan kas."},
    {"doc_id": "JRN_20", "judul": "Cashless Society: Cluster Analysis of Electronic Payment Users in E-Commerce", "penulis": "Shiddiq Sugiono, Reninta Dewi Nugraheni", "tahun": 2023, "isi": "Applies K-Medoids clustering on 519 Indonesian consumers to map electronic payment adoption in e-commerce. Identifies three prominent clusters: Gen Z employed workers, older Millennials, and Gen Z early adopters, all agreeing on ease of use as the primary driver of digital transactions."}
]

# ==============================================================================
# ENGINE STKI SHARED CACHE
# ==============================================================================
@st.cache_resource
def load_engine_stki():
    stemmer = StemmerFactory().create_stemmer()
    stop = set(StopWordRemoverFactory().get_stop_words()).union(
        {"dan", "yang", "di", "ke", "dari", "ini", "itu", "pada", "the", "and", "of", "in", "to", "a", "with"}
    )
    clean_docs = [
        " ".join([stemmer.stem(t) for t in re.sub(r'[^a-zA-Z\s]', ' ', d['isi'].lower()).split() if t not in stop and len(t) > 2])
        for d in KORPUS_20
    ]
    N = len(clean_docs)
    toks = [d.split() for d in clean_docs]
    lens = [len(t) for t in toks]
    avgdl = sum(lens) / N

    df_d = {}
    for d in toks:
        for w in set(d): df_d[w] = df_d.get(w, 0) + 1
    vocab = sorted(list(df_d.keys()))

    idf_t = {w: math.log10(N / df_d[w]) for w in vocab}
    d_vecs = []
    for d in toks:
        c = Counter(d)
        v = [c[w] * idf_t[w] if w in c else 0.0 for w in vocab]
        norm = math.sqrt(sum(x**2 for x in v))
        d_vecs.append([x / norm if norm > 0 else 0.0 for x in v])

    idf_b = {w: math.log(1 + (N - df + 0.5) / (df + 0.5)) for w, df in df_d.items()}

    embed = SentenceTransformer('all-MiniLM-L6-v2')
    embs = embed.encode([f"{d['judul']} {d['isi']}" for d in KORPUS_20], convert_to_numpy=True)
    faiss.normalize_L2(embs)
    idx_f = faiss.IndexFlatIP(embs.shape[1])
    idx_f.add(embs)
    return toks, lens, avgdl, vocab, idf_t, d_vecs, idf_b, embed, idx_f

@st.cache_resource
def alat_praproses():
    stemmer = StemmerFactory().create_stemmer()
    stop = set(StopWordRemoverFactory().get_stop_words()).union(
        {"dan", "yang", "di", "ke", "dari", "ini", "itu", "pada", "the", "and", "of", "in", "to", "a", "with"}
    )
    return stemmer, stop

def praproses_kueri(q):
    # Kueri diproses sama seperti dokumen (stemming + stopword)
    stemmer, stop = alat_praproses()
    teks = re.sub(r'[^a-zA-Z\s]', ' ', q.lower())
    return [stemmer.stem(t) for t in teks.split() if t not in stop and len(t) > 2]

# ==============================================================================
# MENU NAVIGASI SIDEBAR (PILIH MODUL)
# ==============================================================================
st.sidebar.title("💳 Menu Presentasi")
pilihan_menu = st.sidebar.radio(
    "PILIH MODUL:",
    (
        "1. 💳 Deteksi Overspending",
        "2. 🔍 Mesin Pencari STKI (20 Jurnal)"
    )
)

# ==============================================================================
# MODUL 1: PROTOTIPE
# ==============================================================================
if "1." in pilihan_menu:
    st.title("💳 Sistem Deteksi Risiko Overspending Gen Z")
    st.caption("Machine Learning (Random Forest) + RAG (ChromaDB & Modul OJK)")

    # Cari CSV di folder repo (Streamlit Cloud), lalu di Google Drive (Colab)
    NAMA_CSV = "data_simulasi_genz_3500.csv"
    FOLDER_APP = os.path.dirname(os.path.abspath(__file__))
    kandidat = [os.path.join(FOLDER_APP, NAMA_CSV), f"/content/drive/MyDrive/STKI&TA/{NAMA_CSV}"]
    path_dataset = next((p for p in kandidat if os.path.exists(p)), None)
    if path_dataset is None:
        st.error(f"File {NAMA_CSV} tidak ditemukan. Unggah file tersebut ke repositori, sejajar dengan app.py.")
        st.stop()
    df_dataset = pd.read_csv(path_dataset)

    @st.cache_resource
    def latih_rf():
        fitur = ['frekuensi_qris', 'pakai_paylater', 'respons_promo', 'skor_literasi']
        X = df_dataset[fitur]
        y = df_dataset['risiko_overspending']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
        model.fit(X_train, y_train)
        akurasi = accuracy_score(y_test, model.predict(X_test))
        return model, akurasi

    model_rf, akurasi_rf = latih_rf()

    @st.cache_resource
    def siapkan_rag():
        dokumen = [
            Document(page_content="Pedoman Mitigasi Paylater OJK: Batasi rasio cicilan Paylater maksimal 10-15% dari pendapatan per bulan agar terhindar dari gagal bayar dan skor kredit SLIK OJK tetap aman.", metadata={"sumber": "Modul_OJK_Paylater.pdf"}),
            Document(page_content="Pengendalian Belanja Impulsif: Berikan jeda 24 jam sebelum checkout promo diskon atau flash sale. Nonaktifkan notifikasi e-commerce malam hari untuk menekan belanja tanpa rencana.", metadata={"sumber": "Tips_Belanja_Bijak.pdf"}),
            Document(page_content="Prinsip Anggaran 50-30-20: Alokasikan 50% untuk kebutuhan operasional pokok, 30% untuk gaya hidup/hiburan, dan 20% disisihkan di awal untuk tabungan serta dana darurat.", metadata={"sumber": "Panduan_Budgeting.pdf"})
        ]
        pemotong = RecursiveCharacterTextSplitter(chunk_size=280, chunk_overlap=40)
        cuplikan = pemotong.split_documents(dokumen)
        embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        return Chroma.from_documents(cuplikan, embedding=embed)

    db_vektor = siapkan_rag()

    st.sidebar.header("⚙️ Mode Pengujian")
    mode = st.sidebar.radio("Pilih Mode:", ("1. Pilih dari Dataset (Batch)", "2. Input Manual"))

    if mode == "1. Pilih dari Dataset (Batch)":
        idx = st.sidebar.number_input("Pilih Baris Responden (0 - 3499):", 0, len(df_dataset)-1, 12)
        data_pilih = df_dataset.iloc[idx]
        qris = int(data_pilih['frekuensi_qris'])
        paylater = "Ya" if data_pilih['pakai_paylater'] == 1 else "Tidak"
        promo = int(data_pilih['respons_promo'])
        literasi = int(data_pilih['skor_literasi'])
        st.sidebar.info(f"ID: {data_pilih['id_responden']} | Usia: {data_pilih['usia']} th ({data_pilih['status_pekerjaan']})")
    else:
        qris = st.sidebar.slider("Transaksi QRIS per minggu:", 1, 45, 14)
        paylater = st.sidebar.radio("Pakai PayLater aktif?", ("Tidak", "Ya"), index=1)
        promo = st.sidebar.slider("Tergoda Promo/Diskon (1-5):", 1, 5, 4)
        literasi = st.sidebar.slider("Paham Anggaran (1-5):", 1, 5, 2)

    tombol = st.sidebar.button("Jalankan Inferensi Model")

    with st.expander(f"📊 Eksplorasi Data: data_simulasi_genz_3500.csv ({len(df_dataset)} Baris)", expanded=True):
        c1, c2 = st.columns(2)
        c1.metric("Total Sampel Responden", f"{len(df_dataset)} Baris")
        c2.metric("Akurasi Model Test", f"{akurasi_rf * 100:.1f}%")
        st.dataframe(df_dataset.head(25), use_container_width=True)

    if tombol:
        input_data = pd.DataFrame([{
            'frekuensi_qris': qris,
            'pakai_paylater': 1 if paylater == "Ya" else 0,
            'respons_promo': promo,
            'skor_literasi': literasi
        }])

        prediksi = model_rf.predict(input_data)[0]
        prob = model_rf.predict_proba(input_data)[0][1]

        col_kiri, col_kanan = st.columns(2)
        with col_kiri:
            st.subheader("1. Klasifikasi Risiko (Machine Learning)")
            if prediksi == 1:
                st.error("⚠️ STATUS: RISIKO TINGGI OVERSPENDING")
            else:
                st.success("✅ STATUS: RISIKO RENDAH (AMAN)")
            st.metric("Tingkat Probabilitas Risiko", f"{prob * 100:.1f}%")

        with col_kanan:
            st.subheader("2. Penarikan Panduan OJK (RAG ChromaDB)")
            query = "Batas aman cicilan paylater agar tidak gagal bayar" if prediksi == 1 else "Alokasi anggaran 50-30-20 dan dana darurat"
            st.caption(f"Kueri Semantik: *{query}*")
            hasil = db_vektor.similarity_search_with_score(query, k=1)
            teks_ojk = hasil[0][0].page_content
            sumber_ojk = hasil[0][0].metadata['sumber']
            st.info(f"Rujukan: **{sumber_ojk}**\n\n> *\"{teks_ojk}\"*")

        st.divider()
        st.subheader("3. Rekomendasi Finansial Terarah")
        if prediksi == 1:
            st.warning(f"Berdasarkan pedoman **{sumber_ojk}**, batasi penambahan cicilan kredit digital dan tetapkan limit pengeluaran harian.")
        else:
            st.info(f"Pola transaksi Anda terpantau sehat! Pertahankan disiplin anggaran sesuai pedoman **{sumber_ojk}**.")
    else:
        st.info("Pilih profil di menu sebelah kiri lalu klik tombol **Jalankan Inferensi Model**.")

# ==============================================================================
# MODUL 2: MESIN PENCARI STKI (20 KORPUS JURNAL ILMIAH ASLI)
# ==============================================================================
elif "2." in pilihan_menu:
    st.title("🔍 Mesin Pencari Literatur & Jurnal Ilmiah STKI")
    st.caption("Implementasi Sistem Temu Kembali Informasi pada 20 Dokumen Riset Cashless & Gen Z")

    toks, lens, avgdl, vocab, idf_t, d_vecs, idf_b, embed, idx_f = load_engine_stki()

    col_q1, col_q2 = st.columns([3, 1])
    q_input = col_q1.text_input("Kueri Pencarian:", "cashless")
    top_k = col_q2.slider("Top-K:", 1, 10, 4)

    metode_dipilih = st.selectbox(
        "Algoritma Temu Kembali:",
        ["Pencarian Semantik FAISS (Soal 3.b)", "Okapi BM25 (Soal 2.c)", "TF-IDF Cosine (Soal 02.a)"]
    )

    if st.button("Cari"):
        if metode_dipilih == "Pencarian Semantik FAISS (Soal 3.b)":
            qv = embed.encode([q_input], convert_to_numpy=True)
            faiss.normalize_L2(qv)
            scores, indices = idx_f.search(qv, top_k)
            res = [
                {"Doc ID": KORPUS_20[i]['doc_id'], "Judul": KORPUS_20[i]['judul'], "Skor Vektor": f"{scores[0][r]:.4f}", "Cuplikan": KORPUS_20[i]['isi']}
                for r, i in enumerate(indices[0])
            ]
            st.dataframe(pd.DataFrame(res), use_container_width=True)

        elif metode_dipilih == "Okapi BM25 (Soal 2.c)":
            scores = []
            for i, doc_toks in enumerate(toks):
                sc, c = 0.0, Counter(doc_toks)
                for w in praproses_kueri(q_input):
                    if w in c: sc += idf_b.get(w, 0.0) * (c[w] * 2.5) / (c[w] + 1.5 * (0.25 + 0.75 * (lens[i] / avgdl)))
                scores.append((i, sc))
            scores.sort(key=lambda x: x[1], reverse=True)
            res = [
                {"Doc ID": KORPUS_20[i]['doc_id'], "Judul": KORPUS_20[i]['judul'], "Skor BM25": f"{s:.4f}", "Cuplikan": KORPUS_20[i]['isi']}
                for r, (i, s) in enumerate(scores[:top_k])
            ]
            st.dataframe(pd.DataFrame(res), use_container_width=True)

        elif metode_dipilih == "TF-IDF Cosine (Soal 02.a)":
            qc = Counter(praproses_kueri(q_input))
            qv = [qc[w] * idf_t.get(w, 0.0) if w in qc else 0.0 for w in vocab]
            qnorm = math.sqrt(sum(x**2 for x in qv))
            qv_norm = [x / qnorm if qnorm > 0 else 0.0 for x in qv]
            scores = [(i, sum(a * b for a, b in zip(qv_norm, dv))) for i, dv in enumerate(d_vecs)]
            scores.sort(key=lambda x: x[1], reverse=True)
            res = [
                {"Doc ID": KORPUS_20[i]['doc_id'], "Judul": KORPUS_20[i]['judul'], "Cosine Sim": f"{s:.4f}", "Cuplikan": KORPUS_20[i]['isi']}
                for r, (i, s) in enumerate(scores[:top_k])
            ]
            st.dataframe(pd.DataFrame(res), use_container_width=True)