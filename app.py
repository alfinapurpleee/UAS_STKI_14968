import html, math, re
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import requests
import streamlit as st
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from korpus import KORPUS_20

st.set_page_config(page_title="Temu: Literatur Cashless Gen Z", page_icon="🔎", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Plus+Jakarta+Sans:wght@400;600&display=swap');
html,body,p,label,input,button,li{font-family:'Plus Jakarta Sans',sans-serif}
h1,h2,h3{font-family:'Fraunces',Georgia,serif!important}
.block-container{padding-top:5rem}
.hero{background:#6b4a9e;padding:1.8rem 2rem;border-radius:18px;margin-bottom:1.4rem;border-bottom:6px solid #ffb3d1}
.hero h1{color:#fff;margin:0 0 .6rem;font-size:2rem}.hero p{color:#fff0f8;margin:0;max-width:60ch}
[data-testid="stMetric"]{background:#fff;border:1px solid #f0ddef;border-top:4px solid #d9679f;border-radius:12px;padding:1rem}
.kartu{background:#fff;border:1px solid #f0ddef;border-left:5px solid #d9679f;border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem}
.kartu b{display:block;margin:.3rem 0;font-size:1.05rem}.kartu p{margin:0;color:#665577;font-size:.93rem}
.kode{background:#fde4f1;color:#94306a;border-radius:6px;padding:.1rem .5rem;font-size:.8rem}
.skor{float:right;font-size:.8rem;color:#d9679f}
.stApp{background:radial-gradient(at 8% 12%,#ffd3e6 0,transparent 42%),radial-gradient(at 92% 8%,#e6d6ff 0,transparent 38%),radial-gradient(at 85% 88%,#dccbff 0,transparent 42%),radial-gradient(at 12% 92%,#ffd6ec 0,transparent 40%),#fdf6fb;background-attachment:fixed}
[data-testid="stHeader"]{background:rgba(255,255,255,.65);backdrop-filter:blur(12px)}
@media (min-width:900px){
 [data-testid="stTopNav"]{position:fixed;top:.6rem;left:50%;transform:translateX(-50%);width:min(860px,70vw);justify-content:center!important}
}
[data-testid="stTopNavLink"]{border-radius:999px;padding:.3rem .8rem}
.hero{position:relative;overflow:hidden;text-align:center;background:linear-gradient(120deg,#6b4a9e,#9b6fc4 60%,#d9679f)!important;box-shadow:0 18px 40px -18px #6b4a9e99}
.hero p{margin:0 auto!important}
.hero::before,.hero::after{content:"";position:absolute;border-radius:50%;background:#ffb3d1;opacity:.22;width:170px;height:170px;top:-70px;right:-40px}
.hero::after{background:#e3ccff;left:-60px;right:auto;top:auto;bottom:-90px}
[data-testid="stMetric"]{text-align:center;box-shadow:0 10px 24px -16px #6b4a9e80}
[data-testid="stMetric"] *{justify-content:center}
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"],[data-testid="stColumn"]:nth-child(2) .kartu{border-color:#a77bd8}
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"],[data-testid="stColumn"]:nth-child(3) .kartu{border-color:#e98bbd}
h2,h3{text-align:center}
[data-testid="stTopNavLink"][aria-current="page"]{background:#f3d9f5}
.stApp{background-size:180% 180%!important;animation:latar 14s ease-in-out infinite alternate}
.hero{background-size:250% 250%!important;animation:aliran 8s ease-in-out infinite alternate}
.hero::before,.hero::after{animation:melayang 6s ease-in-out infinite alternate}
.hero::after{animation-delay:-3s}
@keyframes latar{0%{background-position:0% 0%}50%{background-position:100% 40%}100%{background-position:30% 100%}}
@keyframes aliran{from{background-position:0% 50%}to{background-position:100% 50%}}
@keyframes melayang{from{transform:translate(0,0) scale(1)}to{transform:translate(30px,20px) scale(1.25)}}
@media (prefers-reduced-motion:reduce){.stApp,.hero,.hero::before,.hero::after{animation:none!important}}
</style>""", unsafe_allow_html=True)

FITUR = ["frekuensi_qris", "pakai_paylater", "respons_promo", "skor_literasi"]
METODE = ["Hibrida (BM25 + Semantik)", "BM25", "TF-IDF", "Semantik (FAISS)"]
# Catatan ilustrasi buatan sendiri, bukan dokumen resmi lembaga mana pun
CATATAN = [
    ("TIP_01", "Catatan ilustrasi: PayLater", "Batasi cicilan PayLater sekitar 10 sampai 15 persen pendapatan bulanan agar tidak gagal bayar."),
    ("TIP_02", "Catatan ilustrasi: belanja impulsif", "Beri jeda 24 jam sebelum checkout saat promo atau flash sale, dan matikan notifikasi belanja di malam hari."),
    ("TIP_03", "Catatan ilustrasi: anggaran 50-30-20", "Alokasikan 50 persen untuk kebutuhan, 30 persen untuk gaya hidup, dan 20 persen untuk tabungan serta dana darurat."),
]
DOKUMEN = [(d["doc_id"], d["judul"], d["isi"]) for d in KORPUS_20] + CATATAN
UJI = {
    "cashless payment efficiency young consumers": {"JRN_01", "JRN_05", "JRN_06", "JRN_07", "JRN_09", "JRN_20"},
    "paylater debt consumer sentiment credit": {"JRN_12", "JRN_13", "JRN_14"},
    "overspending impulsive buying behavior": {"JRN_01", "JRN_02", "JRN_03", "JRN_04", "JRN_15", "JRN_16", "JRN_17"},
    "dampak pembayaran nontunai terhadap perilaku belanja impulsif gen z": {"JRN_01", "JRN_04", "JRN_09", "JRN_11", "JRN_15", "JRN_16"},
}


@st.cache_data
def muat_data():
    return pd.read_csv(Path(__file__).parent / "data_simulasi_genz_3500.csv")


@st.cache_resource
def alat():
    stop = set(StopWordRemoverFactory().get_stop_words()) | {"the", "and", "of", "in", "to", "a", "with", "on"}
    return StemmerFactory().create_stemmer(), stop


def token(teks):
    stemmer, stop = alat()
    kata = re.sub(r"[^a-z\s]", " ", teks.lower()).split()
    return [stemmer.stem(k) for k in kata if k not in stop and len(k) > 2]


@st.cache_resource(show_spinner="Menyiapkan indeks pencarian...")
def indeks():
    toks = [token(f"{j} {i}") for _, j, i in DOKUMEN]
    tfidf = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True)
    matriks = tfidf.fit_transform(toks)
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    emb = np.asarray(model.encode([f"{j}. {i}" for _, j, i in DOKUMEN]), dtype="float32")
    faiss.normalize_L2(emb)
    fx = faiss.IndexFlatIP(emb.shape[1])
    fx.add(emb)
    return toks, tfidf, matriks, model, fx


def skor(q, metode):
    toks, tfidf, matriks, model, fx = indeks()
    n = len(toks)
    if metode == "TF-IDF":
        return (matriks @ tfidf.transform([token(q)]).T).toarray().ravel()
    if metode == "BM25":
        rata = sum(map(len, toks)) / n
        df = Counter(w for d in toks for w in set(d))
        hasil = np.zeros(n)
        for i, d in enumerate(toks):
            tf = Counter(d)
            for w in token(q):
                if tf[w]:
                    idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                    hasil[i] += idf * tf[w] * 2.5 / (tf[w] + 1.5 * (0.25 + 0.75 * len(d) / rata))
        return hasil
    if metode.startswith("Semantik"):
        v = np.asarray(model.encode([q]), dtype="float32")
        faiss.normalize_L2(v)
        s, idx = fx.search(v, n)
        hasil = np.zeros(n)
        hasil[idx[0]] = s[0]
        return hasil
    # Hibrida: Reciprocal Rank Fusion; skor BM25 nol tidak ikut dihitung
    hasil = np.zeros(n)
    for m in ("BM25", "Semantik"):
        s = skor(q, m)
        for r, i in enumerate(np.argsort(-s, kind="stable")):
            if m != "BM25" or s[i] > 0:
                hasil[i] += 1 / (60 + r + 1)
    return hasil


def cari(q, metode, k):
    s = skor(q, metode)
    urut = np.argsort(-s, kind="stable")[:k]
    return [(*DOKUMEN[i], float(s[i])) for i in urut if s[i] > 0]


def kartu(i, judul, isi, s=None):
    nilai = "" if s is None else f'<span class="skor">skor {s:.4f}</span>'
    st.markdown(f'<div class="kartu"><span class="kode">{i}</span>{nilai}<b>{html.escape(judul)}</b>'
                f'<p>{html.escape(isi)}</p></div>', unsafe_allow_html=True)


def rahasia(nama, bawaan=""):
    try:
        return st.secrets[nama]
    except Exception:  # secrets belum diatur
        return bawaan


def jawab(q, sumber):
    kunci = rahasia("GEMINI_API_KEY", "")
    model = rahasia("GEMINI_MODEL", "gemini-3.5-flash-lite")
    konteks = "\n".join(f"[{i}] {j}: {isi}" for i, j, isi, _ in sumber)
    prompt = ("Jawab dalam bahasa Indonesia HANYA berdasarkan konteks. Sebut kode sumber seperti [JRN_01] "
              "di setiap klaim. Jika konteks tidak memuat jawabannya, katakan tidak ditemukan.\n\n"
              f"Konteks:\n{konteks}\n\nPertanyaan: {q}")
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      headers={"x-goog-api-key": kunci},
                      json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=60)
    r.raise_for_status()
    return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])


@st.cache_resource
def latih():
    d = muat_data()
    xa, xu, ya, yu = train_test_split(d[FITUR], d["risiko_overspending"], test_size=0.2,
                                      random_state=42, stratify=d["risiko_overspending"])
    daftar = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Naive Bayes": GaussianNB(),
    }
    tabel, cm = [], {}
    for nama, m in daftar.items():
        p = m.fit(xa, ya).predict(xu)
        tabel.append({"Model": nama, "Akurasi": accuracy_score(yu, p), "F1": f1_score(yu, p)})
        cm[nama] = confusion_matrix(yu, p)
    return daftar, pd.DataFrame(tabel), cm


IKON = {"Beranda": "🏠", "Pencarian": "🔍", "Asisten RAG": "💬", "Evaluasi": "🎯", "Dataset": "📊", "Model": "🤖", "Prediksi": "🧮"}
# Menu di header
pg = st.navigation([st.Page(lambda: None, title=h, icon=ikon, url_path=h.lower().replace(" ", "-"),
                            default=h == "Beranda") for h, ikon in IKON.items()], position="top")
pg.run()
halaman = pg.title

if halaman == "Beranda":
    st.markdown('<div class="hero"><h1>Temu kembali literatur cashless dan Gen&nbsp;Z</h1>'
                '<p>Cari jurnal dengan empat metode, tanyakan isinya ke asisten RAG, lalu cek risiko overspending.</p></div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    a.metric("Entri jurnal", len(KORPUS_20))
    b.metric("Responden (data simulasi)", f"{len(muat_data()):,}".replace(",", "."))
    c.metric("Metode pencarian", len(METODE))
    st.subheader("Yang bisa kamu lakukan")
    for kolom, (judul, isi) in zip(st.columns(3), [
        ("Cari literatur", "Bandingkan BM25, TF-IDF, semantik, dan hibrida pada kata kunci yang sama."),
        ("Tanya asisten", "Jawaban disusun dari dokumen yang diambil, lengkap dengan kode rujukan."),
        ("Cek risiko", "Atur kebiasaan transaksi dan lihat probabilitas dari Random Forest.")]):
        kolom.markdown(f'<div class="kartu"><b>{judul}</b><p>{isi}</p></div>', unsafe_allow_html=True)

elif halaman == "Pencarian":
    st.header("Pencarian dokumen")
    q = st.text_input("Kata kunci", "paylater dan hutang")
    m = st.selectbox("Metode", METODE)
    k = st.slider("Jumlah hasil", 1, 10, 5)
    if q.strip():
        hasil = cari(q, m, k)
        if not hasil:
            st.info("Tidak ada dokumen yang cocok. Coba kata kunci lain atau metode Semantik.")
        for i, j, isi, s in hasil:
            kartu(i, j, isi, s)

elif halaman == "Asisten RAG":
    st.header("Tanya jawab berbasis dokumen")
    q = st.chat_input("Contoh: apa pengaruh pembayaran cashless pada belanja impulsif?")
    if q:
        st.chat_message("user").write(q)
        sumber = cari(q, METODE[0], 4)
        with st.chat_message("assistant"):
            if not rahasia("GEMINI_API_KEY", ""):
                st.warning("Kunci API belum diisi, jadi hanya dokumen rujukan yang ditampilkan.")
            else:
                try:
                    st.write(jawab(q, sumber))
                except Exception as e:
                    st.error(f"Model bahasa gagal dipanggil: {e}")
            st.caption("Dokumen yang diambil")
            for i, j, isi, _ in sumber:
                kartu(i, j, isi)

elif halaman == "Evaluasi":
    st.header("Precision@5 tiap metode")
    st.caption("Label relevan ditentukan manual, sama seperti di notebook.")
    baris = [{"Kueri": q, **{m: sum(h[0] in gt for h in cari(q, m, 5)) / 5 for m in METODE}} for q, gt in UJI.items()]
    t = pd.DataFrame(baris)
    st.dataframe(t)
    st.bar_chart(t[METODE].mean())

elif halaman == "Dataset":
    st.header("Data simulasi responden")
    d = muat_data()
    st.bar_chart(d.groupby("status_pekerjaan")["risiko_overspending"].mean())
    st.caption("Proporsi responden berisiko per status pekerjaan")
    st.dataframe(d)

elif halaman == "Model":
    st.header("Perbandingan model")
    daftar, tabel, cm = latih()
    st.dataframe(tabel.style.format({"Akurasi": "{:.1%}", "F1": "{:.3f}"}))
    nama = st.selectbox("Confusion matrix", list(cm))
    st.table(pd.DataFrame(cm[nama], index=["Aktual aman", "Aktual berisiko"], columns=["Prediksi aman", "Prediksi berisiko"]))
    st.subheader("Faktor penentu (Random Forest)")
    st.bar_chart(pd.Series(daftar["Random Forest"].feature_importances_, index=FITUR))

else:
    st.header("Prediksi risiko overspending")
    qris = st.slider("Frekuensi QRIS", 1, 45, 12)
    paylater = st.radio("Pakai PayLater?", ["Tidak", "Ya"], horizontal=True)
    promo = st.slider("Tergoda promo (1-5)", 1, 5, 3)
    literasi = st.slider("Skor literasi (1-5)", 1, 5, 3)
    x = pd.DataFrame([[qris, int(paylater == "Ya"), promo, literasi]], columns=FITUR)
    p = latih()[0]["Random Forest"].predict_proba(x)[0, 1]
    st.metric("Probabilitas berisiko", f"{p:.1%}")
    st.progress(float(p))
