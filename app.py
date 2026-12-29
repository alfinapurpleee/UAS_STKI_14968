import html, json, math, re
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
DOKUMEN = [(d["doc_id"], d["judul"], d["isi"]) for d in KORPUS_20] 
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


def skor(q, metode):
    # Rumus sama dengan notebook UTS (cell 1 dan 5)
    toks, lens, avgdl, vocab, idf_t, d_vecs, idf_b, embed, idx_f = load_engine_stki()
    n = len(toks)
    if metode == "TF-IDF":
        qc = Counter(token(q))
        qv = np.array([qc[w] * idf_t[w] for w in vocab], dtype=float)
        norma = np.linalg.norm(qv)
        return np.array(d_vecs) @ (qv / norma if norma else qv)
    if metode == "BM25":
        hasil = np.zeros(n)
        for i, d in enumerate(toks):
            c = Counter(d)
            for w in token(q):
                if w in c:
                    hasil[i] += idf_b[w] * c[w] * 2.5 / (c[w] + 1.5 * (0.25 + 0.75 * lens[i] / avgdl))
        return hasil
    if metode.startswith("Semantik"):
        v = embed.encode([q], convert_to_numpy=True)
        faiss.normalize_L2(v)
        s, idx = idx_f.search(v, n)
        hasil = np.zeros(n)
        hasil[idx[0]] = s[0]
        return hasil
    # Hibrida (tambahan, bukan bagian notebook): Reciprocal Rank Fusion
    hasil = np.zeros(n)
    for m in ("BM25", "Semantik"):
        s = skor(q, m)
        for r, i in enumerate(np.argsort(-s, kind="stable")):
            if m != "BM25" or s[i] > 0:
                hasil[i] += 1 / (60 + r + 1)
    return hasil


def jalankan_uts(nomor):
    """Menjalankan kode sel notebook apa adanya, hasilnya ditampilkan di web."""
    sel = json.loads((Path(__file__).parent / "uts.ipynb").read_text(encoding="utf-8"))["cells"]
    ruang = {"KORPUS_20": KORPUS_20, "load_engine_stki": load_engine_stki,
             "print": lambda *a, **k: st.text(" ".join(map(str, a))),
             "display": lambda x: st.dataframe(x, hide_index=True)}
    with st.spinner("Menghitung..."):
        # sel berikutnya memakai variabel dari sel sebelumnya, jadi dijalankan berurutan
        for i in range(2, nomor + 1):
            kode = re.sub(r"^from app import .*$", "", "".join(sel[i]["source"]), flags=re.M)
            tampil = i == nomor
            ruang["print"] = (lambda *a, **k: st.text(" ".join(map(str, a)))) if tampil else (lambda *a, **k: None)
            ruang["display"] = (lambda x: st.dataframe(x, hide_index=True)) if tampil else (lambda x: None)
            exec(kode, ruang)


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


IKON = {"Beranda": "🏠", "Pencarian": "🔍", "Asisten RAG": "💬", "Evaluasi": "🎯", "Jawaban UTS": "📝", "Dataset": "📊", "Model": "🤖", "Prediksi": "🧮"}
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

elif halaman == "Jawaban UTS":
    st.header("Jawaban UTS dari notebook")
    pilihan = {"Soal 01": 2, "Soal 02": 3, "Soal 03 Bagian A": 4, "Bagian B": 5}
    soal = st.segmented_control("Bagian", list(pilihan), default="Soal 01")
    if soal:
        jalankan_uts(pilihan[soal])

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
    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri, st.container(border=True):
        st.markdown("**Kebiasaan transaksimu**")
        qris = st.slider("Frekuensi QRIS", 1, 45, 12)
        paylater = st.radio("Pakai PayLater?", ["Tidak", "Ya"], horizontal=True)
        promo = st.slider("Tergoda promo (1-5)", 1, 5, 3)
        literasi = st.slider("Skor literasi (1-5)", 1, 5, 3)

    model = latih()[0]["Random Forest"]
    isian = [qris, int(paylater == "Ya"), promo, literasi]
    peluang = lambda v: model.predict_proba(pd.DataFrame([v], columns=FITUR))[0, 1]
    p = peluang(isian)
    label, warna = (("Risiko rendah 🌷", "#8e6cc4") if p < 0.4 else
                    ("Perlu waspada 🌼", "#c27a2c") if p < 0.7 else ("Risiko tinggi 🚨", "#c2366f"))
    with kanan:
        st.markdown(f'''<div style="text-align:center">
<div style="width:220px;height:220px;margin:auto;border-radius:50%;display:grid;place-items:center;background:conic-gradient({warna} {p*360:.0f}deg,#f1dff0 0)">
<div style="width:170px;height:170px;border-radius:50%;background:#fff;display:grid;place-items:center;font-size:2.4rem;font-weight:600;color:{warna}">{p:.1%}</div></div>
<h3 style="color:{warna}">{label}</h3><p>Probabilitas berisiko menurut Random Forest</p></div>''', unsafe_allow_html=True)

    st.subheader("Bagaimana kalau kebiasaanmu berubah?")
    skenario = [("Status PayLater dibalik", [qris, 1 - isian[1], promo, literasi]),
                ("Godaan promo turun 1", [qris, isian[1], max(1, promo - 1), literasi]),
                ("Skor literasi naik 1", [qris, isian[1], promo, min(5, literasi + 1)])]
    for kolom, (nama, v) in zip(st.columns(3), skenario):
        baru = peluang(v)
        kolom.metric(nama, f"{baru:.1%}", f"{(baru - p) * 100:+.1f} poin", delta_color="inverse")

    st.subheader("Kamu dibanding rata-rata data simulasi")
    rata = muat_data()[["frekuensi_qris", "respons_promo", "skor_literasi"]].mean()
    st.dataframe(pd.DataFrame({"Faktor": ["Frekuensi QRIS", "Tergoda promo", "Skor literasi"],
                               "Kamu": [qris, promo, literasi], "Rata-rata": rata.round(1).values}),
                 hide_index=True, width="stretch")

    st.subheader("Saran untukmu")
    cocok = [c for c, syarat in zip(CATATAN, [paylater == "Ya", promo >= 3, True]) if syarat]
    for i, judul, isi in cocok:
        kartu(i, judul, isi)
    st.caption("Hasil berasal dari model yang dilatih pada data simulasi, bukan penilaian keuangan pribadi.")
