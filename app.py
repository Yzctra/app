import copy, csv, io, itertools, json, os, html, collections, numpy as np, cv2, joblib, streamlit as st
from PIL import Image, ImageOps
from features import ekstrak_dari_array

st.set_page_config(page_title="Klasifikasi Kematangan Rambutan", page_icon="🍒", layout="wide")

# ------------------------------------------------------------------ data kelas
KELAS = {
    "Mentah":          {"warna": "#3F8F4A", "ikon": "🟢", "ket": "Kulit dominan hijau, buah belum siap dipanen."},
    "Setengah Matang": {"warna": "#E0932B", "ikon": "🟠", "ket": "Kulit mulai berubah dari hijau ke kuning-merah."},
    "Matang":          {"warna": "#C4262E", "ikon": "🔴", "ket": "Kulit merah merata, buah siap dikonsumsi."},
    "Busuk":           {"warna": "#6B4A3A", "ikon": "🟤", "ket": "Kulit gelap kecokelatan, kualitas buah menurun."},
}

# ------------------------------------------------------------------ gaya (CSS)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Poppins', 'Segoe UI', sans-serif; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }

.hero { background: linear-gradient(120deg, #7E1018 0%, #B3202A 55%, #D4552F 100%);
        border-radius: 22px; padding: 2.2rem 2.4rem; color: #fff; position: relative; overflow: hidden;
        box-shadow: 0 14px 34px rgba(126,16,24,.28); margin-bottom: 1.4rem; }
.hero::after { content: "🍒"; position: absolute; right: 2rem; top: .4rem; font-size: 9rem; opacity: .16; }
.hero .badge { display: inline-block; background: rgba(255,255,255,.18); padding: .25rem .8rem;
               border-radius: 999px; font-size: .78rem; letter-spacing: .04em; margin-bottom: .8rem; }
.hero h1 { font-size: 2.1rem; font-weight: 700; margin: 0 0 .4rem; line-height: 1.25; color: #fff; }
.hero p { margin: 0; opacity: .92; font-size: .98rem; max-width: 640px; }
.chips { margin-top: 1.1rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
        padding: .3rem .85rem; border-radius: 999px; font-size: .8rem; font-weight: 500; }

.card { background: #fff; border-radius: 18px; padding: 1.3rem 1.5rem; border: 1px solid #EBDDD3;
        box-shadow: 0 4px 16px rgba(60,30,20,.06); height: 100%; }
.card h3 { margin: 0 0 .7rem; font-size: 1.02rem; font-weight: 600; color: #7E1018; }
.label { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #8A7268; font-weight: 600; }

.result { border-radius: 18px; padding: 1.5rem 1.6rem; color: #fff; box-shadow: 0 10px 26px rgba(0,0,0,.16); }
.result .name { font-size: 2rem; font-weight: 700; line-height: 1.15; margin: .2rem 0 .4rem; }
.result .desc { opacity: .95; font-size: .93rem; }

.bar-row { margin-bottom: .7rem; }
.bar-top { display: flex; justify-content: space-between; font-size: .88rem; font-weight: 500; margin-bottom: .25rem; }
.bar-bg { background: #F1E8E1; border-radius: 999px; height: 11px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; }

.mgrid { display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; }
.metric { background: #FBF3EC; border-radius: 14px; padding: .8rem 1rem; text-align: center; border: 1px solid #EBDDD3; }
.metric .v { font-size: 1.45rem; font-weight: 700; color: #7E1018; }
.metric .k { font-size: .74rem; color: #8A7268; text-transform: uppercase; letter-spacing: .06em; }

.step { display: flex; gap: .9rem; align-items: flex-start; margin-bottom: 1rem; }
.step .no { background: #B3202A; color: #fff; min-width: 34px; height: 34px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: .9rem; }
.step b { color: #2B1B17; } .step span { color: #6A564E; font-size: .9rem; }

.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 2px solid #EBDDD3; }
.stTabs [data-baseweb="tab"] { font-weight: 600; padding: .6rem 1.2rem; border-radius: 10px 10px 0 0; }
.stTabs [aria-selected="true"] { color: #B3202A; }
[data-testid="stFileUploader"] section { border: 2px dashed #D9B8A8; border-radius: 16px; background: #FFFBF8; }
[data-testid="stImage"] img { border-radius: 12px; }
[data-testid="stSidebar"] * { color: #F4E7DE !important; }
.tbl-wrap { overflow-x: auto; border: 1px solid #EBDDD3; border-radius: 12px; background: #fff; }
.tbl { width: 100%; border-collapse: collapse; font-size: .86rem; }
.tbl th { background: #F1E8E1; text-align: left; padding: .55rem .8rem; color: #7E1018; font-weight: 600; }
.tbl td { padding: .5rem .8rem; border-top: 1px solid #F1E8E1; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #2B1B17 0%, #1F1311 100%); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.sb-brand { display: flex; gap: .8rem; align-items: center; margin-bottom: 1.1rem; }
.sb-logo { width: 46px; height: 46px; border-radius: 14px; display: flex; align-items: center; justify-content: center;
           font-size: 1.5rem; background: linear-gradient(135deg, #B3202A, #D4552F); box-shadow: 0 6px 16px rgba(179,32,42,.45); }
.sb-title { font-weight: 700; font-size: 1.02rem; line-height: 1.2; color: #fff !important; }
.sb-sub { font-size: .74rem; opacity: .7; }
.sb-card { background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); border-radius: 14px; padding: .9rem 1rem; }
.sb-label { font-size: .66rem; text-transform: uppercase; letter-spacing: .1em; opacity: .55; }
.sb-val { font-size: .9rem; font-weight: 600; color: #fff !important; }
.sb-nim { font-size: .72rem; opacity: .65; line-height: 1.35; }
.sb-section { font-size: .68rem; text-transform: uppercase; letter-spacing: .12em; opacity: .6; margin: 1.3rem 0 .55rem; font-weight: 600; }
.sb-class { background: rgba(255,255,255,.05); border-radius: 10px; padding: .5rem .8rem; margin-bottom: .45rem; }
.sb-member { display: flex; gap: .7rem; align-items: center; padding: .3rem 0; }
.sb-avatar { min-width: 32px; height: 32px; border-radius: 50%; background: #B3202A; display: flex; align-items: center;
             justify-content: center; font-weight: 700; font-size: .85rem; color: #fff; }
.sb-chips { display: flex; flex-wrap: wrap; gap: .4rem; }
.sb-chips span { background: rgba(212,85,47,.18); border: 1px solid rgba(212,85,47,.45); padding: .22rem .7rem;
                 border-radius: 999px; font-size: .74rem; font-weight: 500; }
.sb-tip { margin-top: 1.3rem; background: rgba(224,147,43,.12); border: 1px solid rgba(224,147,43,.35);
          border-radius: 12px; padding: .8rem .95rem; font-size: .8rem; line-height: 1.5; }
.foot { text-align: center; color: #8A7268; font-size: .8rem; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def muat_model():
    return joblib.load("model_rambutan.joblib")

model = muat_model()
rgb = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2RGB)

def baca_gambar_upload(uploaded_file):
    """Decode gambar upload/kamera dengan orientasi EXIF yang benar."""
    try:
        image = Image.open(io.BytesIO(uploaded_file.getvalue()))
        image = ImageOps.exif_transpose(image).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise ValueError(f"Gambar tidak dapat dibaca: {exc}") from exc

def crop_tengah(img, persen=80):
    """Ambil area persegi di tengah agar input kamera lebih mirip crop objek saat training."""
    h, w = img.shape[:2]
    sisi = max(1, int(min(h, w) * (persen / 100.0)))
    x1 = max(0, (w - sisi) // 2)
    y1 = max(0, (h - sisi) // 2)
    return img[y1:y1 + sisi, x1:x1 + sisi].copy()

def suara_ovo(X):
    """Voting one-vs-one SVM: (jumlah suara per kelas, margin rata-rata kelas terpilih).
    Menggantikan softmax pada decision function 'ovr' yang hanya mencerminkan peringkat kelas."""
    sc, svc = model.named_steps["sc"], model.named_steps["m"]
    n = len(model.classes_)
    s2 = copy.copy(svc); s2.decision_function_shape = "ovo"
    d = s2.decision_function(sc.transform(X))[0]
    votes, marg = np.zeros(n), np.zeros(n)
    for (i, j), v in zip(itertools.combinations(range(n), 2), d):
        votes[i if v > 0 else j] += 1
        marg[i] += v; marg[j] -= v
    menang = int(np.argmax(votes + 1e-6 * marg))
    return votes, float(marg[menang] / (n - 1))

def tabel_html(rows):
    """Tabel HTML sederhana (tanpa pandas)."""
    if not rows:
        return ""
    kol = list(rows[0].keys())
    th = "".join(f"<th>{html.escape(str(k))}</th>" for k in kol)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(r[k]))}</td>" for k in kol) + "</tr>" for r in rows)
    return f"<div class='tbl-wrap'><table class='tbl'><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>"

def grafik_html(nilai, label=None, tinggi=120):
    """Diagram batang vertikal HTML (tanpa pandas)."""
    mx = max(max(nilai), 1e-9)
    bars = "".join(
        f"<div style='flex:1;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%'>"
        f"<div style='width:70%;background:#B3202A;border-radius:5px 5px 0 0;height:{max(v / mx * 100, 1):.1f}%' title='{v:.3f}'></div>"
        f"<div style='font-size:.65rem;color:#8A7268;margin-top:3px'>{label[i] if label else i}</div></div>"
        for i, v in enumerate(nilai))
    return f"<div style='display:flex;gap:3px;height:{tinggi}px;align-items:flex-end;padding-bottom:16px'>{bars}</div>"

# ------------------------------------------------------------------ sidebar
# Isi nama anggota di sini, format: ("Nama Lengkap", "NIM"). Kosongkan list ([]) untuk menyembunyikan bagian ini.
ANGGOTA = []

try:
    _ev = json.load(open("evaluasi.json", encoding="utf-8"))
    _akurasi = f"{_ev['model'][_ev['model_terbaik']]['akurasi_uji'] * 100:.1f}%"
except Exception:
    _akurasi = None

with st.sidebar:
    st.markdown("""
    <div class="sb-brand"><div class="sb-logo">🍒</div>
      <div><div class="sb-title">Rambutan Classifier</div><div class="sb-sub">Klasifikasi kematangan buah</div></div></div>
    <div class="sb-card">
      <div class="sb-label">Mata kuliah</div><div class="sb-val">Pengolahan Citra Digital</div>
      <div class="sb-label" style="margin-top:.7rem">Kelompok</div><div class="sb-val">Kelompok 6 · PCD-B</div>
      <div class="sb-label" style="margin-top:.7rem">Institusi</div><div class="sb-val">Universitas Trunojoyo Madura</div>
    </div>""", unsafe_allow_html=True)

    if ANGGOTA:
        baris = "".join(
            f"<div class='sb-member'><div class='sb-avatar'>{html.escape(n.strip()[:1].upper())}</div>"
            f"<div><div class='sb-val' style='font-size:.85rem'>{html.escape(n)}</div>"
            f"<div class='sb-nim'>{html.escape(nim)}</div></div></div>" for n, nim in ANGGOTA)
        st.markdown(f"<div class='sb-section'>Anggota Kelompok</div><div class='sb-card'>{baris}</div>",
                    unsafe_allow_html=True)

    kelas_html = "".join(
        f"<div class='sb-class' style='border-left:4px solid {v['warna']}'><div class='sb-val' style='font-size:.86rem'>{k}</div>"
        f"<div class='sb-nim'>{v['ket']}</div></div>" for k, v in KELAS.items())
    st.markdown(f"<div class='sb-section'>Kelas Keluaran</div>{kelas_html}", unsafe_allow_html=True)

    chips = ["SVM · RBF", f"{len(model.classes_)} kelas", "Input 128×128"]
    if _akurasi:
        chips.insert(0, f"Akurasi uji {_akurasi}")
    st.markdown("<div class='sb-section'>Ringkasan Model</div><div class='sb-chips'>"
                + "".join(f"<span>{c}</span>" for c in chips) + "</div>", unsafe_allow_html=True)

    st.markdown("""<div class="sb-tip"><b>💡 Tips foto</b><br>Gunakan foto satu buah dengan latar polos
      dan cahaya cukup agar segmentasi lebih akurat.</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ hero
st.markdown("""
<div class="hero">
  <div class="badge">PROYEK UAS · PENGOLAHAN CITRA DIGITAL</div>
  <h1>Klasifikasi Tingkat Kematangan Rambutan</h1>
  <p>Sistem klasifikasi otomatis berbasis citra digital yang mengenali kematangan buah rambutan
     dari warna dan tekstur kulitnya.</p>
  <div class="chips">
    <span class="chip">HSV · Warna</span><span class="chip">GLCM · Tekstur</span>
    <span class="chip">LBP · Pola Lokal</span><span class="chip">SVM · Klasifikasi</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_demo, tab_batch, tab_eval, tab_metode = st.tabs(["🔍  Demo Klasifikasi", "📂  Banyak Foto", "📈  Evaluasi Model", "🧠  Metode & Pipeline"])
st.session_state.setdefault("riwayat", [])
st.session_state.setdefault("last_key", None)

# ------------------------------------------------------------------ tab demo
with tab_demo:
    st.caption("📌 Hasil terbaik: letakkan satu buah di atas latar polos (kertas putih/meja kosong), tanpa tangan atau benda lain di dalam foto.")
    sumber = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True, label_visibility="collapsed")
    if sumber == "Unggah file":
        file = st.file_uploader("Unggah foto rambutan (JPG / PNG)", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto rambutan")

    if file:
        persen_crop = st.slider(
            "Area tengah yang dianalisis", min_value=50, max_value=100, value=80, step=5,
            help="Letakkan satu buah/kelompok rambutan di tengah. Nilai lebih kecil mempersempit area dan mengurangi latar belakang."
        )
    else:
        persen_crop = 80

    if not file:
        st.markdown("""
        <div class="card" style="text-align:center; padding:2.4rem 1.5rem; margin-top:.8rem;">
          <div style="font-size:3rem;">📷</div>
          <div style="font-weight:600; font-size:1.05rem; margin:.3rem 0;">Belum ada gambar</div>
          <div style="color:#8A7268; font-size:.92rem;">Unggah foto rambutan untuk melihat hasil segmentasi dan prediksi kematangannya.</div>
        </div>""", unsafe_allow_html=True)
    else:
        try:
            img_asli = baca_gambar_upload(file)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        # Dataset training dibentuk dari potongan bounding box YOLO.
        # Karena itu, kamera/upload dipotong terpusat sebelum ekstraksi fitur.
        img = crop_tengah(img_asli, persen_crop)
        st.caption("Pratinjau area yang akan dianalisis (pastikan rambutan berada di tengah):")
        st.image(rgb(img), use_container_width=True)

        with st.spinner("Memproses citra dan mengekstraksi fitur..."):
            X, pre, mask, seg = ekstrak_dari_array(img)
            pred = model.predict(X)[0]
            votes, margin = suara_ovo(X)

        info = KELAS.get(pred, {"warna": "#B3202A", "ikon": "🍒", "ket": ""})
        nlawan = len(model.classes_) - 1
        hsv = cv2.cvtColor(pre, cv2.COLOR_BGR2HSV)
        inside = mask > 0
        luas = inside.mean() * 100
        hmean, smean, vmean = [hsv[:, :, c][inside].mean() for c in range(3)]

        # Data latih: saturasi rata-rata objek tiap kelas berkisar 157-169 (std ~36). Jauh di bawah itu = foto di luar kondisi data latih.
        if smean < 100:
            st.warning(f"⚠️ Warna foto kurang jenuh (saturasi rata-rata {smean:.0f}, sedangkan data latih sekitar 160). "
                       "Kondisi foto berbeda dari data latih sehingga hasil bisa kurang andal. "
                       "Coba cahaya lebih terang dan hindari bayangan.")
        rasio_mask = float(inside.mean())
        if rasio_mask < 0.10:
            st.warning("Segmentasi hanya menangkap area yang sangat kecil. Atur area tengah, dekatkan kamera, dan gunakan latar polos.")
        elif rasio_mask > 0.90:
            st.warning("Segmentasi mencakup hampir seluruh gambar. Latar belakang mungkin ikut terbaca sebagai objek; coba perkecil area analisis atau gunakan latar polos.")
        kiri, kanan = st.columns([1, 1.15], gap="large")
        with kiri:
            st.markdown(f"""
            <div class="result" style="background:linear-gradient(135deg,{info['warna']},{info['warna']}CC);">
              <div class="label" style="color:rgba(255,255,255,.8);">Hasil Prediksi</div>
              <div class="name">{info['ikon']} {pred}</div>
              <div class="desc">{info['ket']}</div>
            </div>""", unsafe_allow_html=True)
            st.markdown("<div style='height:.9rem'></div>", unsafe_allow_html=True)
            kartu = "".join(
                f"<div class='metric'><div class='v'>{v}</div><div class='k'>{k}</div></div>"
                for v, k in [(f"{luas:.0f}%", "Luas objek"), (f"{hmean:.0f}", "Rata-rata Hue"),
                             (f"{smean:.0f}", "Rata-rata Saturasi"), (f"{vmean:.0f}", "Rata-rata Value")])
            st.markdown(f"<div class='mgrid'>{kartu}</div>", unsafe_allow_html=True)

        with kanan:
            urut = np.argsort(-votes)
            baris = ""
            for i in urut:
                k = model.classes_[i]
                w = KELAS.get(k, {}).get("warna", "#B3202A")
                pct = votes[i] / nlawan * 100
                baris += f"""<div class="bar-row"><div class="bar-top"><span>{k}</span><span>{int(votes[i])} dari {nlawan} suara</span></div>
                <div class="bar-bg"><div class="bar-fill" style="width:{max(pct, 2):.0f}%; background:{w};"></div></div></div>"""
            st.markdown(f"""<div class="card"><h3>Suara SVM Tiap Kelas</h3>{baris}
            <div style="color:#8A7268; font-size:.76rem; margin-top:.4rem;">SVM membandingkan setiap pasang kelas (one-vs-one);
            kelas dengan suara terbanyak menjadi prediksi. Margin rata-rata kelas terpilih: <b>{margin:.2f}</b>
            (makin besar, makin jauh dari batas keputusan).</div></div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)
        st.markdown("#### Tahapan Pengolahan Citra")
        c = st.columns(4)
        tahap = [(rgb(img), "1 · Area objek terpilih"), (rgb(pre), "2 · Resize 128×128 + blur"),
                 (mask, "3 · Mask segmentasi (Otsu)"), (rgb(seg), "4 · Hasil segmentasi")]
        for col, (im, cap) in zip(c, tahap):
            col.image(im, caption=cap, use_container_width=True)
        st.caption(f"Vektor fitur gabungan HSV + GLCM + LBP berdimensi {X.shape[1]}, diproses oleh SVM.")

        f = X[0]
        with st.expander("📊 Visualisasi fitur yang dilihat model", expanded=False):
            g1, g2, g3 = st.columns(3)
            g1.markdown("**Histogram Hue (16 bin)**"); g1.markdown(grafik_html(f[:16]), unsafe_allow_html=True)
            g2.markdown("**Histogram Saturation (8 bin)**"); g2.markdown(grafik_html(f[16:24]), unsafe_allow_html=True)
            g3.markdown("**Histogram LBP (10 pola)**"); g3.markdown(grafik_html(f[47:57]), unsafe_allow_html=True)
            glcm = dict(zip(["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation", "ASM"], f[41:47]))
            st.markdown("**Fitur tekstur GLCM**")
            st.markdown(tabel_html([{k: round(float(v), 4) for k, v in glcm.items()}]), unsafe_allow_html=True)

        kunci = (file.name, file.size)
        if st.session_state.last_key != kunci:
            st.session_state.last_key = kunci
            st.session_state.riwayat.insert(0, {"File": file.name, "Prediksi": pred,
                                                "Suara SVM": f"{int(votes.max())}/{nlawan}"})

    if st.session_state.riwayat:
        st.markdown("#### 🕘 Riwayat Prediksi (sesi ini)")
        st.markdown(tabel_html(st.session_state.riwayat), unsafe_allow_html=True)
        if st.button("Hapus riwayat"):
            st.session_state.riwayat = []; st.session_state.last_key = None; st.rerun()

# ------------------------------------------------------------------ tab banyak foto
with tab_batch:
    st.markdown("Unggah beberapa foto sekaligus. Hasilnya berupa tabel yang bisa diunduh sebagai CSV.")
    banyak = st.file_uploader("Unggah banyak foto rambutan", type=["jpg", "jpeg", "png"],
                              accept_multiple_files=True, key="batch")
    if banyak:
        baris, gagal = [], []
        bar = st.progress(0.0, text="Memproses...")
        for i, fl in enumerate(banyak):
            try:
                im = baca_gambar_upload(fl)
            except ValueError:
                im = None
            if im is None:
                gagal.append(fl.name); continue
            Xb = ekstrak_dari_array(im)[0]
            vb, _ = suara_ovo(Xb)
            baris.append({"File": fl.name, "Prediksi": model.predict(Xb)[0],
                          "Suara SVM": f"{int(vb.max())}/{len(model.classes_) - 1}"})
            bar.progress((i + 1) / len(banyak), text=f"Memproses {i + 1}/{len(banyak)}")
        bar.empty()
        if baris:
            ring = collections.Counter(r["Prediksi"] for r in baris)
            cols = st.columns(len(ring))
            for col, (k, n) in zip(cols, ring.most_common()):
                col.markdown(f"<div class='metric'><div class='v'>{n}</div><div class='k'>{k}</div></div>", unsafe_allow_html=True)
            st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
            st.markdown(tabel_html(baris), unsafe_allow_html=True)
            buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(baris[0].keys())); w.writeheader(); w.writerows(baris)
            st.download_button("⬇️ Unduh hasil (CSV)", buf.getvalue().encode("utf-8"),
                               "hasil_klasifikasi_rambutan.csv", "text/csv")
        if gagal:
            st.warning("File tidak dapat dibaca: " + ", ".join(gagal))

# ------------------------------------------------------------------ tab evaluasi
with tab_eval:
    ev = None
    if os.path.exists("evaluasi.json"):
        try:
            ev = json.load(open("evaluasi.json", encoding="utf-8"))
        except Exception:
            st.error("File evaluasi.json tidak dapat dibaca. Buat ulang dari notebook.")
    if not ev:
        st.markdown("""<div class="card" style="text-align:center; padding:2rem 1.5rem;">
          <div style="font-size:2.6rem;">📈</div>
          <div style="font-weight:600; font-size:1.05rem; margin:.3rem 0;">Hasil evaluasi belum dimuat</div>
          <div style="color:#8A7268; font-size:.92rem;">Jalankan sel ekspor di akhir notebook, lalu letakkan file
          <b>evaluasi.json</b> di folder yang sama dengan app.py dan muat ulang halaman ini.</div></div>""",
                    unsafe_allow_html=True)
    else:
        kelas, mdl = ev["kelas"], ev["model"]
        jd = ev.get("jumlah_data", {})
        st.caption(f"Model yang dipakai di aplikasi: **{ev.get('model_terbaik', '-')}**"
                   + (f" · data latih {jd.get('latih')} · data uji {jd.get('uji')}" if jd else ""))
        if ev.get("distribusi"):
            st.caption("Distribusi dataset: " + " · ".join(f"{k} {v}" for k, v in ev["distribusi"].items())
                       + f" (total {sum(ev['distribusi'].values())} gambar)")
        kols = st.columns(len(mdl))
        for col, (nama, d) in zip(kols, mdl.items()):
            col.markdown(f"""<div class="card"><h3>{nama}</h3>
              <div class="mgrid"><div class="metric"><div class="v">{d['akurasi_uji']*100:.1f}%</div><div class="k">Akurasi uji</div></div>
              <div class="metric"><div class="v">{d['akurasi_cv']*100:.1f}%</div><div class="k">Akurasi CV (5-fold)</div></div></div>
              <div style="color:#8A7268; font-size:.78rem; margin-top:.6rem;">Parameter: {d['parameter']}</div></div>""",
                          unsafe_allow_html=True)
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        pilih = st.radio("Tampilkan detail model", list(mdl), horizontal=True,
                         index=list(mdl).index(ev["model_terbaik"]) if ev.get("model_terbaik") in mdl else 0)
        d = mdl[pilih]
        cm = np.array(d["confusion_matrix"])
        kiri, kanan = st.columns(2, gap="large")
        with kiri:
            mx = max(cm.max(), 1)
            head = "".join(f"<th style='padding:.4rem .5rem;font-size:.75rem;color:#8A7268'>{k}</th>" for k in kelas)
            rows = ""
            for i, k in enumerate(kelas):
                cells = "".join(
                    f"<td style='text-align:center;padding:.55rem;font-weight:600;border-radius:8px;"
                    f"background:rgba(179,32,42,{0.08 + 0.85 * cm[i][j] / mx:.2f});"
                    f"color:{'#fff' if cm[i][j] / mx > .5 else '#2B1B17'}'>{cm[i][j]}</td>" for j in range(len(kelas)))
                rows += f"<tr><td style='font-size:.78rem;color:#8A7268;padding-right:.6rem'>{k}</td>{cells}</tr>"
            st.markdown(f"""<div class="card"><h3>Confusion Matrix · {pilih}</h3>
              <table style="width:100%;border-collapse:separate;border-spacing:4px"><tr><th></th>{head}</tr>{rows}</table>
              <div style="color:#8A7268;font-size:.76rem;margin-top:.5rem;">Baris = kelas sebenarnya, kolom = prediksi.</div></div>""",
                        unsafe_allow_html=True)
        with kanan:
            rep = d["report"]
            tbl = [{"Kelas": k, "Precision": round(rep[k]["precision"], 3), "Recall": round(rep[k]["recall"], 3),
                    "F1-score": round(rep[k]["f1-score"], 3), "Jumlah uji": int(rep[k]["support"])}
                   for k in kelas if k in rep]
            if "macro avg" in rep:
                ma = rep["macro avg"]
                tbl.append({"Kelas": "Rata-rata (macro)", "Precision": round(ma["precision"], 3), "Recall": round(ma["recall"], 3),
                            "F1-score": round(ma["f1-score"], 3), "Jumlah uji": int(ma["support"])})
            st.markdown("<h3 style='margin:.2rem 0 .6rem;font-size:1.02rem;font-weight:600;color:#7E1018'>Laporan per Kelas</h3>", unsafe_allow_html=True)
            st.markdown(tabel_html(tbl), unsafe_allow_html=True)

# ------------------------------------------------------------------ tab metode
with tab_metode:
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""<div class="card"><h3>Alur Sistem</h3>
        <div class="step"><div class="no">1</div><div><b>Praproses</b><br><span>Resize 128×128 dan Gaussian blur 3×3 untuk mengurangi noise.</span></div></div>
        <div class="step"><div class="no">2</div><div><b>Segmentasi</b><br><span>Otsu pada kanal Saturation, operasi morfologi, lalu ambil komponen terbesar.</span></div></div>
        <div class="step"><div class="no">3</div><div><b>Ekstraksi Fitur</b><br><span>Histogram dan statistik HSV, fitur tekstur GLCM, serta histogram LBP.</span></div></div>
        <div class="step"><div class="no">4</div><div><b>Klasifikasi</b><br><span>Fitur dinormalisasi (StandardScaler) lalu diklasifikasi oleh SVM.</span></div></div>
        </div>""", unsafe_allow_html=True)
    with b:
        st.markdown("""<div class="card"><h3>Fitur yang Digunakan</h3>
        <div class="step"><div class="no">H</div><div><b>HSV (warna)</b><br><span>Histogram Hue 16 bin, Saturation 8 bin, Value 8 bin, serta mean, standar deviasi, dan skewness tiap kanal.</span></div></div>
        <div class="step"><div class="no">G</div><div><b>GLCM (tekstur)</b><br><span>Contrast, dissimilarity, homogeneity, energy, correlation, dan ASM pada 4 arah.</span></div></div>
        <div class="step"><div class="no">L</div><div><b>LBP (pola lokal)</b><br><span>Local Binary Pattern uniform (P=8, R=1) dalam bentuk histogram.</span></div></div>
        <div class="step"><div class="no">K</div><div><b>Kelas keluaran</b><br><span>Mentah, Setengah Matang, Matang, dan Busuk.</span></div></div>
        </div>""", unsafe_allow_html=True)

st.markdown("<div class='foot'>Kelompok 6 PCD-B · Universitas Trunojoyo Madura · Streamlit, OpenCV, scikit-learn</div>",
            unsafe_allow_html=True)
