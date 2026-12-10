"""
IoTRoute - Smart IoT Network Routing
====================================
Simulasi Optimasi Jalur Komunikasi Antarperangkat Internet of Things
Menggunakan Algoritma Floyd-Warshall Berdasarkan Biaya dan Latency
dengan Kendala Bandwidth.

Proyek UAS Riset Operasi.
Seluruh data pada aplikasi ini adalah DATA SIMULASI HIPOTETIS,
bukan hasil pengukuran jaringan IoT sungguhan.

Tampilan: Dark Technology Dashboard.
Jalankan dengan:  streamlit run app.py
"""

import io
import math

import matplotlib

matplotlib.use("Agg")  # backend tanpa jendela, aman untuk server Streamlit
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import networkx as nx
import streamlit as st
import streamlit.components.v1 as components

# =============================================================================
# 1. DATA SIMULASI (TIDAK BOLEH DIUBAH - sesuai spesifikasi penelitian)
# =============================================================================
INF = math.inf

NODES = ["A", "B", "C", "D", "E", "F"]

# Graf tidak berarah: setiap koneksi berlaku dua arah.
EDGES = [
    {"u": "A", "v": "B", "cost": 4, "bandwidth": 20, "latency": 8},
    {"u": "A", "v": "C", "cost": 7, "bandwidth": 15, "latency": 3},
    {"u": "B", "v": "C", "cost": 2, "bandwidth": 10, "latency": 2},
    {"u": "B", "v": "D", "cost": 6, "bandwidth": 20, "latency": 4},
    {"u": "C", "v": "D", "cost": 3, "bandwidth": 15, "latency": 2},
    {"u": "C", "v": "E", "cost": 5, "bandwidth": 12, "latency": 7},
    {"u": "D", "v": "E", "cost": 2, "bandwidth": 8, "latency": 1},
    {"u": "D", "v": "F", "cost": 7, "bandwidth": 20, "latency": 3},
    {"u": "E", "v": "F", "cost": 3, "bandwidth": 15, "latency": 2},
]

# Kriteria optimasi. Biaya dan latency TIDAK dijumlahkan (satuan berbeda);
# Floyd-Warshall dijalankan terpisah untuk masing-masing atribut.
CRITERIA = {
    "cost": {"label": "Biaya minimum", "title": "Optimasi biaya", "unit": ""},
    "latency": {"label": "Latency minimum", "title": "Optimasi latency", "unit": " ms"},
}

# Posisi simpul pada gambar graf (hanya untuk tampilan).
POS = {
    "A": (0.0, 1.0),
    "B": (1.3, 2.0),
    "C": (1.3, 0.0),
    "D": (2.7, 1.9),
    "E": (2.7, 0.1),
    "F": (4.0, 1.0),
}

# Palet warna
CYAN = "#06B6D4"
CYAN_2 = "#22D3EE"
CANVAS = "#070E1D"  # latar kanvas topologi

# Opsional: isi nama/NIM Anda agar tampil di hero. Kosongkan jika tidak perlu.
IDENTITAS_MAHASISWA = ""


# =============================================================================
# 2. LOGIKA ALGORITMA
# =============================================================================
def filter_edges(edges, min_bandwidth):
    """Penyaringan bandwidth: koneksi dipakai hanya jika bandwidth >= kebutuhan.

    Mengembalikan (koneksi_memenuhi, koneksi_tidak_memenuhi).
    """
    eligible = [e for e in edges if e["bandwidth"] >= min_bandwidth]
    rejected = [e for e in edges if e["bandwidth"] < min_bandwidth]
    return eligible, rejected


def build_edge_lookup(edges):
    """Kamus (u, v) -> data koneksi, berlaku dua arah karena graf tidak berarah."""
    lookup = {}
    for e in edges:
        lookup[(e["u"], e["v"])] = e
        lookup[(e["v"], e["u"])] = e
    return lookup


LOOKUP = build_edge_lookup(EDGES)


def floyd_warshall(nodes, edges, weight_key):
    """Algoritma Floyd-Warshall (all-pairs shortest path).

    Parameter:
        nodes      : daftar nama simpul, mis. ["A", ..., "F"]
        edges      : koneksi yang SUDAH lolos penyaringan bandwidth
        weight_key : "cost" atau "latency" (atribut yang dijadikan bobot UTAMA)

    Pemutus seri (tie-break): jika dua jalur memiliki bobot utama yang sama,
    dipilih jalur dengan bobot sekunder lebih kecil (optimasi biaya -> latency,
    optimasi latency -> biaya). Bobot sekunder TIDAK mengubah nilai optimal
    bobot utama dan tidak menggabungkan biaya dengan latency.

    Mengembalikan:
        dist : matriks jarak terpendek (bobot utama) antar semua pasangan simpul
        nxt  : matriks next-hop; nxt[i][j] = simpul setelah i pada jalur terbaik i -> j
    """
    n = len(nodes)
    idx = {name: i for i, name in enumerate(nodes)}
    second_key = "latency" if weight_key == "cost" else "cost"

    # Inisialisasi: jarak diri sendiri 0, pasangan lain tak hingga.
    dist = [[INF] * n for _ in range(n)]   # bobot utama
    sec = [[INF] * n for _ in range(n)]    # bobot sekunder (hanya untuk memutus seri)
    nxt = [[None] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
        sec[i][i] = 0
        nxt[i][i] = i

    # Isi dengan bobot koneksi langsung (dua arah).
    for e in edges:
        i, j = idx[e["u"]], idx[e["v"]]
        w, w2 = e[weight_key], e[second_key]
        if (w, w2) < (dist[i][j], sec[i][j]):
            dist[i][j] = dist[j][i] = w
            sec[i][j] = sec[j][i] = w2
            nxt[i][j] = j
            nxt[j][i] = i

    # Tiga perulangan inti: k = simpul perantara, i = asal, j = tujuan.
    for k in range(n):
        for i in range(n):
            if dist[i][k] == INF:
                continue
            for j in range(n):
                if dist[k][j] == INF:
                    continue
                kandidat = (dist[i][k] + dist[k][j], sec[i][k] + sec[k][j])
                if kandidat < (dist[i][j], sec[i][j]):  # perbandingan leksikografis
                    dist[i][j], sec[i][j] = kandidat
                    nxt[i][j] = nxt[i][k]  # langkah pertama menuju k

    return dist, nxt


def reconstruct_path(nodes, nxt, source, target):
    """Rekonstruksi jalur dari matriks next-hop. Mengembalikan [] jika tidak ada jalur."""
    idx = {name: i for i, name in enumerate(nodes)}
    s, t = idx[source], idx[target]
    if nxt[s][t] is None:
        return []
    path = [source]
    cur = s
    while cur != t:
        cur = nxt[cur][t]
        path.append(nodes[cur])
        if len(path) > len(nodes):  # pengaman agar tidak berulang tak hingga
            return []
    return path


def calculate_path_metrics(path, lookup):
    """Hitung total biaya, total latency, dan bottleneck bandwidth sebuah jalur.

    Bottleneck = bandwidth terkecil di antara semua koneksi pada jalur.
    """
    if len(path) < 2:
        return {"cost": 0, "latency": 0, "bottleneck": None, "hops": 0}
    segmen = [lookup[(a, b)] for a, b in zip(path, path[1:])]
    return {
        "cost": sum(e["cost"] for e in segmen),
        "latency": sum(e["latency"] for e in segmen),
        "bottleneck": min(e["bandwidth"] for e in segmen),
        "hops": len(segmen),
    }


def solve_route(source, target, eligible_edges, weight_key):
    """Jalankan Floyd-Warshall untuk satu kriteria lalu bentuk hasilnya."""
    dist, nxt = floyd_warshall(NODES, eligible_edges, weight_key)
    path = reconstruct_path(NODES, nxt, source, target)
    # Metrik dihitung dari data koneksi ASLI (semua atribut), bukan dari matriks.
    metrics = calculate_path_metrics(path, LOOKUP)
    return {
        "found": bool(path),
        "path": path,
        "metrics": metrics,
        "dist": dist,
        "nxt": nxt,
        "weight_key": weight_key,
    }


def run_reference_tests():
    """Skenario uji. Nilai 'diharapkan' berasal dari enumerasi seluruh jalur sederhana
    (verifikasi independen), lalu dibandingkan dengan keluaran Floyd-Warshall di aplikasi.
    Format: (nama, kriteria, asal, tujuan, B_min, jalur, biaya, latency, bottleneck).
    Jalur kosong [] berarti tidak ada jalur yang memenuhi bandwidth."""
    kasus = [
        ("Biaya, A ke F, 10 Mbps", "cost", "A", "F", 10, ["A", "B", "C", "E", "F"], 14, 19, 10),
        ("Latency, A ke F, 10 Mbps", "latency", "A", "F", 10, ["A", "C", "D", "F"], 17, 8, 15),
        ("Biaya, A ke F, 5 Mbps (seri biaya)", "cost", "A", "F", 5, ["A", "B", "C", "D", "E", "F"], 14, 15, 8),
        ("Latency, A ke F, 5 Mbps (seri latency)", "latency", "A", "F", 5, ["A", "C", "D", "E", "F"], 15, 8, 8),
        ("Biaya, A ke F, 15 Mbps (seri biaya)", "cost", "A", "F", 15, ["A", "C", "D", "F"], 17, 8, 15),
        ("Latency, A ke F, 15 Mbps", "latency", "A", "F", 15, ["A", "C", "D", "F"], 17, 8, 15),
        ("Biaya, A ke F, 20 Mbps", "cost", "A", "F", 20, ["A", "B", "D", "F"], 17, 15, 20),
        ("Latency, A ke F, 20 Mbps", "latency", "A", "F", 20, ["A", "B", "D", "F"], 17, 15, 20),
        ("Biaya, A ke F, 21 Mbps (tidak ada jalur)", "cost", "A", "F", 21, [], None, None, None),
        ("Biaya, A ke E, 16 Mbps (E terisolasi)", "cost", "A", "E", 16, [], None, None, None),
    ]
    hasil = []
    for nama, kunci, asal, tujuan, bmin, jalur, biaya, lat, bw in kasus:
        eligible, _ = filter_edges(EDGES, bmin)
        sol = solve_route(asal, tujuan, eligible, kunci)
        m = sol["metrics"]
        if jalur:
            diharapkan = f'{"-".join(jalur)}, biaya {biaya}, latency {lat} ms, bottleneck {bw} Mbps'
            cocok = sol["path"] == jalur and (m["cost"], m["latency"], m["bottleneck"]) == (biaya, lat, bw)
        else:
            diharapkan = "Tidak ada jalur"
            cocok = not sol["found"]
        hasil_teks = (
            f'{"-".join(sol["path"])}, biaya {m["cost"]}, latency {m["latency"]} ms, bottleneck {m["bottleneck"]} Mbps'
            if sol["found"] else "Tidak ada jalur"
        )
        hasil.append({"nama": nama, "diharapkan": diharapkan, "hasil": hasil_teks, "lulus": cocok})
    return hasil


# =============================================================================
# 3. VISUALISASI GRAF (NetworkX + Matplotlib), tema gelap bergaya dashboard
# =============================================================================
STATUS_COLOR = {"path": CYAN_2, "active": "#22C55E", "isolated": "#EF4444"}


def node_status(eligible, path):
    """Status perangkat: pada jalur, aktif (punya koneksi memenuhi), atau terisolasi."""
    aktif = {e["u"] for e in eligible} | {e["v"] for e in eligible}
    hasil = {}
    for n in NODES:
        if n in path:
            hasil[n] = "path"
        elif n in aktif:
            hasil[n] = "active"
        else:
            hasil[n] = "isolated"
    return hasil


def draw_network(eligible, rejected, path, source, target):
    """Gambar topologi: kartu perangkat, jalur optimal cyan menyala, koneksi difilter merah putus-putus."""
    G = nx.Graph()
    G.add_nodes_from(NODES)
    for e in EDGES:
        G.add_edge(e["u"], e["v"])

    path_edges = {frozenset(p) for p in zip(path, path[1:])}
    eligible_keys = {frozenset((e["u"], e["v"])) for e in eligible}
    status = node_status(eligible, path)

    on_path, other_ok, filtered = [], [], []
    for e in EDGES:
        key = frozenset((e["u"], e["v"]))
        pair = (e["u"], e["v"])
        if key in path_edges:
            on_path.append(pair)
        elif key in eligible_keys:
            other_ok.append(pair)
        else:
            filtered.append(pair)

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=140)
    fig.patch.set_facecolor(CANVAS)
    ax.set_facecolor(CANVAS)

    # Titik-titik grid halus sebagai tekstur kanvas.
    gx = [-0.6 + 0.4 * i for i in range(15)]
    gy = [-0.6 + 0.4 * j for j in range(9)]
    ax.scatter([x for x in gx for _ in gy], [y for _ in gx for y in gy], s=3, c="#16233F", zorder=0)

    # Koneksi
    nx.draw_networkx_edges(G, POS, edgelist=filtered, width=1.8, edge_color="#EF4444", alpha=0.6, style="dashed", ax=ax)
    nx.draw_networkx_edges(G, POS, edgelist=other_ok, width=2.4, edge_color="#3E5A8C", ax=ax)
    for lebar, alpha in ((18, 0.06), (11, 0.13)):  # efek cahaya di sekitar jalur optimal
        nx.draw_networkx_edges(G, POS, edgelist=on_path, width=lebar, edge_color=CYAN_2, alpha=alpha, ax=ax)
    nx.draw_networkx_edges(G, POS, edgelist=on_path, width=4.5, edge_color=CYAN_2, ax=ax)

    # Kartu perangkat
    W = 0.56
    for n in NODES:
        x, y = POS[n]
        is_end = bool(path) and n in (source, target)
        on = n in path
        if on:
            for pad, alpha in ((0.17, 0.07), (0.09, 0.14)):
                ax.add_patch(FancyBboxPatch(
                    (x - W / 2 - pad, y - W / 2 - pad), W + 2 * pad, W + 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.18", fc=CYAN_2, ec="none", alpha=alpha, zorder=3))
        if is_end:
            fc, ec, tc, sc = "#0891B2", "#67E8F9", "white", "#CFFAFE"
        elif on:
            fc, ec, tc, sc = "#0F3A52", CYAN_2, "#E0F7FF", "#7DD3FC"
        else:
            fc, ec, tc, sc = "#101C36", "#2F4570", "#E2E8F0", "#7C8FB0"
        ax.add_patch(FancyBboxPatch(
            (x - W / 2, y - W / 2), W, W, boxstyle="round,pad=0,rounding_size=0.11",
            fc=fc, ec=ec, lw=2, zorder=4))
        sub = "Asal" if (path and n == source) else "Tujuan" if (path and n == target) else "Perantara" if on else "Perangkat"
        ax.text(x, y + 0.06, n, ha="center", va="center", fontsize=18, fontweight="bold", color=tc, zorder=5)
        ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=7.8, fontweight="medium", color=sc, zorder=5)
        ax.add_patch(Circle((x + W / 2 - 0.03, y + W / 2 - 0.03), 0.055,
                            fc=STATUS_COLOR[status[n]], ec=CANVAS, lw=1.6, zorder=6))

    # Label koneksi: biaya | bandwidth | latency
    for e in EDGES:
        key = frozenset((e["u"], e["v"]))
        (x1, y1), (x2, y2) = POS[e["u"]], POS[e["v"]]
        if key in path_edges:
            ec, tc = CYAN_2, "#CFFAFE"
        elif key in eligible_keys:
            ec, tc = "#3E5A8C", "#A9BBD8"
        else:
            ec, tc = "#EF4444", "#FCA5A5"
        ax.text(
            (x1 + x2) / 2, (y1 + y2) / 2, f'{e["cost"]} | {e["bandwidth"]} Mbps | {e["latency"]} ms',
            ha="center", va="center", fontsize=8.2, color=tc, zorder=7, family="monospace",
            bbox=dict(boxstyle="round,pad=0.28", fc="#0B1630", ec=ec, lw=1.2),
        )

    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.6, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    return fig


# =============================================================================
# 4. TAMPILAN: DARK TECHNOLOGY DASHBOARD (CSS, NAVBAR, HERO, KOMPONEN)
# =============================================================================
def html(markup):
    """Render HTML. Spasi awal tiap baris dibuang agar tidak dianggap blok kode oleh Markdown."""
    bersih = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(bersih, unsafe_allow_html=True)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root{
  --bg:#050A15; --bg-2:#070E1D; --surface:#0A1426; --surface-2:#0F1C36; --surface-3:#13244A;
  --line:#16294A; --line-2:#1F3865;
  --cyan:#06B6D4; --cyan-2:#22D3EE; --cyan-3:#67E8F9; --green:#22C55E; --red:#EF4444; --amber:#F59E0B;
  --ink:#E6EDF7; --ink-2:#B6C4DC; --muted:#7D91B3;
  --sans:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;
  --mono:'JetBrains Mono','Cascadia Code',Consolas,monospace;
  --glow:0 0 0 1px rgba(34,211,238,.35), 0 0 28px rgba(34,211,238,.18);
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main{ scroll-behavior:smooth; }
.stApp{
  background:
    radial-gradient(900px 500px at 85% -5%, rgba(6,182,212,.12), transparent 60%),
    radial-gradient(700px 500px at -5% 35%, rgba(59,130,246,.08), transparent 60%),
    var(--bg);
  font-family:var(--sans); color:var(--ink); -webkit-font-smoothing:antialiased;
}
.stApp:before{ content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background-image:linear-gradient(rgba(34,211,238,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(34,211,238,.035) 1px,transparent 1px);
  background-size:44px 44px; -webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000 10%,transparent 75%); mask-image:radial-gradient(ellipse at 50% 0%,#000 10%,transparent 75%); }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp a, .stApp div, .stApp span, .stApp label, .stApp table{ font-family:var(--sans); }
.stApp code, .stApp pre{ font-family:var(--mono) !important; }
.stApp span[data-testid="stIconMaterial"], .stApp [class*="material"]{ font-family:'Material Symbols Rounded' !important; }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
.block-container{ max-width:1200px; padding:0 1.2rem 3rem 1.2rem !important; position:relative; z-index:1; }
[data-testid="stVerticalBlock"]{ gap:1rem; }
.stApp p, .stApp li, .stApp span, .stApp div{ color:inherit; }
.stApp [data-testid="stMarkdownContainer"] p{ color:var(--ink-2); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p{ color:var(--muted) !important; }
::-webkit-scrollbar{ width:10px; height:10px; } ::-webkit-scrollbar-track{ background:var(--bg); }
::-webkit-scrollbar-thumb{ background:var(--line-2); border-radius:8px; } ::-webkit-scrollbar-thumb:hover{ background:var(--cyan); }

/* ---------- Navbar ---------- */
.iot-nav{ position:fixed; top:0; left:0; right:0; height:64px; z-index:999991; background:rgba(5,10,21,.82);
  backdrop-filter:blur(14px); border-bottom:1px solid var(--line); }
.iot-nav:after{ content:""; position:absolute; left:0; right:0; bottom:-1px; height:1px;
  background:linear-gradient(90deg,transparent,rgba(34,211,238,.7),transparent); }
.iot-nav-in{ max-width:1200px; margin:0 auto; height:100%; padding:0 1.2rem; display:flex; align-items:center; justify-content:space-between; }
.nav-brand{ display:flex; align-items:center; gap:.65rem; color:#fff !important; text-decoration:none !important; font-weight:700; font-size:1.12rem; letter-spacing:-.015em; }
.nav-brand .mark{ width:34px; height:34px; border-radius:10px; background:linear-gradient(135deg,var(--cyan),var(--cyan-2)); display:flex; align-items:center; justify-content:center; box-shadow:0 0 20px rgba(34,211,238,.5); }
.nav-brand small{ font-family:var(--mono); font-size:.62rem; font-weight:500; color:var(--cyan-3); border:1px solid rgba(34,211,238,.35); padding:.05rem .4rem; border-radius:6px; margin-left:.1rem; }
.nav-links{ display:flex; gap:.2rem; align-items:center; }
.nav-links a{ color:var(--ink-2) !important; text-decoration:none !important; font-weight:500; font-size:.88rem; padding:.48rem .85rem; border-radius:8px; border:1px solid transparent; transition:background .15s,color .15s,border-color .15s; }
.nav-links a:hover{ background:rgba(34,211,238,.1); color:#fff !important; }
.nav-links a.is-active{ background:rgba(34,211,238,.12); border-color:rgba(34,211,238,.5); color:var(--cyan-3) !important; font-weight:600; }
[data-testid="stElementContainer"]:has(iframe[height="0"]){ display:none !important; }
.sys-live{ font-family:var(--mono); font-size:.72rem; color:var(--muted); display:flex; align-items:center; gap:.4rem; margin-left:.9rem; padding-left:.9rem; border-left:1px solid var(--line); }
.sys-live i{ width:7px; height:7px; border-radius:50%; background:var(--green); animation:pulse 2.2s ease-out infinite; }
.anchor{ display:block; height:0; scroll-margin-top:84px; }

/* ---------- Hero ---------- */
.hero{ margin-top:86px; border-radius:22px; padding:3.1rem 3rem; color:#fff; position:relative; overflow:hidden;
  background:radial-gradient(circle at 82% 28%, rgba(34,211,238,.22), transparent 48%), linear-gradient(135deg,#060E1F 0%,#0A1B38 100%);
  border:1px solid var(--line-2); box-shadow:0 30px 70px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.04); }
.hero:before{ content:""; position:absolute; inset:0; pointer-events:none;
  background-image:linear-gradient(rgba(34,211,238,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(34,211,238,.07) 1px,transparent 1px);
  background-size:38px 38px; -webkit-mask-image:radial-gradient(circle at 75% 30%,#000,transparent 70%); mask-image:radial-gradient(circle at 75% 30%,#000,transparent 70%); }
.hero:after{ content:""; position:absolute; left:0; right:0; top:0; height:2px; background:linear-gradient(90deg,transparent,var(--cyan-2),transparent); opacity:.8; }
.hero-grid{ position:relative; display:grid; grid-template-columns:1.25fr .75fr; gap:2rem; align-items:center; }
.hero-badges{ display:flex; flex-wrap:wrap; gap:.5rem; margin-bottom:1.2rem; }
.hero-badge{ display:inline-block; background:rgba(34,211,238,.12); border:1px solid rgba(34,211,238,.5); color:var(--cyan-3); padding:.28rem .8rem; border-radius:999px; font-family:var(--mono); font-size:.74rem; font-weight:500; }
.hero-badge.soft{ background:rgba(255,255,255,.05); border-color:rgba(255,255,255,.16); color:#B9C9E2; }
.hero-title{ font-size:2.6rem; line-height:1.12; font-weight:700; letter-spacing:-.025em; margin:0 0 .9rem 0; color:#fff; }
.hero-title span{ background:linear-gradient(90deg,var(--cyan-3),var(--cyan)); -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero-desc{ color:#B4C5E0; font-size:.98rem; line-height:1.68; max-width:62ch; margin:0 0 1.4rem 0; }
.hero-actions{ display:flex; gap:.7rem; flex-wrap:wrap; }
.btn{ display:inline-block; padding:.72rem 1.25rem; border-radius:10px; font-weight:600; font-size:.9rem; text-decoration:none !important; transition:transform .12s, box-shadow .12s; }
.btn-primary{ background:linear-gradient(135deg,var(--cyan-2),var(--cyan)); color:#04202E !important; box-shadow:0 10px 30px rgba(34,211,238,.35); }
.btn-ghost{ border:1px solid rgba(34,211,238,.4); color:var(--cyan-3) !important; background:rgba(34,211,238,.05); }
.btn:hover{ transform:translateY(-1px); box-shadow:var(--glow); }
.hero-id{ margin-top:1.4rem; color:#6F86AA; font-family:var(--mono); font-size:.72rem; line-height:1.6; max-width:70ch; }
.hero-id b{ color:var(--cyan-3) !important; }
.hero-art svg{ width:100%; height:auto; max-height:270px; filter:drop-shadow(0 0 22px rgba(34,211,238,.25)); }

/* ---------- KPI ---------- */
.kpi-grid{ display:grid; grid-template-columns:repeat(4,1fr); gap:1.25rem; margin-top:1.75rem; }
.kpi{ display:flex; gap:.9rem; align-items:flex-start; background:linear-gradient(180deg,var(--surface-2),var(--surface)); border:1px solid var(--line);
  border-radius:16px; padding:1.1rem 1.2rem; position:relative; overflow:hidden; transition:border-color .2s, transform .2s; }
.kpi:before{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:linear-gradient(180deg,var(--cyan-2),transparent); }
.kpi:hover{ border-color:rgba(34,211,238,.5); transform:translateY(-2px); }
.k-ico{ flex:0 0 42px; height:42px; border-radius:12px; background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.35); display:flex; align-items:center; justify-content:center; }
.k-ico svg{ width:21px; height:21px; stroke:var(--cyan-3); fill:none; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }
.kpi .k-label{ color:var(--muted); font-size:.74rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
.kpi .k-value{ font-family:var(--mono); font-size:1.45rem; font-weight:700; color:#fff; margin:.2rem 0 .1rem 0; letter-spacing:-.02em; line-height:1.25; font-variant-numeric:tabular-nums; }
.kpi .k-note{ color:var(--muted); font-size:.75rem; line-height:1.4; }
.dot{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:.45rem; }
.dot.pulse{ animation:pulse 2.2s ease-out infinite; }
@keyframes pulse{ 0%{ box-shadow:0 0 0 0 rgba(34,197,94,.6);} 70%{ box-shadow:0 0 0 8px rgba(34,197,94,0);} 100%{ box-shadow:0 0 0 0 rgba(34,197,94,0);} }
@media (prefers-reduced-motion: reduce){ .dot.pulse, .sys-live i{ animation:none; } html, body, [data-testid="stMain"], section.main{ scroll-behavior:auto; } .kpi:hover{ transform:none; } }

/* ---------- Section ---------- */
.sec-head{ margin:2.8rem 0 .3rem 0; }
.sec-eyebrow{ font-family:var(--mono); font-size:.74rem; color:var(--cyan-2); letter-spacing:.14em; text-transform:uppercase; margin-bottom:.3rem; }
.sec-title{ font-size:1.5rem; font-weight:700; color:#fff; letter-spacing:-.02em; margin:0; }
.sec-desc{ color:var(--muted); font-size:.94rem; margin:.35rem 0 0 0; max-width:75ch; line-height:1.6; }
.sec-head:after{ content:""; display:block; width:54px; height:3px; border-radius:4px; background:linear-gradient(90deg,var(--cyan-2),transparent); margin-top:.8rem; }

[data-testid="stVerticalBlockBorderWrapper"]{ background:linear-gradient(180deg,var(--surface-2),var(--surface)); border:1px solid var(--line) !important; border-radius:18px !important; box-shadow:0 14px 36px rgba(0,0,0,.35); }
.card-title{ font-weight:700; color:#fff; font-size:1.02rem; letter-spacing:-.01em; margin-bottom:.2rem; }
.card-sub{ color:var(--muted); font-size:.84rem; margin-bottom:.4rem; line-height:1.5; }

/* ---------- Topologi ---------- */
.st-key-topo{ background:linear-gradient(180deg,#060D1C,#08132A); border:1px solid var(--line-2); border-radius:20px; padding:1.4rem 1.4rem 1.2rem 1.4rem; box-shadow:0 26px 60px rgba(0,0,0,.5), 0 0 0 1px rgba(34,211,238,.05); }
.st-key-topo img{ border-radius:14px; border:1px solid var(--line); }
.topo-head{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; margin-bottom:.4rem; }
.topo-title{ color:#fff; font-weight:700; font-size:1.15rem; letter-spacing:-.01em; }
.topo-sub{ color:#8FA3C4; font-size:.84rem; margin-top:.15rem; }
.dpanel{ background:rgba(16,28,54,.7); border:1px solid var(--line-2); border-radius:14px; padding:1rem 1.1rem; margin-bottom:.8rem; }
.dp-title{ color:#fff; font-weight:700; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; margin-bottom:.6rem; }
.dp-row{ display:flex; align-items:center; gap:.6rem; color:#A9BBD8; font-size:.83rem; padding:.28rem 0; }
.dp-row b{ margin-left:auto; color:#fff; font-family:var(--mono); font-weight:700; }
.dp-note{ color:#7C8FB0; font-family:var(--mono); font-size:.72rem; margin-top:.5rem; line-height:1.5; }
.ln{ display:inline-block; width:26px; height:0; border-top:4px solid; border-radius:3px; }
.ln.cyan{ border-color:#22D3EE; box-shadow:0 0 8px rgba(34,211,238,.7); } .ln.grey{ border-color:#3E5A8C; border-top-width:3px; } .ln.red{ border-color:#EF4444; border-top-style:dashed; border-top-width:2px; }
.sdot{ width:9px; height:9px; border-radius:50%; display:inline-block; }

/* ---------- Widget Streamlit ---------- */
.stApp label p, .stApp [data-testid="stWidgetLabel"] p{ color:var(--ink) !important; font-weight:600; font-size:.84rem; letter-spacing:.01em; }
.stApp [data-baseweb="select"] > div{ border-radius:10px; border:1px solid var(--line-2); background:#0B172E; }
.stApp [data-baseweb="select"] > div:hover{ border-color:rgba(34,211,238,.5); }
.stApp [data-baseweb="select"] > div:focus-within{ border-color:var(--cyan-2); box-shadow:0 0 0 3px rgba(34,211,238,.18); }
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="select"] span{ color:var(--ink) !important; font-family:var(--mono); }
.stApp [data-baseweb="select"] svg{ fill:var(--cyan-3); }
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul{ background:#0B172E !important; border:1px solid var(--line-2); }
[data-baseweb="popover"] li{ color:var(--ink) !important; background:transparent !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"]{ background:rgba(34,211,238,.14) !important; }
.stApp [data-testid="stSlider"] [role="slider"]{ background:var(--cyan-2) !important; box-shadow:0 0 0 4px rgba(34,211,238,.22), 0 0 14px rgba(34,211,238,.6); }
.stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"]{ color:var(--cyan-3); font-family:var(--mono); font-weight:700; }
.stApp [data-testid="stSlider"] [data-testid="stTickBarMin"], .stApp [data-testid="stSlider"] [data-testid="stTickBarMax"]{ color:var(--muted); font-family:var(--mono); }
.stApp [data-testid="stSegmentedControl"] button{ background:#0B172E; border:1px solid var(--line-2); color:var(--ink-2); font-weight:600; }
.stApp [data-testid="stSegmentedControl"] button[aria-checked="true"], .stApp [data-testid="stSegmentedControl"] button[aria-pressed="true"], .stApp [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"]{ background:rgba(34,211,238,.16); border-color:var(--cyan-2); color:var(--cyan-3); box-shadow:var(--glow); }
.stApp [data-testid="stRadio"] label{ color:var(--ink-2); }
.stApp [data-testid="stExpander"]{ border:1px solid var(--line); border-radius:14px; background:linear-gradient(180deg,var(--surface-2),var(--surface)); }
.stApp [data-testid="stExpander"] summary p{ color:#fff; font-weight:700; }
.stApp [data-testid="stExpander"] summary:hover p{ color:var(--cyan-3); }
.stApp [data-testid="stExpander"] svg{ color:var(--cyan-3); }
.stApp [data-testid="stTooltipIcon"] svg{ color:var(--muted); }

/* ---------- Hasil ---------- */
.param-bar{ display:flex; flex-wrap:wrap; gap:.5rem; margin:.1rem 0; }
.pill{ background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.4); color:var(--cyan-3); padding:.26rem .75rem; border-radius:999px; font-family:var(--mono); font-size:.76rem; font-weight:500; }
.sum{ display:flex; justify-content:space-between; align-items:center; padding:.6rem 0; border-bottom:1px solid var(--line); }
.sum span{ color:var(--muted); font-size:.86rem; } .sum b{ color:#fff; font-family:var(--mono); font-size:.92rem; }
.route-pill{ display:inline-block; background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.5); color:#86EFAC; font-family:var(--mono); font-weight:600; padding:.4rem .9rem; border-radius:999px; font-size:.84rem; margin:.9rem 0 1rem 0; }
.route{ display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; margin:.5rem 0 1rem 0; }
.chip{ width:40px; height:40px; border-radius:10px; background:var(--surface-3); border:1px solid var(--line-2); color:#fff; font-weight:700; display:flex; align-items:center; justify-content:center; font-family:var(--mono); }
.chip.end{ background:linear-gradient(135deg,var(--cyan),var(--cyan-2)); border-color:var(--cyan-3); color:#04202E; box-shadow:0 0 18px rgba(34,211,238,.45); }
.arrow{ color:var(--cyan-2); font-weight:700; font-size:1rem; }
.metric-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; }
.metric{ background:rgba(5,10,21,.6); border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem; }
.metric .m-label{ color:var(--muted); font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em; }
.metric .m-value{ color:#fff; font-family:var(--mono); font-size:1.45rem; font-weight:700; letter-spacing:-.02em; font-variant-numeric:tabular-nums; }
.metric .m-unit{ font-size:.8rem; font-weight:500; font-family:var(--sans); color:var(--muted); margin-left:.25rem; }
.metric.hl{ background:rgba(34,211,238,.09); border-color:rgba(34,211,238,.55); box-shadow:inset 0 0 24px rgba(34,211,238,.08); }
.metric.hl .m-value{ color:var(--cyan-3); }
.sub-title{ color:var(--ink); font-weight:700; font-size:.88rem; margin:1.1rem 0 .3rem 0; }
.alert{ border-radius:12px; padding:1rem 1.1rem; font-size:.9rem; line-height:1.6; }
.alert.bad{ background:rgba(239,68,68,.1); border:1px solid rgba(239,68,68,.45); color:#FCA5A5; }
.alert.info{ background:rgba(59,130,246,.1); border:1px solid rgba(96,165,250,.4); color:#BFDBFE; }
.alert.good{ background:rgba(34,197,94,.1); border:1px solid rgba(34,197,94,.45); color:#86EFAC; }
.alert b{ color:#fff; }
.badge{ display:inline-block; padding:.14rem .6rem; border-radius:999px; font-family:var(--mono); font-size:.72rem; font-weight:700; }
.badge.ok{ background:rgba(34,197,94,.14); border:1px solid rgba(34,197,94,.45); color:#86EFAC; }
.badge.no{ background:rgba(239,68,68,.14); border:1px solid rgba(239,68,68,.45); color:#FCA5A5; }

/* ---------- Tabel ---------- */
.tbl-wrap{ overflow-x:auto; }
table.t{ width:100%; border-collapse:collapse; font-size:.88rem; }
table.t th{ text-align:left; color:var(--muted); font-weight:600; font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; padding:.65rem .8rem; border-bottom:1px solid var(--line-2); white-space:nowrap; background:rgba(5,10,21,.4); }
table.t td{ padding:.6rem .8rem; border-bottom:1px solid var(--line); color:var(--ink-2); white-space:nowrap; font-family:var(--sans); font-size:.86rem; font-variant-numeric:tabular-nums; }
table.t tr:hover td{ background:rgba(34,211,238,.05); }
table.t tr.dim td{ color:#4C5F82; }
table.t td.best{ color:var(--cyan-3); font-weight:700; }
table.t td b{ color:#fff; }
table.t.matrix th, table.t.matrix td{ text-align:center; padding:.5rem .55rem; font-family:var(--mono); font-size:.84rem; font-variant-numeric:tabular-nums; }

/* ---------- About ---------- */
.about-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; }
.about-card{ background:linear-gradient(180deg,var(--surface-2),var(--surface)); border:1px solid var(--line); border-radius:18px; padding:1.5rem; box-shadow:0 14px 36px rgba(0,0,0,.35); border-top:2px solid var(--cyan-2); }
.about-card h4{ margin:0 0 .5rem 0; color:#fff; font-size:1.02rem; font-weight:700; }
.about-card p, .about-card li{ color:var(--ink-2); font-size:.9rem; line-height:1.7; }
.about-card b{ color:#fff; }
.about-card code{ background:rgba(34,211,238,.1); border:1px solid rgba(34,211,238,.25); color:var(--cyan-3); padding:.08rem .4rem; border-radius:6px; font-family:var(--mono); font-size:.8rem; }
.steps{ counter-reset:s; list-style:none; padding:0; margin:0; }
.steps li{ counter-increment:s; position:relative; padding-left:2.2rem; margin-bottom:.55rem; }
.steps li:before{ content:counter(s); position:absolute; left:0; top:.1rem; width:1.5rem; height:1.5rem; border-radius:50%; background:rgba(34,211,238,.14); border:1px solid var(--cyan-2); color:var(--cyan-3); font-family:var(--mono); font-size:.76rem; font-weight:700; display:flex; align-items:center; justify-content:center; }
.footer{ margin-top:2.5rem; padding:1.4rem 0 0 0; border-top:1px solid var(--line); color:var(--muted); font-family:var(--mono); font-size:.78rem; text-align:center; }

/* ---------- Responsif ---------- */
@media (max-width:900px){
  .hero{ padding:2rem 1.4rem; } .hero-grid{ grid-template-columns:1fr; } .hero-art{ display:none; }
  .hero-title{ font-size:2.3rem; }
  .kpi-grid{ grid-template-columns:repeat(2,1fr); } .about-grid{ grid-template-columns:1fr; }
  .nav-links a{ padding:.45rem .6rem; font-size:.85rem; } .sys-live{ display:none; }
  .st-key-topo{ padding:1rem; }
}
@media (max-width:560px){
  .kpi-grid{ grid-template-columns:1fr; } .metric-grid{ grid-template-columns:1fr; }
  .nav-links a{ padding:.4rem .45rem; font-size:.78rem; } .nav-brand{ font-size:1.05rem; } .nav-brand small{ display:none; }
  .hero-title{ font-size:1.9rem; } .sec-title{ font-size:1.5rem; }
}

/* ---------- Perbaikan tampilan ---------- */
/* Header expander ikut warna kartu */
.stApp [data-testid="stExpander"] details,
.stApp [data-testid="stExpander"] summary{ background:transparent !important; }
.stApp [data-testid="stExpander"] summary:hover{ background:rgba(34,211,238,.06) !important; }
.stApp [data-testid="stExpander"] details[open] summary{ border-bottom:1px solid var(--line); }

/* Tabel tanpa garis kotak penuh, hanya garis antar baris */
table.t, table.t th, table.t td{ border-left:0 !important; border-right:0 !important; border-top:0 !important; }
table.t{ border:0 !important; background:transparent !important; }
table.t th{ border-bottom:1px solid var(--line-2) !important; }
table.t td{ border-bottom:1px solid var(--line) !important; background:transparent !important; }

/* Tabel matriks: kolom rata dan di tengah */
table.t.matrix th, table.t.matrix td{ text-align:center; padding:.5rem .4rem; }
table.t.matrix th:first-child, table.t.matrix td:first-child{ width:3.2rem; }
</style>
"""

LOGO_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#04202E" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2.2"/><circle cx="19" cy="6" r="2.2"/>'
    '<circle cx="12" cy="18" r="2.2"/><path d="M7 6h10M6.3 7.8l4.7 8.2M17.7 7.8L13 16"/></svg>'
)

HERO_SVG = """
<svg viewBox="0 0 320 240" fill="none" xmlns="http://www.w3.org/2000/svg">
<g stroke="rgba(159,180,211,.4)" stroke-width="2"><line x1="40" y1="120" x2="110" y2="50"/><line x1="40" y1="120" x2="110" y2="190"/>
<line x1="110" y1="50" x2="110" y2="190"/><line x1="110" y1="50" x2="210" y2="45"/><line x1="110" y1="190" x2="210" y2="195"/>
<line x1="210" y1="45" x2="210" y2="195"/><line x1="210" y1="45" x2="285" y2="120"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g stroke="#22D3EE" stroke-opacity=".18" stroke-width="16" stroke-linecap="round"><line x1="40" y1="120" x2="110" y2="190"/><line x1="110" y1="190" x2="210" y2="195"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g stroke="#22D3EE" stroke-width="5" stroke-linecap="round"><line x1="40" y1="120" x2="110" y2="190"/><line x1="110" y1="190" x2="210" y2="195"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g fill="#101C36" stroke="#3E5A8C" stroke-width="2"><rect x="95" y="35" width="30" height="30" rx="8"/><rect x="195" y="30" width="30" height="30" rx="8"/></g>
<g fill="#0F3A52" stroke="#22D3EE" stroke-width="2.5"><rect x="95" y="175" width="30" height="30" rx="8"/><rect x="195" y="180" width="30" height="30" rx="8"/></g>
<g fill="#0891B2" stroke="#67E8F9" stroke-width="2.5"><rect x="20" y="100" width="40" height="40" rx="10"/><rect x="265" y="100" width="40" height="40" rx="10"/></g>
</svg>
"""

# Ikon kartu KPI (gaya garis)
ICON_DEVICES = '<svg viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M19 9h3M19 14h3M2 9h3M2 14h3"/></svg>'
ICON_LINKS = '<svg viewBox="0 0 24 24"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><path d="M8.6 13.5l6.8 4M15.4 6.5l-6.8 4"/></svg>'
ICON_ALGO = '<svg viewBox="0 0 24 24"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>'
ICON_STATUS = '<svg viewBox="0 0 24 24"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def render_navbar():
    """Navbar horizontal tetap di atas. Tautan memakai anchor (#id) ke tiap bagian halaman."""
    html(f"""
    <div class="iot-nav"><div class="iot-nav-in">
      <a class="nav-brand" href="#home" target="_self"><span class="mark">{LOGO_SVG}</span>IoTRoute<small>v1.0</small></a>
      <div class="nav-links">
        <a href="#home" target="_self" class="is-active">Home</a>
        <a href="#network" target="_self">Network</a>
        <a href="#optimization" target="_self">Optimization</a>
        <a href="#about" target="_self">About</a>
        <span class="sys-live"><i></i>SIMULATION ONLINE</span>
      </div>
    </div></div>
    <div id="home" class="anchor"></div>
    """)


def render_hero():
    penulis = f"<br>{IDENTITAS_MAHASISWA}" if IDENTITAS_MAHASISWA else ""
    html(f"""
    <div class="hero"><div class="hero-grid">
      <div>
        <div class="hero-badges"><span class="hero-badge">Floyd-Warshall Algorithm</span><span class="hero-badge soft">Data simulasi</span><span class="hero-badge soft">Proyek UAS Riset Operasi</span></div>
        <div class="hero-title">Smart IoT <span>Network Routing</span></div>
        <p class="hero-desc">Temukan jalur komunikasi terbaik antarperangkat IoT dengan algoritma Floyd-Warshall.
        Pilih perangkat asal dan tujuan, tentukan kebutuhan bandwidth, lalu bandingkan jalur berbiaya terendah
        dengan jalur latency terendah.</p>
        <div class="hero-actions">
          <a class="btn btn-primary" href="#optimization" target="_self">Mulai optimasi</a>
          <a class="btn btn-ghost" href="#network" target="_self">Lihat jaringan</a>
        </div>
        <div class="hero-id">&gt; <b>IoTRoute</b>: Simulasi Optimasi Jalur Komunikasi Antarperangkat
        Internet of Things Menggunakan Algoritma Floyd-Warshall Berdasarkan Biaya dan Latency dengan Kendala Bandwidth.{penulis}</div>
      </div>
      <div class="hero-art">{HERO_SVG}</div>
    </div></div>
    """)


def section_header(anchor, title, desc, eyebrow=""):
    eb = f'<div class="sec-eyebrow">◉ {eyebrow}</div>' if eyebrow else ""
    html(f"""
    <div id="{anchor}" class="anchor"></div>
    <div class="sec-head">{eb}<div class="sec-title">{title}</div><p class="sec-desc">{desc}</p></div>
    """)


def render_kpis(n_nodes, n_edges, n_eligible, status):
    warna = {"found": "#22C55E", "notfound": "#EF4444", "invalid": "#F59E0B"}[status["kind"]]
    pulse = " pulse" if status["kind"] == "found" else ""
    html(f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="k-ico">{ICON_DEVICES}</div><div><div class="k-label">Jumlah perangkat</div><div class="k-value">{n_nodes}</div><div class="k-note">Perangkat A sampai F</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_LINKS}</div><div><div class="k-label">Jumlah koneksi</div><div class="k-value">{n_edges}</div><div class="k-note">{n_eligible} memenuhi bandwidth saat ini</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_ALGO}</div><div><div class="k-label">Algoritma</div><div class="k-value" style="font-size:1.2rem;padding-top:.3rem">Floyd-Warshall</div><div class="k-note">All-pairs shortest path, O(V³)</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_STATUS}</div><div><div class="k-label">Status simulasi</div><div class="k-value" style="font-size:1.05rem;padding-top:.4rem"><span class="dot{pulse}" style="background:{warna}"></span>{status["title"]}</div><div class="k-note">{status["note"]}</div></div></div>
    </div>
    """)


def route_chips(path):
    bagian = []
    for i, n in enumerate(path):
        kelas = "chip end" if i in (0, len(path) - 1) else "chip"
        bagian.append(f'<div class="{kelas}">{n}</div>')
        if i < len(path) - 1:
            bagian.append('<span class="arrow">&rarr;</span>')
    return f'<div class="route">{"".join(bagian)}</div>'


def metric_tile(label, value, unit="", highlight=False):
    kelas = "metric hl" if highlight else "metric"
    unit_html = f'<span class="m-unit">{unit}</span>' if unit else ""
    return f'<div class="{kelas}"><div class="m-label">{label}</div><div class="m-value">{value}{unit_html}</div></div>'


def html_table(headers, rows, row_classes=None, best_cells=None):
    row_classes = row_classes or [""] * len(rows)
    best_cells = best_cells or set()
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = ""
    for r, (row, rc) in enumerate(zip(rows, row_classes)):
        tds = "".join(f'<td class="{"best" if (r, c) in best_cells else ""}">{v}</td>' for c, v in enumerate(row))
        body += f'<tr class="{rc}">{tds}</tr>'
    return f'<div class="tbl-wrap"><table class="t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def summary_rows_html(source, target, min_bw, criterion):
    """Ringkasan parameter, gaya baris label-nilai."""
    baris = [
        ("Perangkat asal", source),
        ("Perangkat tujuan", target),
        ("Kebutuhan bandwidth", f"{min_bw} Mbps"),
        ("Kriteria optimasi", CRITERIA[criterion]["label"]),
    ]
    return "".join(f'<div class="sum"><span>{a}</span><b>{b}</b></div>' for a, b in baris)


def result_card_html(sol, criterion, detail=False):
    """Isi kartu hasil. detail=True menambah pil rute dan rincian koneksi per lompatan."""
    m = sol["metrics"]
    tiles = (
        metric_tile("Total biaya", m["cost"], "", criterion == "cost")
        + metric_tile("Total latency", m["latency"], "ms", criterion == "latency")
        + metric_tile("Bottleneck bandwidth", m["bottleneck"], "Mbps")
    )
    jalur_teks = " &rarr; ".join(sol["path"])
    if not detail:
        return (
            route_chips(sol["path"])
            + f'<div class="metric-grid">{tiles}</div>'
            + f'<p class="card-sub" style="margin-top:.7rem">Jumlah lompatan (hop): {m["hops"]}.</p>'
        )
    rows, best = [], set()
    for r, (a, b) in enumerate(zip(sol["path"], sol["path"][1:])):
        e = LOOKUP[(a, b)]
        rows.append([f"{a} &rarr; {b}", e["cost"], f'{e["bandwidth"]} Mbps', f'{e["latency"]} ms'])
        if e["bandwidth"] == m["bottleneck"]:
            best.add((r, 2))  # tandai koneksi yang menjadi bottleneck
    return (
        f'<div class="route-pill">Jalur optimal: {jalur_teks}</div>'
        + f'<div class="metric-grid">{tiles}</div>'
        + '<div class="sub-title">Rincian koneksi pada jalur (bottleneck ditandai cyan)</div>'
        + html_table(["Koneksi", "Biaya", "Bandwidth", "Latency"], rows, best_cells=best)
    )


def matrix_to_html(matrix, mode):
    """Tampilkan matriks jarak ('dist') atau next-hop ('nxt') sebagai tabel HTML."""
    rows = []
    for i, name in enumerate(NODES):
        baris = [f"<b>{name}</b>"]
        for j in range(len(NODES)):
            v = matrix[i][j]
            if mode == "dist":
                baris.append("∞" if v == INF else str(int(v)))
            else:
                baris.append("-" if v is None else NODES[v])
        rows.append(baris)
    return html_table([""] + NODES, rows).replace('class="t"', 'class="t matrix"')


def topology_panels_html(status, eligible, rejected, min_bw):
    """Panel legenda, status perangkat, dan statistik di sisi kanan topologi."""
    n = {k: sum(1 for v in status.values() if v == k) for k in ("path", "active", "isolated")}
    return f"""
    <div class="dpanel"><div class="dp-title">Legenda koneksi</div>
      <div class="dp-row"><span class="ln cyan"></span>Jalur optimal</div>
      <div class="dp-row"><span class="ln grey"></span>Memenuhi bandwidth</div>
      <div class="dp-row"><span class="ln red"></span>Difilter</div>
      <div class="dp-note">label: biaya | bandwidth | latency</div></div>
    <div class="dpanel"><div class="dp-title">Status perangkat</div>
      <div class="dp-row"><span class="sdot" style="background:#22D3EE"></span>Pada jalur<b>{n["path"]}</b></div>
      <div class="dp-row"><span class="sdot" style="background:#22C55E"></span>Aktif<b>{n["active"]}</b></div>
      <div class="dp-row"><span class="sdot" style="background:#EF4444"></span>Terisolasi<b>{n["isolated"]}</b></div></div>
    <div class="dpanel"><div class="dp-title">Statistik jaringan</div>
      <div class="dp-row">Total perangkat<b>{len(NODES)}</b></div>
      <div class="dp-row">Total koneksi<b>{len(EDGES)}</b></div>
      <div class="dp-row">Memenuhi<b>{len(eligible)}</b></div>
      <div class="dp-row">Difilter<b>{len(rejected)}</b></div>
      <div class="dp-row">Bandwidth min<b>{min_bw} Mbps</b></div></div>
    """


# =============================================================================
# 5. HALAMAN UTAMA
# =============================================================================
def main():
    st.set_page_config(
        page_title="IoTRoute | Smart IoT Network Routing",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()
    render_navbar()
    render_hero()

    # Wadah disiapkan sesuai urutan tampilan. Isinya diisi setelah input dibaca,
    # sehingga graf (Network) bisa menampilkan hasil dari input di bagian Optimization.
    kpi_box = st.container()
    net_box = st.container()
    opt_box = st.container()
    res_box = st.container()
    about_box = st.container()

    # -------------------- Optimization: input --------------------
    with opt_box:
        section_header(
            "optimization",
            "Optimization",
            "Atur perangkat asal, perangkat tujuan, kebutuhan bandwidth, dan kriteria optimasi. Hasil diperbarui otomatis.",
            eyebrow="control panel",
        )
        col_in, col_out = st.columns([1, 1.35], gap="large")
        with col_in:
            with st.container(border=True):
                st.markdown('<div class="card-title">Parameter simulasi</div>'
                            '<div class="card-sub">Pilih rute yang ingin dianalisis.</div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                source = c1.selectbox("Perangkat asal", NODES, index=0, key="source")
                target = c2.selectbox("Perangkat tujuan", NODES, index=5, key="target")
                min_bw = st.slider("Kebutuhan bandwidth minimum (Mbps)", 1, 25, 10, 1, key="min_bw",
                                   help="Koneksi dengan bandwidth di bawah nilai ini tidak dipakai.")
                opsi = list(CRITERIA.keys())
                if hasattr(st, "segmented_control"):
                    pilihan = st.segmented_control(
                        "Kriteria optimasi", opsi, default="cost", selection_mode="single",
                        format_func=lambda k: CRITERIA[k]["label"], key="criterion",
                    )
                    criterion = pilihan or "cost"  # jika pilihan dilepas, kembali ke biaya
                else:
                    criterion = st.radio("Kriteria optimasi", opsi, format_func=lambda k: CRITERIA[k]["label"],
                                         horizontal=True, key="criterion")

    # -------------------- Perhitungan --------------------
    eligible, rejected = filter_edges(EDGES, min_bw)
    sol_cost = solve_route(source, target, eligible, "cost")
    sol_lat = solve_route(source, target, eligible, "latency")
    sols = {"cost": sol_cost, "latency": sol_lat}
    selected = sols[criterion]

    if source == target:
        status = {"kind": "invalid", "title": "Menunggu input", "note": "Pilih asal dan tujuan yang berbeda"}
    elif selected["found"]:
        status = {"kind": "found", "title": "Rute ditemukan", "note": f'{selected["metrics"]["hops"]} lompatan, kriteria {CRITERIA[criterion]["label"].lower()}'}
    else:
        status = {"kind": "notfound", "title": "Rute tidak tersedia", "note": f"Tidak ada jalur dengan bandwidth ≥ {min_bw} Mbps"}

    show_path = selected["path"] if (status["kind"] == "found") else []

    # -------------------- Optimization: kartu hasil --------------------
    with col_out:
        with st.container(border=True):
            st.markdown(f'<div class="card-title">Route optimization</div>'
                        f'<div class="card-sub">Floyd-Warshall dengan bobot {"biaya" if criterion == "cost" else "latency"}, '
                        f'setelah penyaringan bandwidth ≥ {min_bw} Mbps.</div>', unsafe_allow_html=True)
            html(summary_rows_html(source, target, min_bw, criterion))
            if status["kind"] == "invalid":
                html('<div class="alert info" style="margin-top:1rem">Perangkat asal dan tujuan sama. Pilih tujuan yang berbeda untuk mencari rute.</div>')
            elif not selected["found"]:
                html(f'<div class="alert bad" style="margin-top:1rem"><b>Rute tidak tersedia.</b> Tidak ada jalur dari {source} ke {target} '
                     f'yang seluruh koneksinya memiliki bandwidth minimal {min_bw} Mbps. '
                     f'Turunkan kebutuhan bandwidth atau pilih pasangan perangkat lain.</div>')
            else:
                html(result_card_html(selected, criterion, detail=True))

    # -------------------- Network --------------------
    with kpi_box:
        render_kpis(len(NODES), len(EDGES), len(eligible), status)

    with net_box:
        section_header(
            "network",
            "Network",
            "Topologi enam perangkat dan sembilan koneksi tidak berarah. Jalur optimal ditandai warna cyan.",
            eyebrow="topology",
        )
        tujuan = f"{source} ke {target}" if source != target else "belum ada rute"
        with st.container(key="topo"):
            html(f"""
            <div class="topo-head">
              <div><div class="topo-title">Network Topology</div>
              <div class="topo-sub">Visualisasi koneksi antarperangkat IoT A sampai F</div></div>
              <div class="param-bar"><span class="pill">Rute: {tujuan}</span>
              <span class="pill">Bandwidth ≥ {min_bw} Mbps</span>
              <span class="pill">{CRITERIA[criterion]["label"]}</span></div>
            </div>
            """)
            col_g, col_p = st.columns([3.2, 1], gap="medium")
            with col_g:
                fig = draw_network(eligible, rejected, show_path, source, target)
                buf = io.BytesIO()  # render ke PNG agar warna latar gelap terjaga di semua versi Streamlit
                fig.savefig(buf, format="png", dpi=200, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.05)
                plt.close(fig)
                st.image(buf)
            with col_p:
                html(topology_panels_html(node_status(eligible, show_path), eligible, rejected, min_bw))

        with st.expander("Daftar koneksi dan status penyaringan bandwidth", expanded=True):
            rows, classes = [], []
            for e in EDGES:
                ok = e["bandwidth"] >= min_bw
                badge = '<span class="badge ok">Memenuhi</span>' if ok else '<span class="badge no">Difilter</span>'
                rows.append([f'{e["u"]}-{e["v"]}', e["cost"], f'{e["bandwidth"]} Mbps', f'{e["latency"]} ms', badge])
                classes.append("" if ok else "dim")
            html(html_table(["Koneksi", "Biaya", "Bandwidth", "Latency", "Status"], rows, classes))
            st.caption(f"{len(eligible)} koneksi memenuhi dan {len(rejected)} koneksi tidak memenuhi kebutuhan {min_bw} Mbps.")

    # -------------------- Result --------------------
    with res_box:
        section_header(
            "result",
            "Perbandingan hasil",
            "Dua skenario dijalankan terpisah karena biaya dan latency berbeda satuan dan tidak digabung menjadi satu bobot.",
            eyebrow="analysis",
        )
        if status["kind"] == "invalid":
            html('<div class="alert info">Pilih perangkat asal dan tujuan yang berbeda untuk melihat perbandingan.</div>')
        elif not (sol_cost["found"] and sol_lat["found"]):
            html(f'<div class="alert bad"><b>Rute tidak tersedia</b> untuk kebutuhan bandwidth {min_bw} Mbps. '
                 f'Tidak ada perbandingan yang dapat ditampilkan.</div>')
        else:
            ca, cb = st.columns(2, gap="large")
            for col, key in ((ca, "cost"), (cb, "latency")):
                with col:
                    with st.container(border=True):
                        aktif = " (dipilih)" if key == criterion else ""
                        st.markdown(f'<div class="card-title">{CRITERIA[key]["title"]}{aktif}</div>', unsafe_allow_html=True)
                        html(result_card_html(sols[key], key))

            mc, ml = sol_cost["metrics"], sol_lat["metrics"]
            rows = [
                ["Jalur", " &rarr; ".join(sol_cost["path"]), " &rarr; ".join(sol_lat["path"])],
                ["Total biaya", mc["cost"], ml["cost"]],
                ["Total latency (ms)", mc["latency"], ml["latency"]],
                ["Bottleneck bandwidth (Mbps)", mc["bottleneck"], ml["bottleneck"]],
                ["Jumlah lompatan", mc["hops"], ml["hops"]],
            ]
            best = {(1, 1), (2, 2)}  # biaya terbaik pada kolom biaya-min; latency terbaik pada kolom latency-min
            with st.container(border=True):
                st.markdown('<div class="card-title">Tabel perbandingan</div>', unsafe_allow_html=True)
                html(html_table(["Metrik", "Optimasi biaya", "Optimasi latency"], rows, best_cells=best))
                if sol_cost["path"] == sol_lat["path"]:
                    html('<div class="alert good" style="margin-top:.8rem">Kedua kriteria menghasilkan jalur yang sama, '
                         'sehingga tidak ada trade-off antara biaya dan latency untuk rute ini.</div><div style="height:.9rem"></div>')
                else:
                    html(f'<div class="alert info" style="margin-top:.8rem">Memilih jalur latency minimum menghemat '
                         f'<b>{mc["latency"] - ml["latency"]} ms</b> latency, dengan tambahan biaya '
                         f'<b>{ml["cost"] - mc["cost"]}</b> dibanding jalur biaya minimum.</div><div style="height:.9rem"></div>')

            with st.expander(f"Matriks Floyd-Warshall untuk kriteria terpilih: {CRITERIA[criterion]['label']}"):
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown("**Matriks jarak akhir**")
                    html(matrix_to_html(selected["dist"], "dist"))
                with m2:
                    st.markdown("**Matriks next-hop**")
                    html(matrix_to_html(selected["nxt"], "nxt"))
                st.caption("∞ berarti tidak ada jalur yang memenuhi bandwidth. Next-hop dipakai untuk merekonstruksi jalur.")

    # -------------------- About --------------------
    with about_box:
        section_header("about", "About", "Tujuan aplikasi, cara kerja algoritma, dan batasan data yang dipakai.", eyebrow="documentation")
        html("""
        <div class="about-grid">
          <div class="about-card"><h4>Tujuan aplikasi</h4>
            <p>IoTRoute menyimulasikan pemilihan jalur komunikasi antarperangkat IoT. Pengguna menentukan perangkat asal,
            tujuan, dan bandwidth minimum, lalu aplikasi mencari jalur dengan biaya terendah atau latency terendah
            dan menampilkan total biaya, total latency, serta bottleneck bandwidth.</p></div>
          <div class="about-card"><h4>Algoritma Floyd-Warshall</h4>
            <p>Algoritma ini mencari jarak terpendek antar semua pasangan simpul dengan memperbarui
            <code>d[i][j] = min(d[i][j], d[i][k] + d[k][j])</code> untuk setiap simpul perantara <code>k</code>.
            Kompleksitasnya O(V³). Jalur dibentuk ulang dari matriks next-hop. Jika dua jalur memiliki nilai utama yang sama, dipilih jalur dengan nilai sekunder lebih kecil (biaya dengan latency sebagai pemutus seri, dan sebaliknya).</p>
            <ol class="steps">
              <li>Saring koneksi dengan bandwidth ≥ kebutuhan.</li>
              <li>Jalankan Floyd-Warshall dengan bobot biaya.</li>
              <li>Jalankan Floyd-Warshall dengan bobot latency.</li>
              <li>Susun jalur, hitung metrik, lalu bandingkan.</li>
            </ol></div>
          <div class="about-card"><h4>Data simulasi</h4>
            <p>Seluruh data perangkat, biaya, bandwidth, dan latency adalah <b>data simulasi hipotetis</b> untuk keperluan
            pembelajaran. Data ini bukan hasil pengukuran jaringan IoT sungguhan, sehingga hasilnya tidak
            boleh dipakai sebagai dasar keputusan pada jaringan nyata.</p>
            <p>Jaringan diperlakukan sebagai graf tidak berarah. Bottleneck adalah bandwidth terkecil pada jalur terpilih.</p></div>
        </div>
        """)

        st.markdown("")
        with st.container(border=True):
            st.markdown('<div class="card-title">Validasi skenario uji</div>'
                        '<div class="card-sub">Dihitung langsung oleh fungsi Floyd-Warshall yang sama dengan aplikasi.</div>',
                        unsafe_allow_html=True)
            tes = run_reference_tests()
            baris = [
                [t["nama"], t["diharapkan"], t["hasil"],
                 '<span class="badge ok">Lulus</span>' if t["lulus"] else '<span class="badge no">Gagal</span>']
                for t in tes
            ]
            html(html_table(["Skenario", "Diharapkan", "Hasil aplikasi", "Status"], baris))

        html("""
        <div class="footer">IoTRoute: proyek UAS Riset Operasi. Dibangun dengan Python, Streamlit, NetworkX, dan Matplotlib.
        Seluruh data adalah simulasi hipotetis.</div>
        """)

    components.html("""
    <script>
    (function() {
      const win = window.parent;
      const doc = win.document;
      if (win.__iotScrollSpyCleanup) {
        win.__iotScrollSpyCleanup();
      }
      const ids = ["home", "network", "optimization", "about"];
      let ticking = false;

      function setActive(id) {
        doc.querySelectorAll(".nav-links a").forEach((a) => {
          a.classList.toggle("is-active", a.getAttribute("href") === "#" + id);
        });
      }

      function update() {
        ticking = false;
        const scroller = doc.querySelector('[data-testid="stMain"]') || doc.scrollingElement || doc.documentElement;
        const atBottom = scroller && (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 24);
        if (atBottom) {
          setActive("about");
          return;
        }
        let current = "home";
        for (const id of ids) {
          const el = doc.getElementById(id);
          if (el && el.getBoundingClientRect().top <= 140) {
            current = id;
          }
        }
        setActive(current);
      }

      function onScroll() {
        if (!ticking) {
          ticking = true;
          win.requestAnimationFrame(update);
        }
      }

      function onClick(e) {
        const link = e.target.closest(".nav-links a[href^='#']");
        if (link) {
          setActive(link.getAttribute("href").slice(1));
        }
      }

      doc.addEventListener("scroll", onScroll, { passive: true, capture: true });
      win.addEventListener("scroll", onScroll, { passive: true });
      doc.addEventListener("click", onClick, true);
      win.__iotScrollSpyCleanup = function() {
        doc.removeEventListener("scroll", onScroll, true);
        win.removeEventListener("scroll", onScroll);
        doc.removeEventListener("click", onClick, true);
      };
      setTimeout(update, 50);
    })();
    </script>
    """, height=0)


if __name__ == "__main__":
    main()