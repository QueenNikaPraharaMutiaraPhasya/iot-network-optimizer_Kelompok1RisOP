"""
IoTRoute - Smart IoT Network Routing
====================================
Simulasi Optimasi Jalur Komunikasi Antarperangkat Internet of Things
Menggunakan Algoritma Floyd-Warshall Berdasarkan Biaya dan Latency
dengan Kendala Bandwidth.

Proyek UAS Riset Operasi.
Seluruh data pada aplikasi ini adalah DATA SIMULASI HIPOTETIS,
bukan hasil pengukuran jaringan IoT sungguhan.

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
CANVAS = "#0B1426"  # latar kanvas topologi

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
    ax.scatter([x for x in gx for _ in gy], [y for _ in gx for y in gy], s=3, c="#1A2947", zorder=0)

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
            fc, ec, tc, sc = "#13233F", "#2F4570", "#E2E8F0", "#7C8FB0"
        ax.add_patch(FancyBboxPatch(
            (x - W / 2, y - W / 2), W, W, boxstyle="round,pad=0,rounding_size=0.11",
            fc=fc, ec=ec, lw=2, zorder=4))
        sub = "Asal" if (path and n == source) else "Tujuan" if (path and n == target) else "Perantara" if on else "Perangkat"
        ax.text(x, y + 0.06, n, ha="center", va="center", fontsize=21, fontweight="bold", color=tc, zorder=5)
        ax.text(x, y - 0.18, sub, ha="center", va="center", fontsize=7, color=sc, zorder=5)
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
            ha="center", va="center", fontsize=8.5, color=tc, zorder=7,
            bbox=dict(boxstyle="round,pad=0.32", fc="#0F1B33", ec=ec, lw=1.3),
        )

    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.6, 2.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    return fig


# =============================================================================
# 4. TAMPILAN: CSS, NAVBAR, HERO, KOMPONEN KARTU
# =============================================================================
def html(markup):
    """Render HTML. Spasi awal tiap baris dibuang agar tidak dianggap blok kode oleh Markdown."""
    bersih = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(bersih, unsafe_allow_html=True)


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  --navy:#0B1F3A; --navy-2:#16345F; --cyan:#06B6D4; --cyan-2:#22D3EE; --cyan-soft:#ECFEFF;
  --bg:#F3F6FB; --card:#FFFFFF; --ink:#0F172A; --muted:#64748B; --line:#E2E8F0;
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main{ scroll-behavior:smooth; }
.stApp{ background:var(--bg); font-family:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif; color:var(--ink); }
.stApp *{ font-family:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif; }
.stApp span[data-testid="stIconMaterial"], .stApp [class*="material"]{ font-family:'Material Symbols Rounded' !important; }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"]{ display:none !important; }
.block-container{ max-width:1180px; padding:0 1.2rem 3rem 1.2rem !important; }
[data-testid="stVerticalBlock"]{ gap:1rem; }

/* ---------- Navbar ---------- */
.iot-nav{ position:fixed; top:0; left:0; right:0; height:66px; z-index:999991; background:rgba(8,22,44,.96);
  backdrop-filter:blur(10px); border-bottom:1px solid rgba(34,211,238,.25); box-shadow:0 4px 24px rgba(8,22,44,.3); }
.iot-nav-in{ max-width:1180px; margin:0 auto; height:100%; padding:0 1.2rem; display:flex; align-items:center; justify-content:space-between; }
.nav-brand{ display:flex; align-items:center; gap:.65rem; color:#fff !important; text-decoration:none !important; font-weight:800; font-size:1.25rem; letter-spacing:-.01em; }
.nav-brand .mark{ width:34px; height:34px; border-radius:10px; background:linear-gradient(135deg,var(--cyan),var(--cyan-2)); display:flex; align-items:center; justify-content:center; box-shadow:0 0 18px rgba(34,211,238,.45); }
.nav-links{ display:flex; gap:.25rem; }
.nav-links a{ color:#CBD9EE !important; text-decoration:none !important; font-weight:600; font-size:.92rem; padding:.5rem .95rem; border-radius:8px; transition:background .15s,color .15s; }
.nav-links a:hover{ background:rgba(34,211,238,.14); color:#fff !important; }
.nav-links a.cta{ background:var(--cyan); color:#06243A !important; }
.nav-links a.cta:hover{ background:var(--cyan-2); }
.anchor{ display:block; height:0; scroll-margin-top:84px; }

/* ---------- Hero ---------- */
.hero{ margin-top:86px; border-radius:22px; padding:3.2rem 3rem; color:#fff; position:relative; overflow:hidden;
  background:radial-gradient(circle at 82% 25%, rgba(34,211,238,.30), transparent 46%), linear-gradient(135deg,#071326 0%,#0F2A52 100%);
  box-shadow:0 22px 48px rgba(8,22,44,.25); }
.hero:before{ content:""; position:absolute; inset:0; pointer-events:none;
  background-image:linear-gradient(rgba(255,255,255,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.045) 1px,transparent 1px);
  background-size:38px 38px; -webkit-mask-image:radial-gradient(circle at 75% 30%,#000,transparent 72%); mask-image:radial-gradient(circle at 75% 30%,#000,transparent 72%); }
.hero-grid{ position:relative; display:grid; grid-template-columns:1.25fr .75fr; gap:2rem; align-items:center; }
.hero-badges{ display:flex; flex-wrap:wrap; gap:.5rem; margin-bottom:1.2rem; }
.hero-badge{ display:inline-block; background:rgba(34,211,238,.14); border:1px solid rgba(34,211,238,.5); color:#67E8F9; padding:.3rem .85rem; border-radius:999px; font-size:.8rem; font-weight:700; }
.hero-badge.soft{ background:rgba(255,255,255,.07); border-color:rgba(255,255,255,.2); color:#C7D6EC; font-weight:600; }
.hero-title{ font-size:3.4rem; line-height:1.04; font-weight:800; letter-spacing:-.035em; margin:0 0 1rem 0; color:#fff; }
.hero-desc{ color:#C0D0E8; font-size:1.05rem; line-height:1.65; max-width:56ch; margin:0 0 1.5rem 0; }
.hero-actions{ display:flex; gap:.7rem; flex-wrap:wrap; }
.btn{ display:inline-block; padding:.78rem 1.35rem; border-radius:11px; font-weight:700; font-size:.95rem; text-decoration:none !important; transition:transform .12s, box-shadow .12s; }
.btn-primary{ background:var(--cyan-2); color:#06243A !important; box-shadow:0 10px 26px rgba(34,211,238,.35); }
.btn-ghost{ border:1.5px solid rgba(255,255,255,.35); color:#fff !important; }
.btn:hover{ transform:translateY(-1px); }
.hero-id{ margin-top:1.7rem; padding-top:1rem; border-top:1px solid rgba(255,255,255,.14); color:#9FB4D3; font-size:.85rem; line-height:1.55; max-width:70ch; }
.hero-art svg{ width:100%; height:auto; max-height:270px; }

/* ---------- KPI ---------- */
.kpi-grid{ display:grid; grid-template-columns:repeat(4,1fr); gap:1rem; }
.kpi{ display:flex; gap:.9rem; align-items:flex-start; background:var(--card); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem; box-shadow:0 6px 20px rgba(15,23,42,.05); }
.k-ico{ flex:0 0 42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#CFFAFE,#ECFEFF); border:1px solid #A5F3FC; display:flex; align-items:center; justify-content:center; }
.k-ico svg{ width:21px; height:21px; stroke:#0E7490; fill:none; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }
.kpi .k-label{ color:var(--muted); font-size:.8rem; font-weight:600; }
.kpi .k-value{ font-size:1.5rem; font-weight:800; color:var(--navy); margin:.15rem 0 .05rem 0; letter-spacing:-.02em; line-height:1.2; }
.kpi .k-note{ color:var(--muted); font-size:.76rem; line-height:1.4; }
.dot{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:.45rem; }
.dot.pulse{ animation:pulse 2.2s ease-out infinite; }
@keyframes pulse{ 0%{ box-shadow:0 0 0 0 rgba(5,150,105,.5);} 70%{ box-shadow:0 0 0 8px rgba(5,150,105,0);} 100%{ box-shadow:0 0 0 0 rgba(5,150,105,0);} }
@media (prefers-reduced-motion: reduce){ .dot.pulse{ animation:none; } html, body, [data-testid="stMain"], section.main{ scroll-behavior:auto; } }

/* ---------- Section ---------- */
.sec-head{ margin:2.6rem 0 .3rem 0; }
.sec-title{ font-size:1.85rem; font-weight:800; color:var(--navy); letter-spacing:-.02em; margin:0; }
.sec-desc{ color:var(--muted); margin:.35rem 0 0 0; max-width:75ch; line-height:1.6; }
.sec-head:after{ content:""; display:block; width:54px; height:4px; border-radius:4px; background:var(--cyan); margin-top:.8rem; }

[data-testid="stVerticalBlockBorderWrapper"]{ background:var(--card); border:1px solid var(--line) !important; border-radius:18px !important; box-shadow:0 6px 22px rgba(15,23,42,.06); }
.card-title{ font-weight:800; color:var(--navy); font-size:1.08rem; margin-bottom:.2rem; }
.card-sub{ color:var(--muted); font-size:.85rem; margin-bottom:.4rem; line-height:1.5; }

/* ---------- Topologi gelap ---------- */
.st-key-topo{ background:linear-gradient(180deg,#0B1426,#0D1A33); border:1px solid #1A2B50; border-radius:20px; padding:1.4rem 1.4rem 1.2rem 1.4rem; box-shadow:0 22px 48px rgba(8,22,44,.28); }
.st-key-topo img{ border-radius:14px; }
.topo-head{ display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap; margin-bottom:.2rem; }
.topo-title{ color:#fff; font-weight:800; font-size:1.3rem; letter-spacing:-.01em; }
.topo-sub{ color:#8FA3C4; font-size:.86rem; margin-top:.15rem; }
.topo-head .pill{ background:rgba(34,211,238,.12); border:1px solid rgba(34,211,238,.4); color:#67E8F9; }
.dpanel{ background:#101C36; border:1px solid #1E3058; border-radius:14px; padding:1rem 1.1rem; margin-bottom:.8rem; }
.dp-title{ color:#fff; font-weight:700; font-size:.92rem; margin-bottom:.6rem; }
.dp-row{ display:flex; align-items:center; gap:.6rem; color:#A9BBD8; font-size:.84rem; padding:.28rem 0; }
.dp-row b{ margin-left:auto; color:#fff; font-weight:700; }
.dp-note{ color:#7C8FB0; font-size:.76rem; margin-top:.5rem; line-height:1.5; }
.ln{ display:inline-block; width:26px; height:0; border-top:4px solid; border-radius:3px; }
.ln.cyan{ border-color:#22D3EE; box-shadow:0 0 8px rgba(34,211,238,.7); } .ln.grey{ border-color:#3E5A8C; border-top-width:3px; } .ln.red{ border-color:#EF4444; border-top-style:dashed; border-top-width:2px; }
.sdot{ width:9px; height:9px; border-radius:50%; display:inline-block; }

/* ---------- Widget Streamlit ---------- */
.stApp label p, .stApp [data-testid="stWidgetLabel"] p{ color:var(--navy) !important; font-weight:700; font-size:.88rem; }
.stApp [data-baseweb="select"] > div{ border-radius:10px; border-color:var(--line); background:#F8FAFC; }
.stApp [data-baseweb="select"] > div:focus-within{ border-color:var(--cyan); box-shadow:0 0 0 3px rgba(6,182,212,.18); }
.stApp [data-baseweb="select"] div, .stApp [data-baseweb="select"] span{ color:var(--ink); }
.stApp [data-testid="stSlider"] [role="slider"]{ background:var(--cyan) !important; box-shadow:0 0 0 4px rgba(6,182,212,.2); }
.stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"]{ color:var(--navy); font-weight:700; }
.stApp [data-testid="stExpander"]{ border:1px solid var(--line); border-radius:14px; background:var(--card); }
.stApp [data-testid="stExpander"] summary p{ color:var(--navy); font-weight:700; }

/* ---------- Hasil ---------- */
.param-bar{ display:flex; flex-wrap:wrap; gap:.5rem; margin:.1rem 0; }
.pill{ background:var(--cyan-soft); border:1px solid #A5F3FC; color:#155E75; padding:.28rem .75rem; border-radius:999px; font-size:.82rem; font-weight:600; }
.sum{ display:flex; justify-content:space-between; align-items:center; padding:.6rem 0; border-bottom:1px solid var(--line); }
.sum span{ color:var(--muted); font-size:.88rem; } .sum b{ color:var(--navy); font-size:.98rem; }
.route-pill{ display:inline-block; background:#DCFCE7; border:1px solid #86EFAC; color:#166534; font-weight:700; padding:.42rem .9rem; border-radius:999px; font-size:.88rem; margin:.9rem 0 1rem 0; }
.route{ display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; margin:.5rem 0 1rem 0; }
.chip{ width:42px; height:42px; border-radius:12px; background:var(--navy); color:#fff; font-weight:800; display:flex; align-items:center; justify-content:center; }
.chip.end{ background:var(--cyan-2); color:#06243A; box-shadow:0 6px 14px rgba(6,182,212,.35); }
.arrow{ color:var(--cyan); font-weight:800; font-size:1.1rem; }
.metric-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:.8rem; }
.metric{ background:#F8FAFC; border:1px solid var(--line); border-radius:14px; padding:.9rem 1rem; }
.metric .m-label{ color:var(--muted); font-size:.78rem; font-weight:600; }
.metric .m-value{ color:var(--navy); font-size:1.55rem; font-weight:800; letter-spacing:-.02em; }
.metric .m-unit{ font-size:.85rem; font-weight:600; color:var(--muted); margin-left:.15rem; }
.metric.hl{ background:var(--cyan-soft); border-color:#A5F3FC; }
.sub-title{ color:var(--navy); font-weight:700; font-size:.9rem; margin:1.1rem 0 .3rem 0; }
.alert{ border-radius:12px; padding:1rem 1.1rem; font-size:.92rem; line-height:1.55; }
.alert.bad{ background:#FEF2F2; border:1px solid #FECACA; color:#991B1B; }
.alert.info{ background:#EFF6FF; border:1px solid #BFDBFE; color:#1E3A8A; }
.alert.good{ background:#F0FDF4; border:1px solid #BBF7D0; color:#166534; }
.badge{ display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.75rem; font-weight:700; }
.badge.ok{ background:#DCFCE7; color:#166534; } .badge.no{ background:#FEE2E2; color:#991B1B; }

/* ---------- Tabel ---------- */
.tbl-wrap{ overflow-x:auto; }
table.t{ width:100%; border-collapse:collapse; font-size:.9rem; }
table.t th{ text-align:left; color:var(--muted); font-weight:700; font-size:.8rem; padding:.6rem .8rem; border-bottom:2px solid var(--line); white-space:nowrap; }
table.t td{ padding:.6rem .8rem; border-bottom:1px solid var(--line); color:var(--ink); white-space:nowrap; }
table.t tr.dim td{ color:#94A3B8; }
table.t td.best{ color:#0E7490; font-weight:800; }

/* ---------- About ---------- */
.about-grid{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; }
.about-card{ background:var(--card); border:1px solid var(--line); border-radius:18px; padding:1.5rem; box-shadow:0 6px 22px rgba(15,23,42,.06); border-top:4px solid var(--cyan); }
.about-card h4{ margin:0 0 .5rem 0; color:var(--navy); font-size:1.05rem; font-weight:800; }
.about-card p, .about-card li{ color:#334155; font-size:.92rem; line-height:1.65; }
.about-card code{ background:#F1F5F9; color:var(--navy); padding:.1rem .4rem; border-radius:6px; font-size:.85rem; }
.steps{ counter-reset:s; list-style:none; padding:0; margin:0; }
.steps li{ counter-increment:s; position:relative; padding-left:2.2rem; margin-bottom:.55rem; }
.steps li:before{ content:counter(s); position:absolute; left:0; top:.05rem; width:1.5rem; height:1.5rem; border-radius:50%; background:var(--navy); color:#fff; font-size:.78rem; font-weight:700; display:flex; align-items:center; justify-content:center; }
.footer{ margin-top:2.5rem; padding:1.4rem 0 0 0; border-top:1px solid var(--line); color:var(--muted); font-size:.85rem; text-align:center; }

/* ---------- Responsif ---------- */
@media (max-width:900px){
  .hero{ padding:2rem 1.4rem; } .hero-grid{ grid-template-columns:1fr; } .hero-art{ display:none; }
  .hero-title{ font-size:2.3rem; }
  .kpi-grid{ grid-template-columns:repeat(2,1fr); } .about-grid{ grid-template-columns:1fr; }
  .nav-links a{ padding:.45rem .6rem; font-size:.85rem; }
  .st-key-topo{ padding:1rem; }
}
@media (max-width:560px){
  .kpi-grid{ grid-template-columns:1fr; } .metric-grid{ grid-template-columns:1fr; }
  .nav-links a{ padding:.4rem .45rem; font-size:.78rem; } .nav-brand{ font-size:1.05rem; }
  .hero-title{ font-size:1.9rem; } .sec-title{ font-size:1.5rem; }
}
</style>
"""

LOGO_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#06243A" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2.2"/><circle cx="19" cy="6" r="2.2"/>'
    '<circle cx="12" cy="18" r="2.2"/><path d="M7 6h10M6.3 7.8l4.7 8.2M17.7 7.8L13 16"/></svg>'
)

HERO_SVG = """
<svg viewBox="0 0 320 240" fill="none" xmlns="http://www.w3.org/2000/svg">
<g stroke="rgba(159,180,211,.45)" stroke-width="2"><line x1="40" y1="120" x2="110" y2="50"/><line x1="40" y1="120" x2="110" y2="190"/>
<line x1="110" y1="50" x2="110" y2="190"/><line x1="110" y1="50" x2="210" y2="45"/><line x1="110" y1="190" x2="210" y2="195"/>
<line x1="210" y1="45" x2="210" y2="195"/><line x1="210" y1="45" x2="285" y2="120"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g stroke="#22D3EE" stroke-opacity=".18" stroke-width="16" stroke-linecap="round"><line x1="40" y1="120" x2="110" y2="190"/><line x1="110" y1="190" x2="210" y2="195"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g stroke="#22D3EE" stroke-width="5" stroke-linecap="round"><line x1="40" y1="120" x2="110" y2="190"/><line x1="110" y1="190" x2="210" y2="195"/><line x1="210" y1="195" x2="285" y2="120"/></g>
<g fill="#13233F" stroke="#3E5A8C" stroke-width="2"><rect x="95" y="35" width="30" height="30" rx="8"/><rect x="195" y="30" width="30" height="30" rx="8"/></g>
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
      <a class="nav-brand" href="#home" target="_self"><span class="mark">{LOGO_SVG}</span>IoTRoute</a>
      <div class="nav-links">
        <a href="#home" target="_self">Home</a>
        <a href="#network" target="_self">Network</a>
        <a href="#optimization" target="_self" class="cta">Optimization</a>
        <a href="#about" target="_self">About</a>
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
        <div class="hero-title">Smart IoT Network Routing</div>
        <p class="hero-desc">Temukan jalur komunikasi terbaik antarperangkat IoT dengan algoritma Floyd-Warshall.
        Pilih perangkat asal dan tujuan, tentukan kebutuhan bandwidth, lalu bandingkan jalur berbiaya terendah
        dengan jalur ber-latency terendah.</p>
        <div class="hero-actions">
          <a class="btn btn-primary" href="#optimization" target="_self">Mulai optimasi</a>
          <a class="btn btn-ghost" href="#network" target="_self">Lihat jaringan</a>
        </div>
        <div class="hero-id"><b style="color:#fff">IoTRoute</b>: Simulasi Optimasi Jalur Komunikasi Antarperangkat
        Internet of Things Menggunakan Algoritma Floyd-Warshall Berdasarkan Biaya dan Latency dengan Kendala Bandwidth.{penulis}</div>
      </div>
      <div class="hero-art">{HERO_SVG}</div>
    </div></div>
    """)


def section_header(anchor, title, desc):
    html(f"""
    <div id="{anchor}" class="anchor"></div>
    <div class="sec-head"><div class="sec-title">{title}</div><p class="sec-desc">{desc}</p></div>
    """)


def render_kpis(n_nodes, n_edges, n_eligible, status):
    warna = {"found": "#059669", "notfound": "#DC2626", "invalid": "#F59E0B"}[status["kind"]]
    pulse = " pulse" if status["kind"] == "found" else ""
    html(f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="k-ico">{ICON_DEVICES}</div><div><div class="k-label">Jumlah perangkat</div><div class="k-value">{n_nodes}</div><div class="k-note">Perangkat A sampai F</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_LINKS}</div><div><div class="k-label">Jumlah koneksi</div><div class="k-value">{n_edges}</div><div class="k-note">{n_eligible} memenuhi bandwidth saat ini</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_ALGO}</div><div><div class="k-label">Algoritma</div><div class="k-value" style="font-size:1.25rem;padding-top:.2rem">Floyd-Warshall</div><div class="k-note">All-pairs shortest path, O(V³)</div></div></div>
      <div class="kpi"><div class="k-ico">{ICON_STATUS}</div><div><div class="k-label">Status simulasi</div><div class="k-value" style="font-size:1.15rem;padding-top:.3rem"><span class="dot{pulse}" style="background:{warna}"></span>{status["title"]}</div><div class="k-note">{status["note"]}</div></div></div>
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
    return html_table([""] + NODES, rows)


def topology_panels_html(status, eligible, rejected, min_bw):
    """Panel legenda, status perangkat, dan statistik di sisi kanan topologi."""
    n = {k: sum(1 for v in status.values() if v == k) for k in ("path", "active", "isolated")}
    return f"""
    <div class="dpanel"><div class="dp-title">Legenda koneksi</div>
      <div class="dp-row"><span class="ln cyan"></span>Jalur optimal</div>
      <div class="dp-row"><span class="ln grey"></span>Memenuhi bandwidth</div>
      <div class="dp-row"><span class="ln red"></span>Difilter</div>
      <div class="dp-note">Label koneksi: biaya | bandwidth | latency</div></div>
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
                         'sehingga tidak ada trade-off antara biaya dan latency untuk rute ini.</div>')
                else:
                    html(f'<div class="alert info" style="margin-top:.8rem">Memilih jalur latency minimum menghemat '
                         f'<b>{mc["latency"] - ml["latency"]} ms</b> latency, dengan tambahan biaya '
                         f'<b>{ml["cost"] - mc["cost"]}</b> dibanding jalur biaya minimum.</div>')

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
        section_header("about", "About", "Tujuan aplikasi, cara kerja algoritma, dan batasan data yang dipakai.")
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


if __name__ == "__main__":
    main()
