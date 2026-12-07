"""
IoT Network Path Optimizer
==========================
Proyek UAS Riset Operasi:
"Optimasi Penentuan Jalur Komunikasi Antarperangkat IoT
 dengan Mempertimbangkan Biaya dan Kapasitas Koneksi"

Cara menjalankan:
    streamlit run app.py

Ringkasan cara kerja program:
1. Pengguna memilih perangkat asal, perangkat tujuan, dan kebutuhan bandwidth.
2. Koneksi yang kapasitasnya < kebutuhan bandwidth dibuang dari graf.
3. Algoritma Dijkstra dan Bellman-Ford (ditulis manual) mencari jalur
   berbiaya terkecil pada graf yang SAMA (hasil penyaringan).
4. Hasil ditampilkan sebagai teks, tabel perbandingan, dan gambar graf.
"""

import time

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. DATA JARINGAN IoT
# ---------------------------------------------------------------------------

# Daftar perangkat (node)
NODES = ["A", "B", "C", "D", "E", "F"]

# Daftar koneksi (edge): (perangkat_1, perangkat_2, biaya, kapasitas_Mbps)
# Koneksi bersifat dua arah (tidak berarah / undirected).
EDGES = [
    ("A", "B", 4, 20),
    ("A", "C", 7, 15),
    ("B", "C", 2, 10),
    ("B", "D", 6, 20),
    ("C", "D", 3, 15),
    ("C", "E", 5, 12),
    ("D", "E", 2, 8),
    ("D", "F", 7, 20),
    ("E", "F", 3, 15),
]

# Posisi tiap perangkat saat digambar (dibuat tetap supaya gambar konsisten)
POSITIONS = {
    "A": (0, 1),
    "B": (1, 2),
    "C": (1, 0),
    "D": (3, 2),
    "E": (3, 0),
    "F": (4, 1),
}

INF = float("inf")  # nilai "tak hingga" untuk jarak awal


# ---------------------------------------------------------------------------
# 2. PENYARINGAN KAPASITAS
# ---------------------------------------------------------------------------

def filter_edges(edges, required_bandwidth):
    """
    Pisahkan koneksi menjadi dua kelompok:
    - valid   : kapasitas >= kebutuhan bandwidth (boleh dipakai)
    - invalid : kapasitas <  kebutuhan bandwidth (dikeluarkan dari graf)
    """
    valid, invalid = [], []
    for u, v, cost, cap in edges:
        if cap >= required_bandwidth:
            valid.append((u, v, cost, cap))
        else:
            invalid.append((u, v, cost, cap))
    return valid, invalid


def build_adjacency(nodes, valid_edges):
    """
    Ubah daftar koneksi valid menjadi 'daftar tetangga' (adjacency list).
    Contoh: adj["A"] = [("B", 4), ("C", 7)]
    Karena koneksi dua arah, tiap koneksi dicatat di kedua perangkat.
    """
    adj = {node: [] for node in nodes}
    for u, v, cost, _cap in valid_edges:
        adj[u].append((v, cost))
        adj[v].append((u, cost))
    return adj


# ---------------------------------------------------------------------------
# 3. ALGORITMA (DITULIS MANUAL, TANPA nx.shortest_path)
# ---------------------------------------------------------------------------

def reconstruct_path(previous, source, target):
    """
    Susun jalur dari 'previous' (catatan perangkat sebelumnya).
    Telusuri mundur dari tujuan ke asal, lalu balik urutannya.
    Mengembalikan list kosong jika tujuan tidak terjangkau.
    """
    path = []
    current = target
    while current is not None:
        path.append(current)
        current = previous[current]
    path.reverse()
    # Jika elemen pertama bukan asal, berarti tidak ada jalur
    if path and path[0] == source:
        return path
    return []


def dijkstra(nodes, adj, source, target):
    """
    Algoritma Dijkstra.
    Ide: setiap langkah, pilih perangkat yang BELUM diproses dengan jarak
    sementara terkecil, lalu perbarui jarak tetangganya.
    Syarat: semua biaya tidak negatif (benar untuk kasus ini).
    """
    dist = {node: INF for node in nodes}        # jarak terkecil sementara
    previous = {node: None for node in nodes}   # perangkat sebelumnya di jalur
    visited = set()                             # perangkat yang sudah final
    dist[source] = 0

    while True:
        # Cari perangkat belum diproses dengan jarak sementara terkecil
        current = None
        smallest = INF
        for node in nodes:
            if node not in visited and dist[node] < smallest:
                smallest = dist[node]
                current = node

        # Berhenti jika tidak ada lagi yang bisa dijangkau
        if current is None:
            break

        # Jarak ke tujuan sudah final, tidak perlu lanjut
        if current == target:
            break

        visited.add(current)

        # Relaksasi: cek apakah lewat 'current' memberi jarak lebih pendek
        for neighbor, cost in adj[current]:
            if neighbor not in visited:
                new_distance = dist[current] + cost
                if new_distance < dist[neighbor]:
                    dist[neighbor] = new_distance
                    previous[neighbor] = current

    path = reconstruct_path(previous, source, target)
    total_cost = dist[target] if path else None
    return path, total_cost


def bellman_ford(nodes, valid_edges, source, target):
    """
    Algoritma Bellman-Ford.
    Ide: ulangi (jumlah perangkat - 1) kali, setiap putaran memeriksa SEMUA
    koneksi dan memperbarui jarak jika ditemukan yang lebih pendek.
    Karena koneksi dua arah, tiap koneksi diperiksa pada kedua arah.
    """
    dist = {node: INF for node in nodes}
    previous = {node: None for node in nodes}
    dist[source] = 0

    # Ubah koneksi dua arah menjadi dua koneksi searah
    directed_edges = []
    for u, v, cost, _cap in valid_edges:
        directed_edges.append((u, v, cost))
        directed_edges.append((v, u, cost))

    # Ulangi paling banyak (V - 1) putaran
    for _ in range(len(nodes) - 1):
        updated = False
        for u, v, cost in directed_edges:
            if dist[u] != INF and dist[u] + cost < dist[v]:
                dist[v] = dist[u] + cost
                previous[v] = u
                updated = True
        # Jika tidak ada perubahan, hasil sudah final -> boleh berhenti lebih awal
        if not updated:
            break

    # Pemeriksaan siklus negatif (tidak akan terjadi karena semua biaya positif)
    for u, v, cost in directed_edges:
        if dist[u] != INF and dist[u] + cost < dist[v]:
            return [], None

    path = reconstruct_path(previous, source, target)
    total_cost = dist[target] if path else None
    return path, total_cost


def run_algorithm(func, args, repeat=1000):
    """
    Jalankan algoritma dan ukur waktu eksekusinya.
    Karena graf sangat kecil, algoritma dijalankan 'repeat' kali lalu diambil
    rata-ratanya agar hasil waktu lebih stabil. Hasilnya dalam milidetik (ms).
    """
    path, cost = func(*args)  # hasil jalur dan biaya

    start = time.perf_counter()
    for _ in range(repeat):
        func(*args)
    end = time.perf_counter()

    avg_ms = (end - start) / repeat * 1000
    return path, cost, avg_ms


# ---------------------------------------------------------------------------
# 4. VISUALISASI GRAF
# ---------------------------------------------------------------------------

def draw_graph(valid_edges, invalid_edges, best_path, source, target):
    """
    Gambar graf dengan Matplotlib + NetworkX.
    - Hijau          : koneksi memenuhi kebutuhan bandwidth
    - Merah putus2   : koneksi TIDAK memenuhi (dikeluarkan dari graf)
    - Biru tebal     : jalur terbaik yang ditemukan
    """
    graph = nx.Graph()
    graph.add_nodes_from(NODES)
    for u, v, cost, cap in valid_edges + invalid_edges:
        graph.add_edge(u, v, cost=cost, cap=cap)

    fig, ax = plt.subplots(figsize=(9, 5))

    # Warna node: asal = hijau tua, tujuan = oranye, lainnya = biru muda
    node_colors = []
    for node in graph.nodes:
        if node == source:
            node_colors.append("#2e7d32")
        elif node == target:
            node_colors.append("#ef6c00")
        else:
            node_colors.append("#90caf9")

    # Koneksi valid (hijau)
    valid_list = [(u, v) for u, v, _c, _p in valid_edges]
    nx.draw_networkx_edges(
        graph, POSITIONS, edgelist=valid_list,
        edge_color="#43a047", width=2.5, ax=ax,
    )

    # Koneksi tidak valid (merah putus-putus)
    invalid_list = [(u, v) for u, v, _c, _p in invalid_edges]
    nx.draw_networkx_edges(
        graph, POSITIONS, edgelist=invalid_list,
        edge_color="#e53935", width=2, style="dashed", ax=ax,
    )

    # Jalur terbaik (biru tebal), digambar di atas koneksi lain
    if best_path and len(best_path) > 1:
        path_edges = list(zip(best_path[:-1], best_path[1:]))
        nx.draw_networkx_edges(
            graph, POSITIONS, edgelist=path_edges,
            edge_color="#1565c0", width=7, alpha=0.8, ax=ax,
        )

    # Node dan labelnya
    nx.draw_networkx_nodes(
        graph, POSITIONS, node_color=node_colors,
        node_size=1100, edgecolors="black", ax=ax,
    )
    nx.draw_networkx_labels(
        graph, POSITIONS, font_size=14, font_weight="bold", ax=ax,
    )

    # Label pada koneksi: "biaya | kapasitas"
    edge_labels = {
        (u, v): f"biaya {cost}\n{cap} Mbps"
        for u, v, cost, cap in valid_edges + invalid_edges
    }
    nx.draw_networkx_edge_labels(
        graph, POSITIONS, edge_labels=edge_labels, font_size=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
        ax=ax,
    )

    # Legenda manual
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color="#43a047", lw=3, label="Koneksi memenuhi bandwidth"),
        Line2D([0], [0], color="#e53935", lw=2, ls="--",
               label="Koneksi tidak memenuhi (dikeluarkan)"),
        Line2D([0], [0], color="#1565c0", lw=6, alpha=0.8, label="Jalur terbaik"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2e7d32",
               markeredgecolor="black", markersize=12, label="Asal"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ef6c00",
               markeredgecolor="black", markersize=12, label="Tujuan"),
    ]
    ax.legend(handles=legend_items, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=False)

    ax.set_axis_off()
    ax.margins(0.12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. ANTARMUKA STREAMLIT
# ---------------------------------------------------------------------------

def format_path(path):
    """Ubah list ['A','B'] menjadi teks 'A → B'."""
    return " → ".join(path) if path else "-"


def main():
    st.set_page_config(page_title="IoT Network Path Optimizer", page_icon="📡",
                       layout="wide")

    st.title("📡 IoT Network Path Optimizer")
    st.caption(
        "Optimasi Penentuan Jalur Komunikasi Antarperangkat IoT dengan "
        "Mempertimbangkan Biaya dan Kapasitas Koneksi"
    )

    # ----- Input pengguna -----
    st.subheader("1. Pengaturan Simulasi")
    col1, col2, col3 = st.columns(3)
    with col1:
        source = st.selectbox("Perangkat asal", NODES, index=0)
    with col2:
        target = st.selectbox("Perangkat tujuan", NODES, index=len(NODES) - 1)
    with col3:
        bandwidth = st.number_input(
            "Kebutuhan bandwidth (Mbps)", min_value=1, max_value=50,
            value=10, step=1,
        )

    # Validasi: asal dan tujuan tidak boleh sama
    if source == target:
        st.warning("Perangkat asal dan tujuan sama. Pilih dua perangkat yang berbeda.")
        st.stop()

    # ----- Penyaringan kapasitas (dipakai bersama oleh kedua algoritma) -----
    valid_edges, invalid_edges = filter_edges(EDGES, bandwidth)
    adjacency = build_adjacency(NODES, valid_edges)

    # ----- Jalankan kedua algoritma pada graf yang sama -----
    d_path, d_cost, d_time = run_algorithm(
        dijkstra, (NODES, adjacency, source, target))
    b_path, b_cost, b_time = run_algorithm(
        bellman_ford, (NODES, valid_edges, source, target))

    # ----- Hasil -----
    st.subheader("2. Hasil Pencarian Jalur")

    if not d_path:
        st.error(
            f"Tidak ditemukan jalur dari {source} ke {target} dengan kebutuhan "
            f"bandwidth {bandwidth} Mbps. Semua jalur terputus karena koneksi "
            "berkapasitas lebih kecil dikeluarkan dari graf."
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jalur terpendek (Dijkstra)", format_path(d_path))
        c2.metric("Total biaya", d_cost)
        c3.metric("Jumlah lompatan (hop)", len(d_path) - 1)

        if d_cost != b_cost:
            st.error("Total biaya kedua algoritma berbeda. Periksa kembali kode.")
        elif d_path != b_path:
            st.info(
                "Kedua algoritma menemukan total biaya yang sama, tetapi jalurnya "
                "berbeda. Ini wajar: terdapat lebih dari satu jalur dengan biaya "
                "terkecil yang sama."
            )
        else:
            st.success("Dijkstra dan Bellman-Ford menemukan jalur dan biaya yang sama.")

    # ----- Tabel perbandingan -----
    st.subheader("3. Tabel Perbandingan Dijkstra vs Bellman-Ford")
    comparison = pd.DataFrame({
        "Algoritma": ["Dijkstra", "Bellman-Ford"],
        "Jalur": [format_path(d_path), format_path(b_path)],
        "Total Biaya": [d_cost if d_path else "-", b_cost if b_path else "-"],
        "Jumlah Hop": [len(d_path) - 1 if d_path else "-",
                       len(b_path) - 1 if b_path else "-"],
        "Waktu Eksekusi (ms)": [round(d_time, 5), round(b_time, 5)],
        "Status": ["Jalur ditemukan" if d_path else "Tidak ada jalur",
                   "Jalur ditemukan" if b_path else "Tidak ada jalur"],
    })
    st.dataframe(comparison, hide_index=True)
    st.caption(
        "Waktu eksekusi adalah rata-rata dari 1000 kali pengulangan pada graf "
        "kecil ini. Nilainya bergantung pada komputer/server dan bisa berubah "
        "setiap dijalankan."
    )

    # ----- Visualisasi -----
    st.subheader("4. Visualisasi Graf")
    fig = draw_graph(valid_edges, invalid_edges, d_path, source, target)
    st.pyplot(fig)
    plt.close(fig)  # bebaskan memori

    # ----- Tabel status koneksi -----
    st.subheader("5. Status Koneksi")
    status_rows = []
    for u, v, cost, cap in EDGES:
        status_rows.append({
            "Koneksi": f"{u}-{v}",
            "Biaya": cost,
            "Kapasitas (Mbps)": cap,
            "Status": ("Dipakai" if cap >= bandwidth
                       else "Dikeluarkan (kapasitas < kebutuhan)"),
        })
    st.dataframe(pd.DataFrame(status_rows), hide_index=True)

    # ----- Penjelasan algoritma -----
    st.subheader("6. Cara Kerja Algoritma")
    with st.expander("Dijkstra", expanded=True):
        st.markdown(
            """
1. Beri jarak 0 pada perangkat asal dan jarak tak hingga pada perangkat lain.
2. Pilih perangkat yang belum diproses dengan jarak sementara terkecil.
3. Untuk setiap tetangganya, hitung jarak baru lewat perangkat tersebut. Jika
   lebih kecil dari jarak sebelumnya, perbarui jarak dan catat perangkat sebelumnya.
4. Tandai perangkat itu selesai, lalu ulangi langkah 2-3 sampai tujuan terpilih
   atau tidak ada perangkat yang bisa dijangkau.
5. Jalur disusun dengan menelusuri catatan perangkat sebelumnya dari tujuan ke asal.

Dijkstra cepat, tetapi hanya benar jika tidak ada biaya negatif.
"""
        )
    with st.expander("Bellman-Ford", expanded=True):
        st.markdown(
            """
1. Beri jarak 0 pada perangkat asal dan jarak tak hingga pada perangkat lain.
2. Periksa **semua** koneksi. Jika lewat suatu koneksi jarak ke perangkat lain
   menjadi lebih kecil, perbarui jarak dan catat perangkat sebelumnya.
3. Ulangi langkah 2 sebanyak (jumlah perangkat - 1) kali, atau berhenti lebih
   awal jika dalam satu putaran tidak ada perubahan.
4. Jalur disusun dengan menelusuri catatan perangkat sebelumnya dari tujuan ke asal.

Bellman-Ford lebih lambat, tetapi bisa menangani biaya negatif dan mampu
mendeteksi siklus negatif.
"""
        )
    st.markdown(
        "**Catatan:** koneksi dengan kapasitas lebih kecil dari kebutuhan "
        "bandwidth dibuang lebih dahulu, sehingga kedua algoritma bekerja pada "
        "graf yang persis sama."
    )


if __name__ == "__main__":
    main()
