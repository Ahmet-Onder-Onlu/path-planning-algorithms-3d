import matplotlib.pyplot as plt

# -------------------------
# VERİLER (GÜNCELLENMİŞ)
# -------------------------
times = [0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0]

comp_times = [
    0.0,      # time=0 için hesaplama yok (placeholder)
    6.350,
    7.972,
    5.881,
    6.189,
    5.922,
    5.780,    # yeni eklenen time=11.0 verisi
    5.893,
    5.648,
    6.449
]

route_lengths = [
    None,        # time=0 için rota yok (grafikte boş kalır)
    11859.04,
    11696.12,
    10054.28,
    9563.95,
    8494.53,
    7608.84,     # yeni eklenen rota uzunluğu
    7169.28,
    6038.52,
    6319.58
]

# -------------------------
# GRAFİK OLUŞTURMA
# -------------------------
fig, ax1 = plt.subplots(figsize=(12,6))

# --- BAR PLOT: Hesaplama Süreleri ---
bars = ax1.bar(times, comp_times, color="steelblue", alpha=0.7, width=0.8)
ax1.set_xlabel("Time since start (s)")
ax1.set_ylabel("Computation time (s)", color="steelblue")
ax1.tick_params(axis='y', labelcolor='steelblue')

# Bar üstü değerleri
for t, c in zip(times, comp_times):
    if c > 0:
        ax1.text(t, c + 0.1, f"{c:.3f}s", ha="center", va="bottom", fontsize=10)

# --- LINE PLOT: Route Length ---
ax2 = ax1.twinx()
ax2.plot(times, route_lengths, color="red", marker="o", linewidth=2)
ax2.set_ylabel("Route length (m)", color="red")
ax2.tick_params(axis='y', labelcolor='red')

# Nokta üstü rota uzunluğu yazma
for t, r in zip(times, route_lengths):
    if r is not None:
        ax2.text(t, r + 50, f"{r:.0f}m", color="red", fontsize=9, ha="center")

# Başlık
plt.title("Dynamic Replanning: Computation Time & Route Length vs. Time")

plt.grid(axis='y', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.show()
