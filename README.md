UAV Path Planning (3D)

Bu proje, 3B bir ortamda insansız hava aracı (UAV) için kinematik kısıtlar altında yol planlaması yapar. Grafik üretimi (PRM / Octree / Grid), global arama (Dijkstra, A*, Theta*, Lazy Theta*), eğri yumuşatma (B‑Spline, Bezier, Dubins‑like, Euler spiral) ve 3D görselleştirme/simülasyon içerir.

Önemli: Kod içi varsayılanlar kaldırıldı. Tüm yapılandırma JSON dosyasından okunur; isterseniz belirli alanları CLI ile override edebilirsiniz.

Demo

![Simulation](simulation.gif)

Özellikler

- 3B ortam: 10000 x 10000 x 5000 m çalışma hacmi (sabit)
- Engel modeli: Dikey silindirler [ox, oy, oz0, radius, height]
- Grafik oluşturma: PRM (uniform ve engel‑merkezli Gauss biased), Octree, Grid
- Global arama: Dijkstra, A*, Theta*, Lazy Theta* (tamamı kinematik kısıtlı)
- Eğri yumuşatma: B‑Spline, Bezier (Catmull‑Rom tabanlı), Dubins‑like fillet, Euler‑spiral benzeri
- Görselleştirme: Statik 3D çizim veya simülasyon animasyonu (GIF/MP4/PNG)
- Yapılandırma: JSON parametreleri + isteğe bağlı CLI override; sonuçlar `log.txt` dosyasına yazılır

Klasör Yapısı

- `run.py`: Ana giriş. Parametreleri okur, grafı kurar, seçilen aramaları çalıştırır, opsiyonel yumuşatma uygular ve görselleştirir/simüle eder.
- `examples/example_params.json`: Tam kapsamlı örnek parametre dosyası.
- `path_planner/`: Çekirdek kütüphane kodu.
  - `path_planner/graphs/`: Grafik üreticileri
    - `prm.py`: PRM örnekleme (uniform / engel‑merkezli Gauss) ve engel‑güvenli KNN bağları
    - `octree.py`: Octree tabanlı örnekleme; serbest yaprak merkezlerinden KNN graf
    - `grid_graph.py`: Düzenli 3B grid graf (6‑komşu)
  - `path_planner/global_paths/`: Global arama algoritmaları
    - `dijkstra.py`: Kinematik kısıtlı Dijkstra
    - `astar_kinematic.py`: Kinematik kısıtlı A*
    - `theta_star.py`: Kinematik kısıtlı Theta* (LOS ve koni kapısı seçenekleri)
    - `lazy_theta_star.py`: Lazy Theta* (LOS kontrolünü açılırken yapar)
  - `path_planner/curves/`: Eğri yumuşatma (post‑process)
    - `b_spline.py`, `bezier.py`, `dubins.py`, `euler_spiral.py`
  - `path_planner/visualize.py`: Statik 3B çizim (`plot_3d_scene`) ve simülasyon (`animate_simulation`).
  - `path_planner/utils.py`: Geometri/kinematik yardımcıları (mesafe, açı, dönüş yarıçapı, roll vb.)
- `requirements.txt`: Bağımlılıklar (numpy, matplotlib, scipy).
- `log.txt`: Son çalıştırmanın özet logu (otomatik yazılır).
- `simulation.gif`: Örnek simülasyon çıktısı.

Nasıl Çalışır

1) Grafik üretimi
- PRM: Serbest uzayda örnekle ve engel kesişimi olmayan KNN komşuları bağla.
- Octree: Serbest bölgeleri adaptif bölerek yaprak merkezlerinden düğüm çıkar, KNN ile bağla.
- Grid: 3B düzenli grid üret ve 6‑komşu bağları kur.

2) Global arama (kinematik kısıtlı)
- Kısıtlar: Minimum dönüş yarıçapı (`r_min`), hız (`speed`), maksimum pitch/roll/yaw değişimi.
- Algoritma: `global_algorithm` alanına göre Dijkstra / A* / Theta* / Lazy Theta* veya `all`.

3) Opsiyonel eğri yumuşatma
- `curve_smoothing` seçimine göre B‑Spline / Bezier / Dubins‑like / Euler‑spiral uygulanır.

4) Görselleştirme / Simülasyon
- `visualization_mode`: `static` ise PNG kaydeder veya pencere açar; `simulation` ise yolu sabit hızda izleyerek GIF/MP4/PNG üretir.

5) Kayıt
- Özet metrikler ve reddedilen kenar nedenleri `log.txt` içine yazılır.

Kurulum

- Gereksinimler: Python 3.10+ ve `pip`.
- Bağımlılıklar: `pip install -r requirements.txt`

GitHub’dan Klonlama

```bash
git clone https://github.com/Ahmet-Onder-Onlu/path_planning_algorithms_3D.git
cd path_planning_algorithms_3D
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Çalıştırma

- Varsayılan örnek parametrelerle (Windows PowerShell):
```powershell
python .\run.py --params .\examples\example_params.json
```
- Linux/macOS:
```bash
python3 run.py --params examples/example_params.json
```

Örnek Senaryolar

- PRM + A* + B‑Spline (statik çizim):
```bash
python run.py --params examples/example_params.json --global_algorithm a* --visualization_mode static --show_plot true
```
- Octree + Lazy Theta* + simülasyon (hızı override ederek):
```bash
python run.py --params examples/example_params.json --optimization_algorithm octree --global_algorithm lazytheta* --visualization_mode simulation --simulation_use_smooth true --simulation_speed_override 60
```
- Basit CLI override (örnek):
```bash
python run.py --params examples/example_params.json --num_samples 5000 --k 80 --rmin 45 --global_algorithm "theta*"
```

Çıktılar

- Statik: `demo_output.png` (pencere yerine dosyaya kaydetmek için `show_plot=false`).
- Simülasyon: `simulation.gif` (GIF yazılamazsa `simulation.mp4` veya `sim_frames/`).
- Log: `log.txt` içinde süreler, genişletilen düğüm sayısı, yol uzunlukları ve reddedilen kenar nedenleri.

Parametre Referansı (JSON)

Genel ve ortam
- `start`: [x, y, z] (m) başlangıç noktası.
- `goal`: [x, y, z] (m) hedef noktası.
- `start_yaw_deg`: Başlangıç yaw açısı (deg). Opsiyonel.
- `seed`: Rastgelelik tohumu (int).
- `show_plot`: true/false; true ise ekran, false ise dosya kaydı.
- Not: Ortam sınırları `run.py` içinde sabittir: X[0,10000], Y[0,10000], Z[0,5000].

UAV kinematik parametreleri
- `r_min`: En küçük dönüş yarıçapı (m).
- `speed`: Hız (m/s).
- `max_pitch_deg`, `max_roll_deg`, `max_yaw_deg`: Derece cinsinden sınırlar.

Graf/optimizasyon
- `optimization_algorithm`: `"prm"`, `"octree"` veya `"none"` (grid).
- `num_samples`: PRM örnek sayısı (öneri: 500–10000+).
- `k`: KNN komşu sayısı (öneri: 10–100).
- PRM örnekleme:
  - `prm_sampling_mode`: `"uniform"` veya `"gaussian"`.
  - `prm_obstacle_bias` (bool): `true` ise `gaussian` gibi davranır (geri uyumlu).
  - `prm_obstacle_bias_ratio`: Biased örnek oranı (varsayılan 0.6).
  - `prm_obstacle_sigma_scale`: Engel yarıçapı ile ölçekli Gauss sigma (varsayılan 2.0).
- Octree için gerekli:
  - `octree_max_depth` (int): Maks. derinlik.
  - `octree_min_size` (m): Yaprak kutu minimum boyutu.

Global algoritma
- `global_algorithm`: `"dijkstra"`, `"a*"`, `"theta*"`, `"lazytheta*"` veya `"all"`.

Theta* / Lazy Theta* ileri ayarlar
- `theta_use_cone` / `lazy_theta_use_cone` (bool): Koni kapısı etkinleştirme.
- `theta_cone_deg` / `lazy_theta_cone_deg` (deg): Koni açıklığı (öneri: 90–180).
- `theta_max_los_dist` / `lazy_theta_max_los_dist` (m veya null): LOS uzunluk sınırı; null ise sınırsız.

Eğri yumuşatma (post‑process)
- `curve_smoothing`: `"b_spline"`, `"bezier"`, `"dubins"`, `"euler_spiral"` veya boş/none.
- Ortak:
  - `curve_num_pts`: Çıkış noktası sayısı (varsayılan 200).
- B‑Spline:
  - `b_spline_degree`: Derece (varsayılan 3). SciPy gerekir; yoksa otomatik lineer ara değerleme ile geri düşer.
- Bezier (Catmull‑Rom benzeri):
  - `bezier_tension`: [0..1], 0 daha yumuşak, 1 poliline daha yakın.
- Dubins‑like:
  - `dubins_arc_samples`: 90° başına yay numunesi (öneri: 6–20).
- Euler‑spiral:
  - `euler_window` (m), `euler_samples_per_corner`: Pencere büyüklüğü ve köşe numunesi.

Görselleştirme / Simülasyon
- `visualization_mode`: `"static"` veya `"simulation"`.
- `simulation_dt`: Zaman adımı (s) (varsayılan 0.1).
- `simulation_algorithm`: `"auto"`, `"a*"`, `"theta*"`, `"lazytheta*"`, `"dijkstra"`.
- `simulation_use_smooth`: true/false; varsa yumuşatılmış yolu kullanır.
- `simulation_playback_speed`: Oynatma hız çarpanı.
- `simulation_speed_override`: Simülasyonda hız override’ı (m/s).
- `simulation_agent`: `"uav"` veya `"point"`.
- `simulation_uav_scale`: UAV modeli ölçeği (m) (öneri: ~200).

Engeller
- `obstacles`: Dikey silindir listesi. Her eleman: `[ox, oy, oz0, radius, height]` (metre).

CLI Override Haritası (seçmece)

- `--params`: JSON yolunu seçer.
- `--num_samples`, `--k`, `--rmin`, `--speed`, `--max_pitch_deg`, `--max_roll_deg`, `--max_yaw_deg`.
- `--start x y z`, `--goal x y z`, `--start_yaw_deg`, `--seed`.
- `--global_algorithm`, `--optimization_algorithm`, `--curve_smoothing`.
- Eğri parametreleri: `--curve_num_pts`, `--b_spline_degree`, `--bezier_tension`, `--dubins_arc_samples`, `--euler_window`, `--euler_samples_per_corner`.
- Görselleştirme: `--visualization_mode`, `--simulation_dt`, `--simulation_algorithm`, `--simulation_use_smooth`, `--simulation_playback_speed`, `--simulation_speed_override`, `--simulation_agent`, `--simulation_uav_scale`.

Notlar ve İpuçları

- PRM’de `prm-biased` gibi eski isimler otomatik olarak `prm` moduna eşlenir.
- Grid modu basit 6‑komşu komşuluk kullanır; engel/voxel kesişimi basit tutulmuştur.
- Büyük `num_samples` ve yüksek `k` maliyetlidir; önce küçük değerlerle deneyip artırın.
- B‑Spline için SciPy gerekir; yoksa otomatik lineer geri dönüş yapılır.

Lisans

Bu depoda lisans dosyası bulunmuyorsa lütfen kullanım koşulları için depo sahibine danışın.

