# Path Planning UAV – Geliştirici Dokümantasyonu (sim/ hariç)
Bu belge, depo kökünde yer alan kodların ne yaptığını ve başlıca sınıf/fonksiyonların rolünü anlatır. `sim/` altı kapsam dışıdır.

## Üst Düzey Scriptler
### plan_static.py
- PRM grafı kurar, D\* Lite / Theta\* global rota üretir, B-spline yumuşatma yapar, SFC (güven koridoru) ve formasyon çıktılarını (leader/follower) oluşturur, WPL/PNG/JSON/YAML dosyalarını yazar, `log.txt`’ye özet basar.
- Ana fonksiyon akışı:
  - `_load_obstacles_with_hazards`: Konfig’deki engelleri ve KML/geojson/poly hazard’ları okur, önbelleği kullanır.
  - `_bounds_from_config` / `_bounds_from_scene`: Harita sınırı çıkarımı.
  - `build_prm` çağrısı (graphs/prm) ile örnekleme ve kenar kurma.
  - `_run_single`: Seçilen algoritma için arama (`dstar_lite_search` veya `theta_star_search`), B-spline yumuşatma, formasyon üretimi, WPL/PNG/JSON/YAML yazımı.
  - `_write_yaml_waypoints`, `write_qgc_wpl` (io/missionplanner) ile ENU->GPS dönüşü.
  - `derive_kinematic_limits` (utils) ile kinematik türetme ve log satırları.
  - `main()`: `--params` ve opsiyonel `--algo` okur; konfigdeki veya CLI’daki algoritmaya göre tek/çift koşu yapar; tüm çıktıları üretir.
- Önemli değişkenler: `num_samples`, `k`, `r_min`, `speed`, `max_*_deg`, `sampling_mode`, `obstacle_bias_ratio`, `obstacle_sigma_scale`, `waypoint_axis_spacing`, `enable_sfc`, `formation` bloğu, `origin_lat/lon/alt`.
- Formasyon modları: `follower_mode` = `body` (rota tangentine göre kaydırma), `enu` (sabit ENU ofseti) veya `reformation` (engel çevresinde lider rotasına girip `formation_rejoin_clearance_m` kadar sonra eski lateral ofsete döner). `formation_change_enabled`, `formation_switch_lookahead_m`, `formation_switch_blend_m`, `formation_corridor_margin_*`, `inner_widen_m` parametreleri davranışı etkiler.
- GIF çıktıları: `outputs.export_gif` / `outputs.formation_gif` bayrakları ile kontrol edilir. `_save_formation_gif` Pillow ile Agg frame yakalayıp kaydeder; Pillow eksik/hatalıysa adım atlanır ve konsola bilgi düşer, diğer PNG/WPL/JSON çıktıları etkilenmez.

### simulate_dynamic_escape.py
- Dinamik engel karşısında lokal kaçış ve recovery simülasyonu yapar; tek veya çoklu algoritma modunda PNG/JSON/WPL/GIF/log üretir, `log.txt` kıyas bölümünü günceller.
- Ana yapılar:
  - `_load_json/_load_path`: Statik parametreler ve global yol yükleyiciler.
  - `_load_static_obstacles`: Statik engel/hazard birleştirici (hazard önbelleği dahil).
  - `_build_obstacle_boxes` / `_draw_obstacles`: 3B çizim yardımcıları.
  - `_run_simulation`: Adım adım pipeline sürümü; `IntegratedUAVNavigationPipeline` ile lokal/yedek mod.
  - `_plot_escape`, `_plot_escape_with_top_view`, `animate_dynamic_simulation` (visualize) üzerinden çıktı görselleri.
  - `_write_step_log`, `_update_summary_log`: `dynamic_escape_log.txt` ve `log.txt` güncellemeleri.
  - `main()`: Argümanlar (`--static-params`, `--global-path`, `--config`, `--png-out`, `--anim-out`, `--extra-view`, `--dt`, `--steps`, `--speed`, `--log-out`, `--path-out`, `--waypoint-out`, `--wingspan-m`). JSON’daki `local_avoidance.algorithm` değeri `ctga/ctgav2/ssadwa/capf/apf_sa/swarm_apf/qvo/manka/hybrid/both/all` modlarını belirler.

### report_local_algorithms.py
- Lokal algoritmaların çalışma raporlarını derlemek için yardımcı script (karşılaştırma tabloları/grafikler üretmek için istatistik toplar).

### README.md
- Kullanım rehberi; global/lokal/formasyon akışları, komutlar, çıktıların anlamı, ENU vs GPS ayrımı, lisans.

### d.md
- Kısa not dosyası (kullanım dışı/boş içerik olabilir).

### requirements.txt
- Python bağımlılık listesi (matplotlib, numpy vb.).

### examples/*
- `static_params.json`: Global planlama, PRM, kinematik, SFC, formasyon, hazard/engeller. Hem yeni bloklar hem eski anahtarlar mevcut.
- `recovery_config.json`: Lokal kaçış ve dinamik engel ayarları; pipeline hız/radius, algoritma seçimi ve tüm lokal planner parametre blokları, dinamik engel hareket modeli.
- `hybrid_ctga_apf_config.json`: Hibrit CTGA+APF profil eşikleri ve kazançları.

## path_planner Paketi
### graphs/prm.py
- PRM grafı kurma ve örnekleme.
- Fonksiyonlar:
  - `sample_free`: Rastgele serbest örnekleme.
  - `sample_free_obstacle_biased`: Engel merkezli Gauss bias’lı örnekleme (`obstacle_bias_ratio`, `sigma_scale`).
  - `build_prm`: K-en yakın komşu ile çakışma kontrolü yapıp graf adjacency kurar.
  - `segment_in_obstacle`: Kenarın engelle kesişimini test eder.

### global_paths/dstar_lite.py
- D\* Lite arama algoritması.
- Sınıflar/fonksiyonlar:
  - `_PriorityQueue`: Öncelik sırası için yardımcı.
  - `dstar_lite_search(start, goal, samples, graph, r_min, speed)`: Rota bulur, `stats` (genişletilen düğüm, süre) döner; dönüş yarıçapı kısıtı uygular.

### global_paths/theta_star.py
- Theta\* (açık görüş hattı kullanan A*) araması.
- `theta_star_search(start, goal, samples, graph, r_min, speed)`: Yol ve istatistik döndürür; görüş hattı kontrolü ve kinematik yumuşak kısıt içerir.

### curves/b_spline.py
- B-spline ile yol yumuşatma ve yeniden örnekleme.
- `bspline_smooth(path, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg)`: Minimum dönüş yarıçapı ve açı limitlerini zorlayan pürüzsüz yol döndürür; hız/roll tabanlı yeniden numuneleme uygular.

### utils.py
- Geometri, kinematik ve kontrol yardımcıları.
- Öne çıkan fonksiyonlar:
  - `angle_diff`, `wrap_angle`: Açı normalizasyonu.
  - `circle_radius_from_chord`, `roll_from_turning_radius`: Yol eğrisi/roll ilişkisi.
  - Stall/kinematik: `stall_speed`, `stall_speed_banked`, `min_turn_radius_from_roll`, `max_turn_rate_from_roll`.
  - `derive_aircraft_params`: Kanat alanı/aspect ratio/CL_max ve ağırlık ilişkilerinden eksik aero parametreleri türetir.
  - `derive_kinematic_limits`: r_min ve hızın roll ile uyumlu efektif değerlerini hesaplar; `turn_rate_max` döndürür.
  - `validate_graph`: Graf simetri/çarpışma denetimi.
  - `validate_path`, `path_length`: Yol kontrol ve metrikleri.
  - `bbox_from_cylinder`: Silindir için kutu sınırı üretir.

### visualize.py
- Matplotlib ile 3B sahne çizimi ve animasyonlar.
- Fonksiyonlar:
  - `plot_3d_scene(...)`: PRM örnekleri, engeller, global yol(lar) ve lokal planner noktalarını çizer; PNG üretiminde kullanılır.
  - `animate_simulation(...)`: PRM/global yol animasyonu; FFmpeg kontrolü (_ffmpeg_available).
  - `animate_dynamic_simulation(...)`: Dinamik kaçış animasyonu; uçak modelini, engel hareketini, durum renklerini çizer.
  - Yardımcılar: `_draw_polygon_prism`, `_draw_cylinder`, `_draw_box`, `_resample_path_by_speed`, `_media_slug`.

### io/missionplanner.py
- ENU yolunu Mission Planner / QGroundControl WPL formatına çevirir.
- `path_to_geo_points(path, origin_lat, origin_lon, origin_alt)`: ENU→GPS dönüşümü.
- `write_qgc_wpl(geo_points, out_path, start_yaw_deg=None)`: WPL dosyası yazar.

### integration_example.py
- `IntegratedUAVNavigationPipeline`: Global yolu takip eder, lokal kaçış ve recovery mantığını birleştirir.
  - Yapıcı: `global_path`, `config_file`, `config_overrides`, `corridor_half_width_m`.
  - Özellikler: `local_algo`, `hybrid_profile`, `dynamic_cfg`, `detection_range`, `safety_radius`, `tcpa_horizon`, `turn_radius_min`, `recovery_planner` (L1), `local_guidance` (L1), dinamik engel durumu.
  - Metotlar:
    - `plan_step(dt)`: Algılama, lokal yönlendirme ve recovery durum makinesini ilerletir.
    - `get_pipeline_status()`: Anlık durum/ölçümler.
    - `_parse_dynamic_obstacle`: Dinamik engel hareket parametrelerini çözer.
    - `_advance_index_by_distance`, `_infer_rejoin_index`, `_rejoin_target`: Global rota yeniden katılım hesapları.
    - `_update_dynamic_position`: Hareketli engel durumu.
    - `_circular_position/_velocity`: Dairesel hareket çözümleri.
    - `_avoid_local` (algoritma seçimi), `_recover_to_global` (L1 dönüş), `_state_machine_step`.

### local_planner altı
- Her dosya ilgili lokal kaçış algoritmasını uygular; `IntegratedUAVNavigationPipeline` tarafından çağrılır.
  - **ctga.py** – `CTGAPlanner`: Çarpışma türevli geometrik kaçınma; `plan_step(ego_pos, ego_vel, obstacle)` karar komutu döndürür.
  - **ctga_apf.py** – `CTGAAPFPlanner`: CTGA + potansiyel alan hibridi; `CTGAAPFCommand` yönlendirme çıktılarını taşır.
  - **capf.py** – `CAPFPlanner`: Cauchy potansiyel alan; `CAPFCommand` (heading/yaw, hız, tırmanma) döndürür.
  - **apf_sa.py** – `APFSAPlanner`: Simulated annealing’li potansiyel alan; `_Obstacle` engel modelini kullanır.
  - **swarm_apf.py** – `SwarmAPFPlanner`: Sürü tabanlı potansiyel alan; `RepulsiveObject` engel temsili.
  - **ssadwa.py** – `SSADWAPlanner`: Stochastic sampling + Dynamic Window Approach; `_TrajectorySample` örnek yörüngeleri tutar.
  - **qvo.py** – `QuaternionVOPlanner`: Quaternion tabanlı 3B çarpışma öngörüsü; `QVOCommand` sonuç container.
  - **manka.py** – `MANKAPlanner`: Hibrit öngörülü APF; `MankaCommand` ve `_Candidate` aday çözümler.
  - **tpa.py** – `TPAPlanner`: Basit takip/kaçınma politikası (örnek/şablon).

### back_to_global altı
- Recovery ve yol takibi.
  - **l1_controller.py** – L1 kılavuz: `L1NavigationController` (ivme vektörü üretir), `L1RecoveryPlanner` (global rotaya dönüş), `L1Command` çıktı container.
  - **ppf_recovery.py** – Parça parça polinomlu recovery: `PiecewisePPFSegment`, `PPFRecoveryPlanner`.
  - **hierarchical_planner.py** – `HierarchicalRecoveryPlanner`: Çok katmanlı (ör. PPF + L1) kombinasyon.

### no_fly_zones altı
- **missionplanner_hazards.py**: Mission Planner hazard kaynaklarını okur/önbelleğe alır.
- **geometry.py**: Poligon engel yardımcıları (`is_polygon_obstacle`, `polygon_vertices`, `polygon_z_range`, `obstacle_bounds`).

### mavlink_bridge.py
- `MavlinkBridge`: MAVLink mesajlarını okuyup/yorumlamak için basit köprü (örn. dış sistem entegrasyonu; plan_static/simulate_dynamic_escape’te doğrudan kullanılmaz).

### run_guided_pipeline.py
- Komut satırından yönlendirme: Global yolu okuyup `IntegratedUAVNavigationPipeline` ile adım adım simülasyon/pilotaj yapılmasını gösterir; log/WPL üretimini destekler.

### __init__.py dosyaları
- Paket tanımlayıcıları; genellikle içerik ihracı yapmaz.

## Çıktı ve Log Dosyaları
- `global_output/*`: Global plan çıktıları (ENU JSON/NPY, GPS WPL, YAML, PNG).
- `local_output/*`: Lokal kaçış çıktıları (PNG/GIF, ENU JSON, GPS WPL, step log).
- `log.txt`: plan_static ve simulate_dynamic_escape tarafından güncellenen birleşik özet (graf istatistikleri + lokal algoritma kıyasları).

## Lisans
- `LICENSE`: Apache 2.0; kullanmadan önce lisans şartlarını dikkate alın.
