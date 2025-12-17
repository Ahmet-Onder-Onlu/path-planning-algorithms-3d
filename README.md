# Path Planning UAV – Tek Dokümantasyon

Bu döküman, depodaki tüm planlama bileşenlerini tek noktada toplar. Global rota üretiminden dinamik kaçışa, json konfigürasyon dosyalarından çalıştırma adımlarına kadar her şeyi bu dosyada bulabilirsiniz.
> **Not:** CAPF, DWA, PPF ve L1 algoritmaları temizlenmiştir; aşağıdaki açıklamalar yeni algoritmalar yazılana kadar mimari düzeyde kalacaktır.


## 1. Algoritma Başlıkları

### 1.1 Global Planlayıcılar
- **PRM tabanlı grafik + D\* Lite**: `plan_static.py` içinde `--algo dstar` veya `global_algorithm: "dstar"` ile çalışır. Engel ağırlıklı örnekleme (`sampling_mode: "gaussian"`, `obstacle_bias_ratio`) statik sahneyi doldurur.
- **Theta\***: `--algo theta` ya da `global_algorithm: "theta"` ile satır-of-sight kısıtlı ama daha kısa yollar üretir.
- **both** modu: Aynı koşullarda iki algoritma da çalıştırılır, sonuçlar `global_output/global_karsilastirma.png` grafiğinde karşılaştırılır.

### 1.2 Lokal Kaçış (CAPF / DWA)
- **CAPF (Charged Artificial Potential Field)**: `examples/recovery_config.json` içindeki `local_avoidance.algorithm = "apf"` ayarını kullanır. Dinamik engel algılanınca çekici/itici kuvvetlerle güvenli sapma üretir.
- **Adaptive DWA**: Alternatif olarak `local_avoidance.algorithm = "adaptive_dwa"` seçilerek hız/pitch/yaw örnekleriyle kuadratik optimizasyon yapılır.
- **Tek tuşla seçim**: `local_avoidance.algorithm` anahtarını `"apf"` veya `"dwa"` olarak değiştirmeniz yeterlidir. `available_algorithms` listesi geçerli seçenekleri hatırlatır.
- **Karşılaştırma modu**: `local_avoidance.algorithm = "both"` ayarı `simulate_dynamic_escape.py` içinde APF ve DWA kaçışlarını art arda çalıştırır, çıktı dosyalarına `_apf` / `_dwa` ekler ve `log.txt` dosyasına lokal karşılaştırma tablosu yazar.
- **APF parametreleri** (`local_avoidance.apf`):
  - `k_att`: Hedefe çekici kuvvetin kazancı. Büyük değer hızlı toparlama, çok yüksek değer ise salınım yapabilir.
  - `k_rep`: Engellerden itici kuvvet. Artırmak daha agresif kaçış, fakat gereksiz manevralar doğurabilir.
  - `influence_radius`: Engellerin kaç metre uzaktan itici alan oluşturduğunu belirler.
- **DWA parametreleri** (`local_avoidance.dwa`):
  - `max_yaw_rate_deg` / `max_pitch_rate_deg`: Aranacak maksimum dönüş hızları (deg/s).
  - `base_dt`, `min_dt`, `max_dt`: Simülasyon adım süreleri (s); daha küçük değerler hassasiyet sağlar.
  - `prediction_horizon`: Kaç saniyelik ileri simülasyon yapılacağı.
  - `speed_samples`, `yaw_samples`, `pitch_samples`: Hız ve açı örnek sayıları; arttıkça daha iyi çözüm ama daha fazla hesaplama.
  - `density_radius`: Dinamik zaman adımı için çevrede kaç engel sayılacağını belirler (m).
  - `clearance_norm_m`: Mesafe skorunun 1.0 olacağı güvenli açıklık (m).
  - `heading_weight`, `clearance_weight`, `velocity_weight`: Line-of-sight tabanlı skor fonksiyonundaki üç katsayı. Toplamları göreli önemi belirler.

### 1.3 Back-To-Global (Hierarchical L1 + PPF)
- **L1 Navigation Controller**: `recovery_behavior.priority = "L1"` ile aktif. Lokal kaçıştan sonra global yola pürüzsüz dönüş sağlar.
- **PPF (Piecewise Potential Field)**: `fallback = "PPF"` olarak tanımlıdır; dar alanlarda L1’i destekler.
- Konfigürasyon dosyası: `examples/recovery_config.json`
  - `l1_parameters`: `l1_distance`, `l1_period`, `cruise_speed` vb.
  - `ppf_parameters`: `influence_distance`, `k_global`, `k_local`.

### 1.4 Curve Smoothing & Waypoints
- `plan_static.py` çıktıları ham poligon ve B-spline eğrilerini aynı figürde çizer.
- `curve_smoothing` parametresi `b_spline`, `bezier`, `dubins` veya `euler_spiral` olarak ayarlanabilir.
- Waypoint üretimi `path_planner/io/missionplanner.py` sayesinde `global_output/*.waypoints` dosyalarına yapılır (QGroundControl WPL formatı).

### 1.5 Statik & Dinamik Parametre JSON’ları
- **`examples/static_params.json`**
  - `num_samples`, `k`, `r_min`, `speed`: PRM ve uçuş limitleri.
  - `start`, `goal`, `map_bounds`: ENU koordinatlarında görev alanı.
  - `obstacles`: `[x, y, z0, radius, height]` silindirleri veya `[xmin, ymin, zmin, xmax, ymax, zmax]` kutuları.
  - `hazard_fetch`: Mission Planner’dan gelen poligonları `global_output/hazards_cache.json` içerisine önbellekler.
  - `dynamic_mode`, `dynamic_obstacles`: İsterseniz planlama sırasında zamanlanmış engel enjektesi.
- `wing_span_m` (veya `kanat_acikligi_m`) + `enable_sfc`: Güven koridoru genişliği; `enable_sfc=false` ile koridor çizimi tamamen kapatılabilir.
- **`examples/recovery_config.json`**
  - `dynamic.detection_range_m`: Sensör menzili (örn. 2000 m).
  - `dynamic.obstacle`: Dinamik silindirin merkez, yarıçap, yükseklik, hız bilgisi. Yeni `motion` alanı sayesinde aynı engel `{"type": "circular", "radius_m": 600, "angular_speed_dps": 5, "center_enu": [...], "phase_deg": 0}` biçiminde çembersel bir rotada döndürülebilir; değerler JSON üzerinden güncellenebilir.
  - `local_avoidance`, `ppf_parameters`, `l1_parameters`: Lokal kaçış ve geri dönüş ayarları.

### 1.6 Güven Koridoru (Safe Flight Corridor - SFC) Özeti
SFC yaklaşımı, karmaşık engelli alanlarda yolu “lineer duvarlarla” çevreleyerek İHA’nın konveks bir tünel içinde kalmasını sağlar. Süreç üç adıma ayrılır:
1. **İskelet yol (Modified Sparse A\*)**: Dönüş yarıçapı kısıtlı bir waypoint listesi elde edilir.
2. **Duvar örme (Separating Hyperplane)**: Her waypoint ile her engel arasındaki en yakın nokta hesaplanır, normal vektörler çıkarılır ve her biri bir yarım-düzlem (n·x ≤ d) oluşturur.
3. **Konveks odacıklar**: Oluşan yarım-düzlemlerin kesişimi, Sequential Convex Programming gibi optimizasyonlar için kullanılabilen konveks poliedronları verir.

Pseudo kod:
```
path = Modified_Sparse_A_Star(...)
for waypoint in path:
    planes = []
    for obs in obstacles:
        p_obs = closest_point(obs, waypoint)
        normal = normalize(waypoint - p_obs)
        plane = (normal, dot(normal, p_obs))
        planes.append(plane)
    SFC_cells.append(planes)
```
`plan_static.py` içindeki SFC çizimi `wing_span_m` parametresinden türetilen koridor genişliği ile üç paralel çizgi (gövde + sağ/sol kanat) olarak görselleştirilir; `enable_sfc` ile tamamen devre dışı bırakılabilir.

## 2. Proje İşleyişi
1. **Global Planlama**: `plan_static.py` PRM grafiği kurar, statik/dış poligon engellerini çizer, D\* Lite ve/veya Theta\* ile global yol üretir. Sonuçlar:
   - `global_output/dstarlite_path.json` (ve `theta_path.json`),
   - `global_output/global_karsilastirma.png`,
   - `global_output/*_qgc.waypoints`.
2. **Dinamik Kaçış Simülasyonu**: `simulate_dynamic_escape.py`
   - Global yolu yükler.
   - `static_params.json` + `hazards_cache` + `recovery_config.json` verileriyle sahneyi oluşturur.
   - Dinamik engeli JSON'daki `motion` alanına göre (ör. belirlediğiniz yarıçap ve hızda çembersel) hareket ettirir, sensör menziline girdiğinde aktif eder.
   - İHA, göreli hız ve konum vektörlerinden beklenen çarpışma noktasını çıkarır ve CTGA kaçış yolunu bu noktadan uzaklaşacak şekilde üretir; ardından geri dönüşe bağlanır.
   - Çıktılar: `local_output/dynamic_escape.png`, `dynamic_escape_log.txt`, `dynamic_escape_path.json`, `dynamic_escape_qgc.waypoints`.
   - `--anim-out local_output/dynamic_escape.gif` benzeri bir argüman verirseniz, 12 m kanat açıklığına sahip İHA ikonu ve dönen dinamik engel ile üstten görünüşlü bir GIF animasyonu da oluşturulur.
3. **Mission Planner / ArduPilot**:
   - Oluşan `.waypoints` dosyası Mission Planner’a yüklenir.
   - ArduPilot SITL ya da gerçek araç bağlanır; telemetri akışı başlar.
   - Mission Planner, hem global rota hem de yeni yazılacak lokal kaçış izlerini göstermeye devam eder; `recovery_config.json` içindeki değerler yer tutucu kontroller tarafından okunur.

## 3. How To Run

```bash
# 1) Global rotayı oluştur
python plan_static.py --params examples/static_params.json --algo dstar

# Alternatif: --algo theta veya --algo both

# 2) Dinamik engelden kaçış simülasyonu
python simulate_dynamic_escape.py --anim-out local_output/dynamic_escape.gif

# Lokal algoritmalarin toplu testi icin:
#   examples/recovery_config.json -> local_avoidance.algorithm = "all"
# Bu mod tum lokal algoritmalari calistirir, `log.txt` icine tablo yazar ve
# `local_output/local_karsilastirma.png` uretir.

# Çıktılar local_output/ klasörüne düşer:
#   - dynamic_escape.png
#   - dynamic_escape_log.txt
#   - dynamic_escape_path.json
#   - dynamic_escape_qgc.waypoints
```

3. **Mission Planner + ArduPilot**
   1. `dynamic_escape_qgc.waypoints` dosyasını Mission Planner → *Flight Plan* → *Load WP* ile içe aktarın.
   2. ArduPilot (SITL veya gerçek uçuş kontrolcüsü) başlatılır, Mission Planner ile bağlantı sağlanır (örn. `tcp:127.0.0.1:5760`).
   3. Telemetri akarken Mission Planner haritasında global rota + lokal kaçış + geri dönüşü takip edin.
   4. İsterseniz `simulate_dynamic_escape.py` çıktısındaki log/PNG dosyalarıyla uçuş sonrası analiz yapın.

Bu README haricindeki tüm `.md` dosyaları kaldırıldı; dokümantasyonun tek kaynağı burasıdır. Gelecekte yeni bölümler eklemek isterseniz bu dosyayı güncellemeniz yeterlidir.
