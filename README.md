# Path Planning UAV — Global, Lokal ve Lider/Takipçi

Bu depo; PRM tabanlı graf kurulumundan D\* Lite/Theta\* global planlamaya, B-spline yumuşatmaya, güven koridoru üretimine, dinamik engel kaçışına ve lider-takipçi formasyon rotalarına kadar tüm akışı tek yerde toplar.

## Mimari Akış (Özet)
- **Graf kurulumu:** `plan_static.py` içinde PRM; gauss/engel bias’lı örnekleme (`sampling_mode`, `obstacle_bias_ratio`, `obstacle_sigma_scale`), hazard KML/geojson çekme ve `k`-en yakın komşu kenarları.
- **Global rota:** D\* Lite veya Theta\* (`--algo dstar|theta|both`), engel kesişimi kontrolü ve kinematik kısıtlar (`r_min`, `max_roll_deg`, `max_pitch_deg`, `max_yaw_deg`, `speed`).
- **Yumuşatma:** B-spline (`bspline_smooth`) ile dönme yarıçapı, pitch/roll/yaw limitleri ve eksen aralığına göre yeniden örnekleme (`waypoint_axis_spacing`).
- **Güven koridoru (SFC):** Kanat açıklığı (`wing_span_m`/`kanat_acikligi_m`) ve `enable_sfc` ile merkez/sol/sağ şerit çizimi; hazard ve engel poligonlarıyla birlikte PNG çıktısı.
- **Lider/Takipçi formasyonu:** Referans yola gövde ekseninde veya ENU sabit ofsetle lider ve takipçi izleri, çarpışma kontrolü ve ayrı WPL/JSON çıktıları.
- **Lokal kaçış + recovery:** `simulate_dynamic_escape.py` içinde CTGA/CTGAv2 varsayılan; SSADWA, CAPF, QVO, APF-SA, Swarm-APF, MANKA seçenekleri; L1 tabanlı geri dönüş ve güven koridoru takibi.
- **Simülasyon/rapor:** PNG/GIF gürünümü, QGC waypoint dosyaları, JSON patikalar, `log.txt` içinde hem global hem lokal karşılaştırma tabloları.

## Temel Betikler ve Konfigürasyonlar
- `plan_static.py`: PRM grafı, global rota, yumuşatma, SFC çizimi, lider-takipçi yollarının üretimi ve WPL/PNG/JSON çıktıları.
- `simulate_dynamic_escape.py`: Dinamik engel hareketiyle çevrimdışı lokal kaçış/recovery simülasyonu; çoklu algoritma kıyaslaması ve animasyon.
- `examples/static_params.json`: Global planlama, formasyon, SFC, hazard kaynakları, kinematik limitler.
- `examples/recovery_config.json`: Lokal kaçış ayarları (CTGA/CTGAv2, SSADWA, CAPF, QVO, APF-SA, Swarm-APF, MANKA), hibrit profil, dinamik engel hareket modeli, hız/yarıçap parametreleri.

## Parametreler ve Kısıtlar
- **Global başlangıç/bitiş:** `start`, `goal`, `start_yaw_deg`; `map_bounds` ile çalışma kutusu.
- **Engeller ve hazard’lar:** Silindir/kutu/poligon; `hazard_fetch` ile KML/geojson çekilip `global_output/hazards_cache.json`’a yazılır.
- **Kinematik:** `r_min`, `speed`, `max_roll_deg`, `max_pitch_deg`, `max_yaw_deg`; türetilen `r_min_eff`, `turn_rate_max` grafik alt bilgilerine ve log’a eklenir.
- **Güven koridoru:** `wing_span_m` veya `kanat_acikligi_m`, `enable_sfc`; grafiklerde merkez/kanat çizgileri ve koridor genişliği gösterilir.
- **Formasyon (leader/follower):** `formation` bloğu ile gövde ekseni ofsetleri veya ENU sabit ofseti; engeller güvenlik marjlarıyla (`formation_corridor_margin_m`, `formation_corridor_margin_z`) şişirilir.
- **Lokal kaçış:** `local_avoidance.algorithm` = `ctga` (varsayılan), `ctgav2`, `ssadwa`, `capf`, `qvo`, `apf_sa`, `swarm_apf`, `manka`, `hybrid`; `both` dört algoritmayı (CTGA, SSADWA, CAPF, QVO), `all/hepsi` tümünü dener.
- **Dinamik engel:** `dynamic.enabled`, `detection_range_m`, `safety_radius_m`, `tcpa_horizon_s` ve `obstacle.motion` (örn. `type: circular`, `radius_m`, `angular_speed_dps`, `phase_deg`, `vertical_rate_mps`).

## Global Planlama ve Çıktılar
- Rotalar ve grafikler `global_output/` altında üretilir:
  - `*_path.json` / `*_path.npy`: ENU waypoint dizileri (ham + yumuşatılmış).
  - `*_qgc.waypoints`: Mission Planner/QGC formatında global rota.
  - `*_leader_qgc.waypoints` ve `*_follower_qgc.waypoints`: Lider ve takipçi görev dosyaları.
  - `*_formation.json`: Ofset modu, parametreler ve olası uyarılar.
  - `global_karsilastirma.png` + `_top.png`: D\* Lite vs Theta\*, SFC, lider/takipçi ve engellerle perspektif/üstten görünüm.
  - `*_global.png` + `_global_top.png`: Her algoritma için tekil grafik.
- Yumuşatma ve yeniden örnekleme:
  - B-spline (`bspline_smooth`) kinematik limitleri zorlar.
  - `waypoint_axis_spacing` tanımlıysa eksen bazlı yeniden örnekleme ile homojen WPL aralığı üretir.

## Lider/Takipçi (Sürü) Mantığı
- Gövde ofset modu (`follower_mode: "body"`): Rota yönüne göre arkaya ve yanlara kaydırılmış lider/takipçi yolları.
- ENU ofset modu (`follower_mode: "enu"`): Sabit `[dx, dy, dz]` kaydırma (`follower_offset_enu`).
- Parametreler: `leader_back_m`, `leader_vertical_m`, `follower_trail_m`, `follower_lateral_m`, `follower_vertical_m`, `formation_corridor_margin_m`, `formation_corridor_margin_z`.
- Çıktılar: Lider/takipçi WPL + NPY/JSON; uyarılar (`collides` vb.) terminalde ve `*_formation.json` içinde listelenir.

## Lokal Kaçış ve Simülasyon Ortamı
- Akış: Global rota yüklenir → dinamik engel hareketi (örn. dairesel) → algı sahasına girince CTGA/CTGAv2/SSADWA/CAPF/QVO/APF-SA/Swarm-APF/MANKA kaçışı → L1 tabanlı recovery ile global rotaya dönüş.
- Çıktılar (`local_output/`):
  - `dynamic_escape.png` (+`_top.png` opsiyonel) ve `dynamic_escape.gif` (kanat görselli animasyon).
  - `dynamic_escape_path.json`, `dynamic_escape_qgc.waypoints`, `dynamic_escape_log.txt`.
  - Çoklu algoritma seçildiğinde `local_karsilastirma.png` ve `log.txt` içinde “Lokal Algoritma Karşılaştırması”.
- Güven koridoru takibi: `corridor_half_width_m` otomatik olarak `static_params` içindeki kanat açıklığından türetilir; `simulate_dynamic_escape.py` parametresiyle override edilebilir.

## Adım Adım Çalıştırma
1. **Global rota (D\* Lite)**  
   `python plan_static.py --params examples/static_params.json --algo dstar`

2. **Global karşılaştırma + güven koridoru + lider/takipçi çıktıları**  
   `python plan_static.py --params examples/static_params.json --algo both`  
   - SFC çizimi `enable_sfc:true` ile aktiftir.  
   - Lider/takipçi WPL ve `*_formation.json` bu komutta üretilir.

3. **Tek algoritma (Theta\*) çalıştırmak isterseniz**  
   `python plan_static.py --params examples/static_params.json --algo theta`

4. **Lokal kaçış simülasyonu (varsayılan CTGAv2 + recovery)**  
   `python simulate_dynamic_escape.py --static-params examples/static_params.json --global-path global_output/dstarlite_path.json --config examples/recovery_config.json --png-out local_output/dynamic_escape.png --anim-out local_output/dynamic_escape.gif --extra-view top`

5. **Lokal algoritma karşılaştırması (CTGA, SSADWA, CAPF, QVO)**  
   - `examples/recovery_config.json` içinde `local_avoidance.algorithm` değerini `"both"` (kısa kıyas) veya `"all"`/`"hepsi"` (tüm algoritmalar) yapın.  
   - Ardından adım 4’teki komutu çalıştırın. Sonuçlar `local_karsilastirma.png` ve `log.txt`’ye yazılır.

6. **Sadece lider/takipçi waypoint üretmek**  
   `python plan_static.py --params examples/static_params.json --algo dstar`  
   - `global_output/dstarlite_leader_qgc.waypoints` ve `dstarlite_follower_qgc.waypoints` dosyalarını Mission Planner/QGC’ye yükleyebilirsiniz.

7. **Görev dosyalarını Mission Planner’a alma**  
   - `*_qgc.waypoints`, `*_leader_qgc.waypoints`, `*_follower_qgc.waypoints` dosyalarını `Flight Plan -> Load WP` ile açın.

> Not: Tüm komutlar depo kökünde (`c:\\Users\\PC_6585\\Desktop\\path_planning_uav`) çalıştırılmalıdır; çıktı klasörleri otomatik oluşur.
