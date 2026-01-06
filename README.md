# Path Planning UAV – Uçtan Uca Teknik Rehber
PRM tabanlı graf kurulumu, D\* Lite / Theta\* global planlama, B-spline yumuşatma, güven koridoru (SFC), lider/takipçi üretimi ve dinamik engelden lokal kaçış (tek veya çoklu algoritma kıyası) tek depoda toplanır. Aşağıdaki adımlar, yalnızca JSON’ları düzenleyip komutu çalıştırarak doğru çıktıları almanızı sağlar.

## 0) Kurulum
- python -m venv .uav -> .uav/Scripts/activate (ve oluşturulması işlemi)
- Python 3.10+ önerilir. Bağımlılıklar: `pip install -r requirements.txt`
- Komutları depo kökünde (`c:\Users\PC_6585\Desktop\path_planning_uav`) çalıştırın. Çıktı klasörleri yoksa otomatik açılır.

## 1) Global Planlama (examples/static_params.json)
Bu dosya hem senaryoyu hem de global algoritmayı seçer. Adımları takip edin:

- **Görev ve çalışma kutusu (`mission`)**
  - `start` / `goal`: ENU [x, y, z] metre.
  - `start_yaw_deg`: Başlangıç yaw.
  - `map_bounds`: Çalışma hacmi [[xmin,xmax],[ymin,ymax],[zmin,zmax]].
  - `origin_lat/lon/alt`: QGC/Mission Planner WPL üretimi için zorunlu GPS referansı.
- **Algoritma seçimi ve PRM**
  - `global_planner.algorithm`: `dstar`, `theta` veya `both`. *Komutta `--algo` verilmezse burası kullanılır.*
  - `prm.num_samples`: PRM örnek sayısı.
  - `prm.k`: En yakın komşu sayısı.
  - `prm.sampling_mode`: `gaussian` (bias’lı) veya `uniform`.
  - `prm.obstacle_bias_ratio`, `prm.obstacle_sigma_scale`: Engel çevresine örnek yoğunluğu ve Gauss yayılımı.
- **Kinematik ve yumuşatma**
  - `kinematic_limits.{r_min,speed,max_pitch_deg,max_roll_deg,max_yaw_deg}`: Minimum dönüş yarıçapı ve limitler; etkin sınırlar `log.txt`’ye yazılır.
  - `waypoint_axis_spacing`: ENU eksenlerinde yeniden örnekleme aralığı (m); WPL aralığını düzenler.
- **Güven koridoru ve lider/takipçi**
  - `safety_corridor.enable_sfc`: SFC çizimini aç/kapat.
  - `safety_corridor.wing_span_m/kanat_acikligi_m`: Koridor yarı genişliği = kanat/2.
  - `formation.*`: Lider/takipçi ofsetleri. Formasyon istemiyorsanız `formation_change_enabled=false` ve ofsetleri (trail/lateral/vertical) 0 yapın.
- **Cikti/animasyon anahtarlari**
  - `outputs.export_gif`, `outputs.formation_gif`: Formasyon GIF kaydini ac/kapat. `false` ise PNG/WPL/JSON ciktilar devam eder, GIF olusturma atlanir; Pillow yuklu degilse konsola bilgi basilir.
- **Engeller ve hazard kaynakları**
  - `obstacles`: Silindir veya kutu (örn. `[x,y,z0,r,h]`).
  - `hazards.fetch`: KML/geojson/poly kaynakları, önbellek dosyası (`global_output/hazards_cache.json`) ve yükseklik sınırları.
- **Uyumluluk anahtarları**
  - `global_algorithm`, `r_min`, `speed`, `enable_sfc`, `start/goal` vb. eski düz anahtarlar korunur. Komutta `--algo` verilirse bu değerler override edilir.

### Global yol planlama terminal komutları
- JSON’daki algoritmayı kullanarak çalıştır:  
  `python plan_static.py --params examples/static_params.json`
- Komut satırından override (örn. sadece Theta\*):  
  `python plan_static.py --params examples/static_params.json --algo theta`
- JSON’da `global_planner.algorithm = both` ise tek koşuda D\* Lite ve Theta\* kıyas PNG’leri/logları üretilir.

### Global çıktılar (global_output/)
- `*_path.json` / `*_path.npy`: ENU waypoint dizisi (ham+smooth).
- `*_waypoints.yaml`: Sabit aralıklı ENU WPL (!! İlglili düğüm koordinatlarına buradan bakılarak dinamik engelin hareket yörüngesi bu noktalardan biri olarak seçilebilir !!).
- `*_qgc.waypoints`: GPS tabanlı görev dosyası (Mission Planner/QGC’ye yüklenir).
- `*_leader_qgc.waypoints`, `*_follower_qgc.waypoints`: Formasyon WPL’leri (GPS).
- `*_formation.json`: Formasyon parametreleri ve uyarılar.
- `*_formation.gif`: Lider/takipçi animasyonu (üstten görünüm), formasyon değişimleri dahil.
- `*_global.png`, `*_global_top.png`, `global_karsilastirma*.png`: Perspektif/üstten görseller, SFC ve engeller dahil.
- `log.txt`: Graf istatistikleri, kinematik limitler, yol uzunlukları; kıyas varsa iki algoritmanın tablosu.

## 2) Dinamik Engel ve Lokal Kaçış (examples/recovery_config.json)
Global rotadaki bir noktaya engel koyup kaçış simülasyonu çalıştırmak için:

- **Engel konumu ve hareketi**
  - `dynamic.obstacle.position_enu`: ENU konum. Referans için `global_output/dstarlite_waypoints.yaml` içindeki noktalardan seçin.
  - `radius_m`, `height_m`: Engel boyutu.
  - `motion`: `type: circular` + `center_enu`, `radius_m`, `angular_speed_dps` (veya `angular_speed_rad_s/period_s`), `vertical_rate_mps`.
- **Algoritma seçimi**
  - `local_avoidance.algorithm`:  
    - `ctga` (CTGA + L1)  
    - `ctga_apf` / `cpa_apf` (CPA-APF faz kilitli CTGA+APF)  
    - `ctgav2` (CTGA once+clear)  
    - `ssadwa` / `advanced_dwa` / `advanced_dynamic_window` (CPA+DWA)  
    - `capf` / `apf_cauchy` (Cauchy APF)  
    - `apf_sa` / `apfsa` (Simulated Annealing APF)  
    - `swarm_apf` / `swarm-apf` / `swarmapf` (Sürü APF)  
    - `qvo` / `quat_vo` / `3dvo` / `vo_quat` (Quaternion 3D-VO)  
    - `hybrid` (hybrid profile, base `ctga`)  
    - `both` (CTGA+SSADWA+CAPF+QVO karşılaştırması)  
    - `all` / `hepsi` (tüm modlar + hibrit)  
  - Her algoritma için parametre bloğu `local_avoidance.algorithms.*` altında açıklanmıştır; aynı değerler üst düzey anahtarlar olarak da korunur (uyumluluk).
- **Genel ayarlar**
  - `pipeline.cruise_speed`, `waypoint_radius`, `max_roll_deg`, `corridor_half_width_m`.
  - `rejoin_lookahead_m`, `recovery_l1_distance_m`: Lokal kaçış sonrası dönüş davranışı.
  - `dynamic.{enabled,detection_range_m,safety_radius_m,tcpa_horizon_s}`: Algılama ve tamponlar.
- **Hibrit profili (opsiyonel)**
  - `examples/hybrid_ctga_apf_config.json`: `hybrid_profiles.ctga_apf_switch` eşiği, çekme/itme kazançları, hız artışı, kaçış sonrası lookahead; `local_avoidance.hybrid` ile birlikte kullanılabilir.

### Lokal komutları
- JSON’daki algoritmayı kullanarak simülasyon:  
  `python simulate_dynamic_escape.py --global-path global_output/dstarlite_path.json --config examples/recovery_config.json --png-out local_output/dynamic_escape.png --anim-out local_output/dynamic_escape.gif --extra-view top`
- Sadece tek algoritma override (ör. CAPF):  
  `python simulate_dynamic_escape.py --global-path global_output/dstarlite_path.json --config examples/recovery_config.json --png-out local_output/dynamic_escape_capf.png --anim-out "" --extra-view top`
  > Not: Override vermek yerine `local_avoidance.algorithm` değerini dosyada değiştirmek önerilir; `--config` aynı kalır.

### Lokal çıktılar (local_output/)
- `dynamic_escape*.png`, `dynamic_escape*_top.png`: Perspektif ve üstten görünüşler (SFC takip çizgisi, dinamik engel yolu).
- `dynamic_escape.gif`: Animasyon (istenirse).
- `dynamic_escape_path.json`: ENU yürütülen yol, durumlar, metrikler.
- `dynamic_escape_qgc.waypoints`: GPS tabanlı lokal görev dosyası.
- `dynamic_escape_log.txt`: Adım adım durum kaydı.
- `local_karsilastirma.png`: `both` veya `all/hepsi` seçildiğinde kıyas görseli.
- `log.txt`: “Lokal Algoritma Karsilastirmasi” bölümü eklenir; süre, yol uzunluğu, node sayısı, başarı bilgisi.

## 3) Lider/Takipçi ve Formasyon
- `examples/static_params.json -> formation.*`: Gövde eksenli (varsayılan `follower_mode: body`), ENU ofsetli (`follower_mode: enu`) veya engelde lider rotasına girip 100 m sonra geri dönen yeniden-formasyon modu (`follower_mode: reformation`, `formation_rejoin_clearance_m`).
- Formasyon parametreleri: `leader_back_m`, `leader_vertical_m`, `follower_trail_m`, `follower_lateral_m`, `follower_vertical_m`, `follower_mode` (`body`, `enu`, `reformation`), `formation_switch_lookahead_m`, `formation_switch_blend_m`, `formation_rejoin_clearance_m`, `formation_corridor_margin_m`, `formation_corridor_margin_z`, `inner_widen_m`.
- Animasyon kontrolu: `outputs.export_gif` / `outputs.formation_gif` true/false. Kapaliysa sadece statik PNG/WPL/JSON yazilir; Pillow eksikse GIF adimi atlanir ve konsola bilgi gelir.
- Formasyonu devre dışı bırakmak için: `formation_change_enabled=false` ve tüm ofsetleri (trail/lateral/vertical) 0 yapın; böylece yalnızca ana yol üretilir.
- Formasyon koridoru marjları: `formation_corridor_margin_m`, `formation_corridor_margin_z`.
- Çıktılar: `*_leader_qgc.waypoints`, `*_follower_qgc.waypoints`, `*_formation.json`; tümü GPS tabanlıdır ve Mission Planner/QGC’ye yüklenebilir.

## 4) Çıktıların Anlamı (ENU vs GPS)
- ENU (metre): `*_path.json`, `*_path.npy`, `*_waypoints.yaml`, `dynamic_escape_path.json`.
- GPS: Tüm `.waypoints` dosyaları (global, lider/takipçi, lokal).
- Görseller: `*_global*.png`, `global_karsilastirma*.png`, `dynamic_escape*.png`, `local_karsilastirma.png`.
- Loglar: `log.txt` (global + lokal özet), `dynamic_escape_log.txt` (adım logu).
- Mission Planner/QGC: `Flight Plan -> Load WP` ile `.waypoints` dosyalarını yükleyin; ArduPilot SITL veya gerçek araçla bağlayarak simülasyon/görev çalıştırabilirsiniz.

## 5) Hızlı Senaryo Özetleri
- **Yalnızca D\* Lite**: `global_planner.algorithm = "dstar"` bırakın, `python plan_static.py --params examples/static_params.json`.
- **D\* Lite vs Theta\* kıyası**: `global_planner.algorithm = "both"`; tek komutla iki rota ve kıyas PNG/log üretilir.
- **PRM ayarı**: Engel yoğun senaryo için `obstacle_bias_ratio` ve `obstacle_sigma_scale` değerlerini artırın; daha kaba graf için `num_samples`/`k` azaltın.
- **Lokal tek algoritma**: `local_avoidance.algorithm = "capf"` (veya istediğiniz) ve lokal komutu çalıştırın.
- **Lokal tüm algoritmalar**: `local_avoidance.algorithm = "all"` veya `"hepsi"`; `local_karsilastirma.png` ve `log.txt` kıyasları kontrol edin.
- **Hibrit CTGA+APF**: `local_avoidance.algorithm = "hybrid"`, `hybrid.base_algorithm = "ctga"`; eşikleri `examples/hybrid_ctga_apf_config.json` ile ayarlayın.
- **Formasyon kapalı**: `formation_change_enabled=false`, ofsetler 0; SFC’yi kapatmak için `safety_corridor.enable_sfc=false`.

## 6) Aerodinamik ve Kinematik (referans)
- `stall_speed = sqrt(2*W/(rho*S*CL_max))`
- `stall_speed_banked = stall_speed / sqrt(cos(phi))`
- `min_turn_radius_from_roll = V^2 / (g * tan(phi))`
- `max_turn_rate_from_roll = g * tan(phi) / V`
- `derive_kinematic_limits` bu değerlerden `r_min_eff`, `r_min_roll`, `v_stall`, `v_stall_turn`, `speed_eff`, `turn_rate_max` üretir ve `log.txt`’ye yazar.

## Ek: ArduPilot SITL + Mission Planner uçuşu
- WSL/Ubuntu üzerinde ArduPilot SITL’i başlatın ve `tcp:127.0.0.1:5760` ile dinleyin; Windows’tan Mission Planner ile bağlanın.
- Global rota/hazard üretimi sonrası guided pipeline’ı çalıştırın:  
  `python3 path_planner/run_guided_pipeline.py --path-json sim/output/dstarlite_path.json --config examples/recovery_config.json --hazard-json sim/output/hazards_cache.json --origin-lat 41.03573 --origin-lon 28.9876 --origin-alt 488 --sitl tcp:127.0.0.1:5760 --local-algorithm apf --arm --set-guided`
- Mission Planner’da **Flight Plan -> Load WP** ile `global_output/*.waypoints` dosyasını yükleyip **Write** yapın; GUIDED moda geçip simülasyonu başlatın (SITL konsolunda arm/guided komutlarını doğrulamak isteyebilirsiniz).

## Lisans
- Proje lisansı: `LICENSE` (Apache-2.0). Kısıtları ve izinleri göz önünde bulundurun.
