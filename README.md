# Path Planning UAV – Global, Lokal ve Karşılaştırmalı Akış
PRM tabanlı graf kurulumundan D\* Lite / Theta\* global rota, B-spline yumuşatma, güven koridoru (SFC) ve lider/takipçi üretimine, dinamik engelden kaçış ve çoklu lokal algoritma kıyasına kadar tüm akış tek depoda bulunur. Aşağıdaki rehber, depoya bakmadan uçtan uca çalıştırma ve konfigürasyon yönetimini açıklar.

## Hızlı Başlangıç Komutları
- Global D\* Lite rota + SFC + formasyon: `python plan_static.py --params examples/static_params.json --algo dstar`
- Global D\* Lite + Theta\* kıyası ve tüm çıktılar: `python plan_static.py --params examples/static_params.json --algo both`
- Sadece Theta\*: `python plan_static.py --params examples/static_params.json --algo theta`
- Lokal kaçış (varsayılan CTGAv2 + recovery, PNG+GIF+log): `python simulate_dynamic_escape.py --static-params examples/static_params.json --global-path global_output/dstarlite_path.json --config examples/recovery_config.json --png-out local_output/dynamic_escape.png --anim-out local_output/dynamic_escape.gif --extra-view top`
- Lokal algoritma kıyası (CTGA, SSADWA, CAPF, QVO veya hepsi): `examples/recovery_config.json` içindeki `local_avoidance.algorithm` değerini `both` ya da `all`/`hepsi` yapın ve yukarıdaki komutu çalıştırın.
- Sadece lider/takipçi WPL üretmek: `python plan_static.py --params examples/static_params.json --algo dstar` (çıktılar `global_output/dstarlite_leader_qgc.waypoints` ve `dstarlite_follower_qgc.waypoints`).

## Çıktı Klasörleri ve Loglar
- Global: `global_output/` altında `*_path.json/npy`, `*_qgc.waypoints`, `*_leader_qgc.waypoints`, `*_follower_qgc.waypoints`, `*_formation.json`, `*_global*.png`, `global_karsilastirma*.png`, `*_waypoints.yaml`.
- Lokal: `local_output/` altında `dynamic_escape*.png`, `dynamic_escape.gif`, `dynamic_escape_path.json`, `dynamic_escape_qgc.waypoints`, `dynamic_escape_log.txt`, `local_karsilastirma.png` (çoklu algoritma seçildiyse).
- Toplu log: `log.txt` her global koşuda graf ve rota özetini, her lokal kıyasta da “Lokal Algoritma Karsilastirmasi” bölümünü ekler; süre, yol uzunluğu, node sayısı ve tamamlanma bilgisi tutulur.

## Konfigürasyon Dosyaları
- `examples/static_params.json` (global planlama + formasyon + SFC)
- `mission.start/goal/start_yaw_deg/map_bounds`: ENU görev kutusu ve başlatma pozu.
- `aircraft_model.{mass_kg,rho,wing_span_m,wing_area_m2,aspect_ratio_AR,CL_max}`: Aero/kinematik türetmede kullanılan varsayılanlar; değerler proje varsayılanlarıyla aynı alınmıştır.
- `global_planner.algorithm`: `dstar`, `theta` veya `both`; `prm.{num_samples,k,sampling_mode,obstacle_bias_ratio,obstacle_sigma_scale}`; `kinematic_limits.{r_min,speed,max_pitch_deg,max_roll_deg,max_yaw_deg}`; `waypoint_axis_spacing` eksen bazlı yeniden örnekleme aralığı.
- `formation.{leader_back_m,leader_vertical_m,follower_trail_m,follower_lateral_m,follower_vertical_m,follower_mode,formation_change_enabled,formation_corridor_margin_m,formation_corridor_margin_z,formation_switch_lookahead_m,formation_switch_blend_m,inner_widen_m}`: Gövde eksenli veya ENU ofsetli lider/takipçi üretimi.
- `safety_corridor.{wing_span_m,kanat_acikligi_m,enable_sfc}`: SFC genişliği ve çizimi.
- `hazards.fetch`: `enabled`, `sources` (KML/geojson/poly), `cache_file`, `floor_m/ceiling_m/default_height_m`, `timeout_s`; ayrıca `obstacles` listesi (silindir veya kutu).
- `outputs`: klasör ve isimlendirme tercihlerini taşır; scriptler için bilgi amaçlıdır.
- Uyum için eski düz anahtarlar (`global_algorithm`, `r_min`, `speed`, vb.) aynen tutulur; komutlar bu değerleri okumaya devam eder.
- `examples/recovery_config.json` (lokal kaçış + dinamik engel)
- `pipeline.{cruise_speed,waypoint_radius,max_roll_deg,corridor_half_width_m}`: L1 takip ve hız limitleri.
- `aircraft_model`: Lokal akış için aynı aero sözlüğü; değerler varsayılan bırakılabilir.
- `local_avoidance.algorithm`: `ctga`, `ctgav2`, `ssadwa`, `capf`, `apf_sa`, `swarm_apf`, `qvo`, `manka`, `hybrid`, `both`, `all/hepsi`.
- Ortak parametreler: `rejoin_lookahead_m`, `recovery_l1_distance_m`.
- Algoritma blokları: `ctga{dynamic_margin_m,static_margin_m}`, `ctgav2{replan_interval_s,clear_margin_m}`, `ssadwa{max_speed_mps,min_speed_mps,max_yaw_rate_deg,max_accel_mps2,max_yaw_accel_deg_s2,sampling_horizon_s,sampling_dt_s,velocity_resolution,yaw_resolution_deg,density_radius_m,obstacle_density_threshold,target_slowdown_dist_m,window_density_scale,window_target_scale,ssa_population,ssa_iterations}`, `capf{k_att,k_rep,rot_gain,ellipse_scale,min_speed_mps}`, `apf_sa{step_size_m,max_iters,influence_distance_m,sa_enabled}`, `swarm_apf{formation,step_size_m,max_steps,goal_tolerance_m}`, `qvo{plane_angles_deg,alpha_max_deg,vz_gain}`, `manka{k_att,k_rep,d_safe_m,distance_decay_m,time_decay_s,tcpa_soft_s,cpa_soft_m,tcpa_crit_s,cpa_crit_m,tcpa_hyst_s,cpa_hyst_m,horizon_s,delta_max_deg,delta_samples,commit_time_s,goal_threshold_m,theta_max_deg,h_min_m,h_step_m,alpha_climb,alpha_desc,w_obs,w_goal,w_turn,w_fuel,w_clear}`. Aynı değerler `algorithms` altında gruplanmıştır; eski anahtarlar korunur.
- Hibrit blok: `hybrid.{base_algorithm,ctga_keep_target_on_replan,ctga_exit_when_safe,ctga_replan_interval_s,release_margin_m}`.
- `dynamic.{enabled,detection_range_m,safety_radius_m,tcpa_horizon_s,obstacle{position_enu,radius_m,height_m,speed_mps,heading_deg,climb_rate_mps,motion{type,radius_m,angular_speed_dps|angular_speed_rad_s|period_s,center_enu,phase_deg,vertical_rate_mps}}}`.
- `examples/hybrid_ctga_apf_config.json` (hibrit profil): `hybrid_profiles.ctga_apf_switch` ve `hybrid_ctga_apf` blokları `north_component_threshold_m`, `switch_hold_s`, `repulsive_gain`, `attractive_gain`, `speed_boost_mps`, `ctga_release_margin_m`, `lookahead_after_escape_m`.

## Aerodinamik ve Kinematik Formüller
- `stall_speed`: `V_stall = sqrt(2*W/(rho*S*CL_max))` (`weight_N`, `rho`, `wing_area_m2`, `CL_max`).
- `stall_speed_banked`: `V_stall_turn = V_stall / sqrt(cos(phi))` (bank açısı `phi`).
- `min_turn_radius_from_roll`: `R_min = V^2 / (g * tan(phi))` (hız ve roll limiti).
- `max_turn_rate_from_roll`: `psi_dot = g * tan(phi) / V`.
- `derive_kinematic_limits`: Bu sözlüğü ve `r_min/speed/max_roll_deg` değerlerini kullanarak `r_min_eff`, `r_min_roll`, `v_stall`, `v_stall_turn`, `speed_eff`, `turn_rate_max` üretir; sonuçlar `log.txt` içinde raporlanır.

## Senaryo Tarifleri
- Global yol + kıyas: `--algo both` ile tek seferde D\* Lite ve Theta\* rotaları, SFC çizgileri, formasyon WPL/JSON ve `global_karsilastirma*.png` üretilir.
- Yumuşatmayı azaltmak veya yeniden örnekleme aralığını artırmak için `global_planner.waypoint_axis_spacing` değerlerini yükseltin; Mission Planner WPL’ler otomatik üretilir.
- Lokal kaçış tek algoritma: `local_avoidance.algorithm` değerini ilgili isme çekip simülasyonu çalıştırın. PNG, JSON yol ve QGC WPL otomatik kaydedilir.
- Çoklu algoritma kıyası: `algorithm = both` (CTGA, SSADWA, CAPF, QVO) veya `algorithm = all/hepsi` (hibrit dahil tüm modlar). `log.txt` ve `local_karsilastirma.png` kıyasları içerir.
- Hibrit CTGA+APF akışı: `local_avoidance.algorithm = hybrid`, `hybrid.base_algorithm = ctga`; geçiş eşikleri `examples/hybrid_ctga_apf_config.json` ile veya aynı değerleri `local_avoidance.hybrid` altında bırakarak kullanılır.
- Animasyonlu lokal kaçış: `--anim-out local_output/dynamic_escape.gif --anim-interval 120 --extra-view top` parametreleriyle perspektif ve üstten görünüş alınır.

## Dinamik Engel Yerleştirme ve Lokal Kaçış
- Global rotanın geçtiği ENU noktaları `global_output/dstarlite_waypoints.yaml` dosyasında indeksli olarak bulunur; engel koymak istediğiniz noktaya en yakın `x,y,z` değerini seçin.
- `examples/recovery_config.json -> dynamic.obstacle.position_enu` konumunu bu koordinata ayarlayın; `radius_m/height_m` ile engel boyutu, `motion` bloğu ile hareket (ör. `type: circular`, `center_enu`, `radius_m`, `angular_speed_dps`, `vertical_rate_mps`) tanımlanır.
- Simülasyonu ilgili algoritma seçimiyle çalıştırın. Çıktılar: `dynamic_escape*.png/.gif`, `dynamic_escape_log.txt`, `dynamic_escape_path.json`, QGC WPL ve `log.txt` özetleri.

## Çalıştırma İpuçları
- Tüm komutlar depo kökünde (`c:\Users\PC_6585\Desktop\path_planning_uav`) çalıştırılmalıdır; çıktılar yoksa klasörler otomatik oluşturulur.
- `hazards.fetch.enabled` açıkken KML/geojson kaynakları alınır ve `global_output/hazards_cache.json` içinde saklanır; çevrimdışı çalışmak için bu önbelleği kullanabilirsiniz.
- Log takibi: Global koşu sonrasında `log.txt` graf istatistiklerini ve yol uzunluklarını, lokal kıyastan sonra aynı dosyadaki “Lokal Algoritma Karsilastirmasi” bölümünü kontrol edin; adım bazlı lokal loglar `local_output/dynamic_escape_log.txt` içinde tutulur.
- Formasyon güvenliği için `formation_corridor_margin_m/z` değerlerini artırarak engellere geniş marj bırakabilir, `follower_mode` değerini `enu` yaparak sabit ofsetli iz oluşturabilirsiniz.
