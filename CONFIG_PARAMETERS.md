# Konfigürasyon Parametreleri Referansı
Bu belge üç örnek JSON dosyasındaki tüm parametrelerin ne işe yaradığını açıklar. Hiçbir parametre atlanmamıştır. Varsayılan değerler örnek dosyalardaki haldir; değiştirerek davranışı özelleştirebilirsiniz.

---
## examples/static_params.json (Global Planlama / SFC / Formasyon)
- **mission.start**: ENU başlangıç konumu `[x, y, z]` (metre).
- **mission.goal**: ENU hedef konumu `[x, y, z]` (metre).
- **mission.start_yaw_deg**: Başlangıç yaw açısı (derece).
- **mission.map_bounds**: Çalışma kutusu `[[xmin,xmax],[ymin,ymax],[zmin,zmax]]` (metre).
- **mission.origin_lat / origin_lon / origin_alt**: ENU→GPS dönüşümü ve WPL export için referans (Mission Planner/QGC için zorunlu).

- **aircraft_model.mass_kg / weight_N**: Araç kütlesi/ağırlığı; eksik olan diğerinden g kullanılarak türetilir.
- **aircraft_model.rho**: Hava yoğunluğu (kg/m³); stall ve kinematik türetmelerde kullanılır.
- **aircraft_model.wing_span_m / wing_area_m2 / aspect_ratio_AR / CL_max**: Kanat açıklığı, kanat alanı, aspect ratio ve maksimum kaldırma katsayısı; stall hızı ve kinematik limitleri belirler.

- **global_planner.algorithm**: Global arama seçimi `dstar` | `theta` | `both`. `--algo` verilmezse bu değer kullanılır.
- **global_planner.prm.num_samples**: PRM örnek sayısı.
- **global_planner.prm.k**: K-en yakın komşu sayısı.
- **global_planner.prm.sampling_mode**: Örnekleme modu (`gaussian` bias’lı, `uniform`).
- **global_planner.prm.obstacle_bias_ratio**: Engel merkezlerine örnek yoğunluk oranı.
- **global_planner.prm.obstacle_sigma_scale**: Gauss yayılım ölçeği (engel etrafı).
- **global_planner.kinematic_limits.r_min**: Asgari dönüş yarıçapı (m); kinematik türetmede kullanılır.
- **global_planner.kinematic_limits.speed**: Seyir hızı (m/s); B-spline ve arama kısıtı.
- **global_planner.kinematic_limits.max_pitch_deg / max_roll_deg / max_yaw_deg**: Açı limitleri; yumuşatma ve kısıtlamalarda kullanılır.
- **global_planner.waypoint_axis_spacing**: `[dx, dy, dz]` eksen bazlı yeniden örnekleme aralığı (m); WPL noktalarının homojenliği.

- **formation.leader_back_m / leader_vertical_m**: Lider ofseti (geri ve dikey) gövde eksenine göre.
- **formation.follower_trail_m / follower_lateral_m / follower_vertical_m**: Takipçi ofsetleri (geri, yan, dikey).
- **formation.follower_mode**: `body` (rota yönüne göre kaydırma), `enu` (sabit ENU ofset) veya `reformation` (engel çakışmasında lider rotasına girip belirli mesafe sonra geri dönme).
- **formation.formation_change_enabled**: Formasyon korunup korunmayacağı (true/false).
- **formation.formation_corridor_margin_m / formation_corridor_margin_z**: Formasyon güvenlik marjları (yatay/dikey).
- **formation.formation_switch_lookahead_m / formation_switch_blend_m**: Formasyon geçişi için ileri bakış ve harmanlama mesafeleri.
- **formation.formation_rejoin_clearance_m**: Lider hattına girdikten sonra formasyona dönmeden önce kat edilecek minimum mesafe (m).
- **formation.inner_widen_m**: İç genişleme değeri (formasyon koridoru için ek marj).

- **safety_corridor.enable_sfc**: Güven koridoru (SFC) çizim/hesaplama açık/kapalı.
- **safety_corridor.wing_span_m / kanat_acikligi_m**: Koridor yarı genişliği için kanat açıklığı; ikisi eşdeğer (biri dolu olmalı).

- **hazards.fetch.enabled**: KML/geojson/poly hazard kaynaklarını çekme bayrağı.
- **hazards.fetch.sources**: Yerel dosya veya URL listesi.
- **hazards.fetch.cache_file**: Çekilen hazardların önbelleğe yazılacağı JSON yolu.
- **hazards.fetch.floor_m / ceiling_m / default_height_m**: Hazard z-alt/z-üst sınırı ve varsayılan yükseklik.
- **hazards.fetch.timeout_s**: Hazard HTTP istek zaman aşımı (s).

- **obstacles**: Engel listesi; silindir `[x, y, z0, r, h]` veya kutu `[xmin, ymin, zmin, xmax, ymax, zmax]`.

- **outputs.folder**: Global çıktı klasörü.
- **outputs.file_prefix**: Çıktı dosya ön eki.
- **outputs.export_qgc / export_png / export_json**: İlgili çıktıların üretilip üretilmeyeceği (bilgilendirici bayraklar).
- **outputs.export_gif / formation_gif**: Formasyon GIF kaydını aç/kapat (true/false). Kapalıysa PNG/WPL/JSON yazımı sürer; Pillow kurulu değilse GIF adımı otomatik atlanır ve konsola bilgi yazılır.

- **compatibility_flat_keys**: Uyum açıklaması (işlevsel değil).
- **global_algorithm, num_samples, k, r_min, speed, max_pitch_deg, max_roll_deg, max_yaw_deg, wing_span_m, kanat_acikligi_m, enable_sfc, start, goal, start_yaw_deg, sampling_mode, obstacle_bias_ratio, obstacle_sigma_scale, origin_lat, origin_lon, origin_alt, hazard_fetch, map_bounds, waypoint_axis_spacing**: Eski/düz anahtar kopyaları; mevcut scriptler bunları da okuyabilir. (Değerleri, yukarıdaki bloklarla aynıdır.)

---
## examples/recovery_config.json (Lokal Kaçış / Dinamik Engel)
- **pipeline.cruise_speed**: Lokal ve geri dönüş seyir hızı (m/s).
- **pipeline.waypoint_radius**: Waypoint kabul yarıçapı (m).
- **pipeline.max_roll_deg**: L1 dönüş limitinde kullanılacak maksimum roll (deg).
- **pipeline.corridor_half_width_m**: Koridor yarı genişliği (SFC’den override edebilir).

- **aircraft_model.mass_kg / weight_N / rho / wing_span_m / wing_area_m2 / aspect_ratio_AR / CL_max**: Aero parametreleri; kinematik ve dönüş yarıçapı türetmelerinde kullanılır.

- **local_avoidance.algorithm**: Aktif lokal algoritma (`ctga`, `ctgav2`, `ssadwa`, `capf`, `apf_sa`, `swarm_apf`, `qvo`, `manka`, `hybrid`, `both`, `all/hepsi`).
- **local_avoidance.rejoin_lookahead_m**: Global rotaya yeniden katılım için ileri bakış mesafesi (m).
- **local_avoidance.recovery_l1_distance_m**: L1 geri dönüş mesafe parametresi (m).

- **local_avoidance.hybrid.base_algorithm**: Hibrit modda temel planner (`ctga` önerilen).
- **local_avoidance.hybrid.ctga_keep_target_on_replan**: Hibritte yeniden planlama sırasında hedefi koru.
- **local_avoidance.hybrid.ctga_exit_when_safe**: Güvenli olduğunda hibritten çık.
- **local_avoidance.hybrid.ctga_replan_interval_s**: Hibrit yeniden planlama periyodu (s).
- **local_avoidance.hybrid.release_margin_m**: Hibritten çıkış mesafe marjı (m).

### Algoritma Parametre Blokları (üst düzey anahtarlar ve `algorithms.*` altında birebir kopyalı)
- **ctga.dynamic_margin_m / static_margin_m**: Dinamik/statik engel tamponları (m).
- **ctga_apf.dynamic_margin_m / static_margin_m**: CTGA + potansiyel alan tamponları (m).
- **ctgav2.replan_interval_s / clear_margin_m**: Yeniden planlama periyodu ve temiz alan marjı (m).

- **ssadwa.max_speed_mps / min_speed_mps**: DWA hız sınırları.
- **ssadwa.max_yaw_rate_deg / max_accel_mps2 / max_yaw_accel_deg_s2**: Yaw hızı ve ivme sınırları.
- **ssadwa.sampling_horizon_s / sampling_dt_s**: Örnekleme ufku ve zaman adımı.
- **ssadwa.velocity_resolution / yaw_resolution_deg**: Hız ve yaw çözünürlüğü.
- **ssadwa.density_radius_m / obstacle_density_threshold**: Engel yoğunluk yarıçapı ve eşiği.
- **ssadwa.target_slowdown_dist_m**: Hedefe yaklaşırken yavaşlama mesafesi.
- **ssadwa.window_density_scale / window_target_scale**: Çok amaçlı skor ağırlıkları.
- **ssadwa.ssa_population / ssa_iterations**: Stokastik arama parametreleri.

- **capf.k_att / k_rep / rot_gain / ellipse_scale / min_speed_mps**: Cauchy potansiyel alan kazançları ve minimum hız.

- **apf_sa.step_size_m / max_iters / influence_distance_m / sa_enabled**: Simulated annealing’li APF adımı, iterasyon sayısı, etki mesafesi, SA açık/kapalı.

- **swarm_apf.formation**: Sürü formu (örn. `ring`).
- **swarm_apf.step_size_m / max_steps / goal_tolerance_m**: Sürü APF adımı, maksimum adım ve hedef toleransı.

- **qvo.plane_angles_deg**: Çarpışma öngörü düzlemlerinin açıları (deg).
- **qvo.alpha_max_deg**: Maks sapma açısı (deg).
- **qvo.vz_gain**: Dikey hız kazancı.

- **manka.k_att / k_rep**: Çekici/itici kazançlar.
- **manka.d_safe_m**: Güvenli mesafe.
- **manka.distance_decay_m / time_decay_s**: Mesafe/zaman bozunum parametreleri.
- **manka.tcpa_soft_s / cpa_soft_m / tcpa_crit_s / cpa_crit_m / tcpa_hyst_s / cpa_hyst_m**: TCPA/CPA yumuşak-kritik eşikleri ve histerezisler (s, m).
- **manka.horizon_s**: Plan ufku (s).
- **manka.delta_max_deg / delta_samples**: Yön aralığı (deg) ve örnek sayısı.
- **manka.commit_time_s**: Kararı tutma süresi (s).
- **manka.goal_threshold_m**: Hedef toleransı (m).
- **manka.theta_max_deg**: Tırmanış/iniş yön açı limiti (deg).
- **manka.h_min_m / h_step_m**: Minimum irtifa ve tırmanma basamağı (m).
- **manka.alpha_climb / alpha_desc**: Tırmanış/iniş ağırlıkları.
- **manka.w_obs / w_goal / w_turn / w_fuel / w_clear**: Çoklu amaç ağırlıkları.

### Dinamik Engel
- **dynamic.enabled**: Dinamik engel simülasyonunu aç/kapat.
- **dynamic.detection_range_m**: Engel algılama yarıçapı (m).
- **dynamic.safety_radius_m**: Çarpışma tampon yarıçapı (m).
- **dynamic.tcpa_horizon_s**: TCPA hesap ufku (s).
- **dynamic.obstacle.position_enu**: Engel ENU konumu `[x, y, z]`.
- **dynamic.obstacle.radius_m / height_m**: Engel yarıçapı ve yüksekliği (silindir).
- **dynamic.obstacle.speed_mps / heading_deg / climb_rate_mps**: Engel hız, başlık (deg), tırmanma hızı.
- **dynamic.obstacle.motion.type**: Hareket modeli; örn. `circular`.
- **dynamic.obstacle.motion.center_enu**: Dairesel hareket merkezi ENU.
- **dynamic.obstacle.motion.radius_m**: Daire yarıçapı (m).
- **dynamic.obstacle.motion.angular_speed_dps**: Açısal hız (deg/s) (veya `angular_speed_rad_s` / `period_s` alternatifleri).
- **dynamic.obstacle.motion.phase_deg**: Başlangıç fazı (deg).
- **dynamic.obstacle.motion.vertical_rate_mps**: Dikey hız (m/s).
- **dynamic.obstacle.motion.clockwise**: Saat yönü bayrağı (opsiyonel, yoksa saat tersi varsayılır).
- **notes**: Bilgilendirici metin (işlevsel değil).
- **algorithms** altındaki tekrarlar: Üstteki algoritma bloklarının gruplanmış kopyası; uyumluluk için.

---
## examples/hybrid_ctga_apf_config.json (Hibrit CTGA+APF Profil)
- **hybrid_profiles.ctga_apf_switch.north_component_threshold_m**: Hibrit geçiş tetikleme eşiği (kuzey bileşeni, m).
- **hybrid_profiles.ctga_apf_switch.switch_hold_s**: Geçiş sonrası minimum bekleme süresi (s).
- **hybrid_profiles.ctga_apf_switch.repulsive_gain / attractive_gain**: Potansiyel alan itici/çekici kazançları.
- **hybrid_profiles.ctga_apf_switch.speed_boost_mps**: Hibrit modda hız artışı (m/s).
- **hybrid_profiles.ctga_apf_switch.ctga_release_margin_m**: CTGA’dan çıkış mesafe marjı (m).
- **hybrid_profiles.ctga_apf_switch.lookahead_after_escape_m**: Kaçış sonrası ileri bakış mesafesi (m).
- **hybrid_ctga_apf**: Yukarıdaki parametrelerin uyumluluk için yinelenmiş kopyası (aynı değerler, eski okuma noktaları için).
