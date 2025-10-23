UAV Path Planning (3D)

Bu proje, 3B ortamda (10000 x 10000 x 5000) UAV yol planlaması için PRM/Octree/Grid tabanlı grafikler ve A*/Dijkstra/Theta* ailesi arama algoritmalarını kullanır.

Önemli: Varsayılan parametreler kaldırıldı. Tüm parametreler JSON dosyasından okunur. İsterseniz CLI ile override edebilirsiniz.

Kullanım
- Parametre dosyası: `examples/example_params.json`
- Ortam sınırları: `run.py` içinde sabit 3B ortam (10000,10000,5000)

Çalıştırma (Windows PowerShell):
```powershell
python .\run.py --params .\examples\example_params.json
```

Graf seçenekleri (JSON):
- `optimization_algorithm`: `"prm"`, `"octree"` veya `"none"` (grid)
  - `prm`: Tüm harita üzerinde uniform PRM örneklemesi (koridor parametreleri kaldırıldı).
  - `octree`: Tüm harita sınırları içinde engelleri dışlayan oktree tabanlı düğümler (bkz. README_OCTREE.md).
  - `none`: Sabit grid grafiği.

Not: Önceki `prm-biased` (koridor) modu kaldırıldı ve `prm` ile eşleştirildi.

Tüm zorunlu parametreler JSON'da bulunmalıdır. Eksik bir parametre olduğunda uygulama hata verir.





{
    "num_samples": 3000,
    "k": 80,
    "r_min": 55.0,
    "speed": 50.0,
    "max_pitch_deg": 12.0,
    "max_roll_deg": 30.0,
    "max_yaw_deg": 30.0,
    "start": [0, 0, 100],
    "goal": [9000, 7000, 1000],
    "seed": 0,
    "show_plot": true,
    "visualization_mode": "simulation",
    "simulation_dt": 0.1,
    "simulation_algorithm": "auto",
    "simulation_use_smooth": true,
    "simulation_playback_speed": 4.0,
    "simulation_speed_override": 70.0,
    "simulation_agent": "uav",
    "simulation_uav_scale": 220.0,
    "global_algorithm": "Theta*",
    "optimization_algorithm": "prm",
    "prm_sampling_mode": "gaussian",
    "prm_obstacle_bias": true,
    "prm_obstacle_bias_ratio": 0.6,
    "prm_obstacle_sigma_scale": 2.0,
    "obstacles": [
        [2000.0, 1500.0, 0.0, 400.0, 2500.0],
        [4500.0, 3500.0, 0.0, 320.0, 3000.0],
        [7000.0, 5500.0, 0.0, 200.0, 3200.0]
    ],
    "curve_smoothing": "b_spline",
    "local_algorithm": "",
    "start_yaw_deg": 20.0,
    "octree_max_depth": 8,
    "octree_min_size": 600.0,
    "octree_obs": true,
    "theta_use_cone": true,
    "theta_cone_deg": 180.0,
    "theta_max_los_dist": 5000.0,
    "lazy_theta_use_cone": true,
    "lazy_theta_cone_deg": 90.0,
    "lazy_theta_max_los_dist": 1000.0
}
