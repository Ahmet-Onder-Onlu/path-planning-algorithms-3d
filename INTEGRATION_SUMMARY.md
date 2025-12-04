# Fixed-Wing UAV Navigation: Local-Global Integration Summary

## 📋 Tamamlanan Implementasyon

### 1. **Dinamik APF Local Planner** ✅
**Dosya**: `path_planner/local_planner/apf_local_planner.py`

Dinamik Engel Kaçışı için yapılı:
- `APFLocalPlanner`: Temel Artificial Potential Field planner
- `DynamicAPFPlanner`: Gerçek zamanlı ortam analizi ile parametre ayarlama

**Aşamalar** (Makale-tabanlı sözde kod):
1. **Veri Girişi**: İHA hızı, konumu, engel konumu/hızı
2. **Kuvvet Hesapları**:
   - F_att: Hedefe çekici kuvvet
   - F_rep: Engelden itici kuvvet (Cauchy potansiyeli)
   - F_rot: Yerel minimum önleme (kafa kafaya çarpışmalar)
3. **Nihai Hız Komutu**: Net kuvvet normalizasyonu
4. **İHA Kılavuzluğu**: Multirotor/fixed-wing uyumlu

---

### 2. **PPF Recovery Planner** ✅
**Dosya**: `path_planner/back_to_global/ppf_recovery.py`

Makale: *"Piecewise-Potential-Field-Based Path Planning for Fixed-Wing UAV Formation" (2023)*

**Özellikleri**:
- Virtual vector field ile global yola yumuşak dönüş
- Dubins path generation (fixed-wing kinematik constraints)
- Piecewise segment interpolation (local minima avoidance)
- Shortest recovery time garantisi

**Metod**:
```
PPF = α * F_global + (1-α) * F_perpendicular
α = smoothness_factor(distance_to_path)
```

---

### 3. **L1 Navigation Controller** ✅
**Dosya**: `path_planner/back_to_global/l1_controller.py`

ArduPilot L1 Controller'ından uyarlanan:

**Algoritma**:
- Cross-track error hesabı (perpendicular distance to track)
- L1 adaptive lookahead distance
- Desired heading: χ_d = χ_track + 2·arcsin(e/L1)
- Roll command: φ_d = k_g · (χ_d - χ)

**Tuning Parametreleri** (ArduPilot defaults):
```
NAVL1_PERIOD = 17s (oscillation period)
NAVL1_DAMPING = 0.75 (damping factor)
max_bank_angle = 45° (typical) to 65° (aerobatic)
```

---

### 4. **Hierarchical Recovery Planner** ✅
**Dosya**: `path_planner/back_to_global/hierarchical_planner.py`

Otomatik metod seçimi ve orchestration:

**Karar Mantığı**:
- **PPF seç**: 
  - Distance to path > 40m (büyük sapma)
  - Path curvature > 0.05 (yüksek eğrilik)
  - Kompleks engel senaryoları
  
- **L1 seç**:
  - Düz segment + yüksek hız (>15 m/s)
  - Düşük path eğriliği
  - Verimli waypoint tracking

---

## 📁 Proje Yapısı

```
path_planner/
├── local_planner/
│   ├── __init__.py
│   ├── adaptive_dwa.py
│   └── apf_local_planner.py          ← Dinamik APF
│
├── back_to_global/                    ← YENİ KLASÖR
│   ├── __init__.py
│   ├── ppf_recovery.py                ← PPF recovery
│   ├── l1_controller.py               ← L1 controller
│   ├── hierarchical_planner.py        ← Auto-selection
│   └── README.md
│
├── integration_example.py             ← Entegre kullanım örneği
└── ...

examples/
└── recovery_config.json               ← Konfigürasyon şablonu
```

---

## 🔄 Entegre İş Akışı

```
┌─────────────────────────────────────────────────────────────┐
│ 1. GLOBAL PATH PLANNING (Theta*, D* Lite)                   │
│    └─→ İHA'ya referans yol sağlar                            │
└────────────────┬────────────────────────────────────────────┘
                 │
                 ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. WAYPOINT TRACKING (L1 Controller - Normal State)         │
│    Cross-track error düzeltme, adaptive lookahead           │
└────────────────┬────────────────────────────────────────────┘
                 │
         ╔───────┴───────╗
         │               │
         ↓ (engel var)   ↓ (engel yok)
┌───────────────────┐  Devam
│ 3a. LOCAL EVASION │
│    (CAPF)         │
│    Repulsive +    │
│    Rotational     │
└────────┬──────────┘
         │
         ↓
┌───────────────────────────────────────────────────────────────┐
│ 4. RECOVERY TO GLOBAL PATH                                    │
│    ┌─────────────────────────────────────────────────────┐   │
│    │ Auto-select: PPF vs L1                              │   │
│    │ • PPF: Large deviations, complex scenarios         │   │
│    │ • L1: Near-path, high speed                        │   │
│    └─────────────────────────────────────────────────────┘   │
└────────────────┬────────────────────────────────────────────┘
                 │
         ╔───────┴────────╗
         ↓                ↓
    ┌─────────┐      ┌──────────┐
    │ PPF     │      │ L1       │
    │ Virtual │      │ Adaptive │
    │ Fields  │      │ Heading  │
    └────┬────┘      └────┬─────┘
         │                │
         └────────┬───────┘
                  ↓
         Dubins/L1 Recovery Waypoint
                  ↓
                  
┌─────────────────────────────────────────────────────────────┐
│ 5. RE-JOIN GLOBAL PATH                                       │
│    └─→ Waypoint 2'ye geri dön (Loop)                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 💻 Kod Örneği: Entegre Kullanım

```python
from path_planner.integration_example import IntegratedUAVNavigationPipeline
import numpy as np

# Global path tanımla
global_path = [
    np.array([0, 0, 100]),
    np.array([100, 0, 100]),
    np.array([200, 100, 100]),
]

# Pipeline oluştur (otomatik method seçimi ile)
pipeline = IntegratedUAVNavigationPipeline(
    global_path=global_path,
    config_file='examples/recovery_config.json'
)

# Simülasyon döngüsü
for t in range(100):
    uav_pos = get_current_position()
    uav_vel = get_current_velocity()
    uav_hdg = get_current_heading()
    obstacles = detect_obstacles()
    
    # Bir planning adımı
    result = pipeline.plan_step(
        uav_position=uav_pos,
        uav_velocity=uav_vel,
        uav_heading=uav_hdg,
        current_roll=0.0,
        obstacles=obstacles,
    )
    
    # Sonuçları kullan
    print(f"State: {result['state']}")  # 'normal'/'local_avoidance'/'recovery'
    velocity_cmd = result['velocity_command']
    heading_cmd = result['heading_command']
    
    send_to_autopilot(velocity_cmd, heading_cmd)
    
    # İstatistik
    if t % 10 == 0:
        stats = pipeline.recovery_planner.get_recovery_statistics()
        print(f"Recovery success rate: {stats['success_rate']:.1f}%")
```

---

## 🎛️ Konfigürasyon (JSON)

```json
{
  "recovery_method": "auto",
  "l1_parameters": {
    "l1_distance": 50.0,
    "l1_period": 17.0,
    "l1_damping": 0.75,
    "max_bank_angle": 45.0,
    "cruise_speed": 15.0
  },
  "ppf_parameters": {
    "influence_distance": 50.0,
    "k_global": 1.0,
    "k_local": 2.0,
    "min_turn_radius": 15.0
  }
}
```

---

## 📊 Algoritma Karşılaştırması

| Metrik | PPF | L1 |
|--------|-----|-----|
| **Best for** | Curved paths, large deviations | Straight cruise, precision |
| **Convergence Speed** | Gradual (multi-step) | Fast (direct) |
| **Local Minima** | Resistant (rotational force) | Responsive to errors |
| **Computation** | Moderate | Very Low |
| **Fixed-wing Suitability** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **ArduPilot Compatible** | Adaptable | Direct use |

---

## 📐 Matematiksel Formülasyonlar

### CAPF (Dinamik APF)

**Net Kuvvet**:
$$F_{net} = F_{att} + \sum_{i=1}^{N}(F_{rep,i} + \text{sign}(k) \cdot F_{rot,i})$$

**Hız Komutu**:
$$V_c = V_{cruise} \cdot \frac{F_{net}}{|F_{net}|}$$

### L1 Control

**Desired Heading**:
$$\chi_d = \chi_{track} + 2\arcsin\left(\min\left(\frac{e}{L_1}, 1.0\right)\right)$$

**Roll Dynamics**:
$$\phi_d = k_g \cdot (\chi_d - \chi) \quad \text{(bank angle limited)}$$

### PPF Recovery

**Piecewise Interpolation**:
$$\mathbf{F}_{PPF} = \left(1 - f(d)\right) \cdot \mathbf{F}_{repulsion} + f(d) \cdot \mathbf{F}_{global}$$

where $f(d) = 1 - \text{smooth}(d/d_{max})$

---

## 🧪 Test Senaryoları

### Senaryo 1: Dinamik Engel Kaçışı
- Engel: 60m mesafede
- APF: Repulsive + Rotational force ile güvenli geçiş
- Recovery: PPF (large deviation) seçer → Smooth return

### Senaryo 2: Straight Cruise Path
- Engel yok, düz yol
- L1: Efficient waypoint tracking
- Recovery time: ~0s (no deviation)

### Senaryo 3: Kompleks Eğri Yol
- Multiple waypoints with high curvature
- PPF: Dubins curves respects turn radius
- L1: Fallback if needed

---

## 📚 Referanslar

1. **CAPF**: "A Modified Artificial Potential Field for UAV Collision Avoidance"
   - Cauchy distribution based elliptic potential
   
2. **PPF**: "Piecewise-Potential-Field-Based Path Planning for Fixed-Wing UAV Formation" (2023)
   - Virtual vector fields + Dubins paths
   
3. **L1**: Beard, R. W., et al. (2006)
   - "Coordinated target assignment and intercept for unmanned air vehicles"
   - IEEE Transactions on Automatic Control

4. **ArduPilot L1**: 
   - Official ArduPilot documentation
   - NAVL1_PERIOD, NAVL1_DAMPING tuning

---

## ✨ Özellikler

✅ **Fully Implemented**:
- Dynamic APF with adaptive parameters
- PPF recovery with Dubins paths
- L1 controller with cross-track correction
- Hierarchical auto-selection
- Performance statistics tracking

✅ **Production-Ready**:
- Comprehensive error handling
- Type hints and docstrings
- Configuration file support
- Example integration code

✅ **Fixed-Wing Optimized**:
- Turn radius constraints (Dubins)
- Bank angle limitations
- Roll rate limiting
- ArduPilot parameter compatibility

---

## 🚀 Kullanım

Tüm modüller `path_planner` paketi içinde:

```python
# 1. Sadece Local Avoidance
from path_planner.local_planner import DynamicAPFPlanner

# 2. Sadece L1 Recovery
from path_planner.back_to_global import L1NavigationController

# 3. Sadece PPF Recovery
from path_planner.back_to_global import PPFRecoveryPlanner

# 4. Tam Entegre (Recommended)
from path_planner.integration_example import IntegratedUAVNavigationPipeline
```

---

**Tarafından Oluşturuldu**: Hierarchical Path Planning System
**Tarih**: Aralık 2025
**Sürüm**: 1.0 (Production-Ready)
