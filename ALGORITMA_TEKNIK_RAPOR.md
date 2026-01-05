# PATH PLANNING UAV - KOMPREHENSIF ALGORITMA TEKNİK RAPORU

---

## 1. GLOBAL YOLLANDIRMA ALGORİTMALARI

### 1.1 THETA* (ANY-ANGLE SEARCH)

#### Pseudo Kod
```
THETA*_SEARCH(graph, samples, start, goal, obstacles, constraints):
  OPEN ← {start}
  g[start] ← 0
  parent[start] ← NULL
  
  WHILE OPEN ≠ ∅:
    current ← node with smallest f-value
    REMOVE current FROM OPEN
    
    IF current == goal:
      RETURN PATH
    
    FOR EACH neighbor IN NEIGHBORS(current):
      IF LINE_OF_SIGHT(parent[current], neighbor):
        tentative_g ← g[parent[current]] + DIST(parent[current], neighbor)
        IF KINEMATIC_CONSTRAINT_OK(parent[current], neighbor, constraints):
          IF tentative_g < g[neighbor]:
            g[neighbor] ← tentative_g
            parent[neighbor] ← parent[current]
            f[neighbor] ← g[neighbor] + HEURISTIC(neighbor, goal)
            ADD neighbor TO OPEN
      ELSE:
        tentative_g ← g[current] + DIST(current, neighbor)
        IF KINEMATIC_CONSTRAINT_OK(current, neighbor, constraints):
          IF tentative_g < g[neighbor]:
            g[neighbor] ← tentative_g
            parent[neighbor] ← current
            f[neighbor] ← g[neighbor] + HEURISTIC(neighbor, goal)
            ADD neighbor TO OPEN
  
  RETURN NO_PATH_FOUND
```

#### Formüller

**1. Öklid Mesafesi:**
$$d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2 + (z_2-z_1)^2}$$

**2. Başlık Açısı (XY Düzleminde):**
$$\psi = \text{atan2}(y_2-y_1, x_2-x_1)$$

**3. Eğim Açısı (Pitch):**
$$\gamma = \text{atan2}(\Delta z, \sqrt{\Delta x^2 + \Delta y^2})$$

**4. Kinematik Dönüş Yarıçapı (Akor Uzunluğundan):**
$$R_{req} = \frac{d}{2 \cdot \sin(|\Delta\psi|/2)}$$

**5. Rulman Açısı (Roll) Uyarısı:**
$$\phi = \arctan\left(\frac{V^2}{g \cdot R_{req}}\right)$$

**6. Heuristik Fonksiyonu (A*):**
$$h(n) = d(n, \text{goal})$$

---

### 1.2 D* LITE (DYNAMİC A*)

#### Pseudo Kod
```
D*_LITE_SEARCH(graph, samples, start, goal, obstacles):
  km ← 0
  rhs[goal] ← 0
  OPEN ← {goal with key (h(goal), 0)}
  
  WHILE OPEN ≠ ∅ AND (TOP_KEY(OPEN) ≺ CALCULATE_KEY(start) OR rhs[start] > g[start]):
    k_old ← TOP_KEY(OPEN)
    u ← POP(OPEN)
    
    IF k_old ≺ CALCULATE_KEY(u):
      INSERT(OPEN, u, CALCULATE_KEY(u))
    ELSE IF g[u] > rhs[u]:
      g[u] ← rhs[u]
      FOR EACH predecessor IN PREDECESSORS(u):
        UPDATE_VERTEX(predecessor)
    ELSE:
      g[u] ← ∞
      UPDATE_VERTEX(u)
      FOR EACH predecessor IN PREDECESSORS(u):
        UPDATE_VERTEX(predecessor)

UPDATE_VERTEX(u):
  IF u ≠ goal:
    rhs[u] ← MIN(c(u,v) + g[v]) FOR ALL v IN SUCCESSORS(u)
  
  IF u IN OPEN:
    REMOVE u FROM OPEN
  
  IF g[u] ≠ rhs[u]:
    INSERT(OPEN, u, CALCULATE_KEY(u))

CALCULATE_KEY(s):
  RETURN (MIN(g[s], rhs[s]) + h(s, start) + km, MIN(g[s], rhs[s]))
```

#### Formüller

**1. Anahtar Hesapla (Priority Queue):**
$$k_1 = \min(g(s), \text{rhs}(s)) + h(s, s_{start}) + k_m$$
$$k_2 = \min(g(s), \text{rhs}(s))$$

**2. Kenar Maliyeti:**
$$c(u,v) = \sqrt{(v_x-u_x)^2 + (v_y-u_y)^2 + (v_z-u_z)^2}$$

**3. Sensör Algılaması Sonrası Güncelleme:**
- Engel algılandığında kenar maliyeti → ∞
- Değişim $k_m \leftarrow k_m + h(s_{last}, s_{start})$

---

### 1.3 GAUSSIAN PRM (Probabilistic Roadmap)

#### Pseudo Kod
```
GAUSSIAN_PRM_BUILD(n_samples, obstacles, bounds, max_pitch, turn_radius_min):
  NODES ← []
  GRAPH ← ADJACENCY_LIST()
  
  // Faz 1: Örnekleme (Gaussian Model)
  FOR i = 1 TO n_samples:
    REPEAT:
      // Normal dağılımla sınır köşesine yakın örnekle
      sample ← GAUSSIAN_SAMPLE(obstacles, bounds, sigma=distance_to_nearest_obstacle)
      IF IS_COLLISION_FREE(sample, obstacles):
        NODES.ADD(sample)
        BREAK
    
  // Faz 2: Bağlantı Grafiği
  FOR EACH pair (n_i, n_j) IN NODES:
    IF DISTANCE(n_i, n_j) < K_NEAREST_THRESHOLD:
      IF SEGMENT_COLLISION_FREE(n_i, n_j, obstacles):
        IF KINEMATIC_FEASIBLE(n_i, n_j, max_pitch, turn_radius_min):
          GRAPH.ADD_EDGE(n_i, n_j, cost=DISTANCE(n_i, n_j))
  
  RETURN NODES, GRAPH

GAUSSIAN_SAMPLE(obstacles, bounds, sigma):
  nearest_obs ← FIND_NEAREST_OBSTACLE(random_point_in(bounds), obstacles)
  distance_to_obs ← DISTANCE(random_point_in(bounds), nearest_obs)
  
  sample_point ← random_point_in(bounds)
  IF RANDOM() < 0.5:
    // Engelin yakınında örnekle
    sample_point ← SAMPLE_NORMAL(nearest_obs.center, sigma=distance_to_obs/2)
  ELSE:
    // Serbest uzayda örnekle
    REPEAT:
      candidate ← SAMPLE_UNIFORM(bounds)
    UNTIL IS_COLLISION_FREE(candidate, obstacles)
    sample_point ← candidate
  
  RETURN sample_point

SEGMENT_COLLISION_FREE(a, b, obstacles):
  // 3D segment-obstacle çarpışma testi
  FOR EACH obs IN obstacles:
    IF SEGMENT_INTERSECTS_OBSTACLE(segment(a,b), obs):
      RETURN FALSE
  RETURN TRUE

KINEMATIC_FEASIBLE(a, b, max_pitch_deg, r_min):
  dist ← DISTANCE(a, b)
  pitch ← PITCH_ANGLE(a, b)
  
  IF |pitch| > max_pitch_deg:
    RETURN FALSE
  
  heading_change ← HEADING_XY(a, b) - HEADING_XY(last_point, a)
  r_required ← REQUIRED_RADIUS(dist, heading_change)
  
  IF r_required < r_min:
    RETURN FALSE
  
  RETURN TRUE
```

#### Formüller

**1. Gaussian Örnekleme (Engel Yakınlığı Modeli):**
$$p(\mathbf{q}) \propto \exp\left(-\frac{d(\mathbf{q}, \text{obstacles})^2}{2\sigma^2}\right)$$

Burada:
- $d(\mathbf{q}, \text{obstacles})$ = nokta ile en yakın engel arasındaki mesafe
- $\sigma$ = engele yakın örnekleme için standart sapma

**2. K-En Yakın Komşu Mesafesi:**
$$d_{threshold} = k \cdot \left(\frac{V}{n}\right)^{1/d}$$

Burada:
- $V$ = serbest alan hacmi
- $n$ = toplam örneklem sayısı
- $d$ = boyutsallık (3)

**3. Segment-AABB (Axis-Aligned Bounding Box) Kesişim:**

Slab yöntemi kullanarak parametrik doğru kesişimi:
$$\mathbf{p}(t) = \mathbf{a} + t(\mathbf{b} - \mathbf{a}), \quad t \in [0, 1]$$

Her eksen için: $t_{min}, t_{max}$ hesapla, çakışma olup olmadığını kontrol et.

**4. Silindir Çarpışma Testi:**
$$\rho = \sqrt{(x - x_c)^2 + (y - y_c)^2}$$
$$\text{Çarpışma} = \rho \leq R + 1e^{-9} \text{ AND } z \in [z_0, z_0 + h]$$

**5. Silindir İçinde Segment Kesişimi:**
$$\min_{t \in [0,1]} \rho(t) \leq R$$

---

## 2. HEYERARŞIK PLANLAMA MİMARİSİ

### 2.1 Algılama → Değerlendirme → Kontrol Akışı

```
HIERARCHICAL_ARCHITECTURE:
  
  SENSOR_LAYER (1000m algılama):
    ├─ SONAR/LiDAR Data
    ├─ TCPA & d_CPA Hesaplama
    └─ Risk Gating
  
  GLOBAL_PLANNER:
    ├─ Static Obstacles → Theta*/D* Lite
    ├─ Waypoint Sequence
    └─ Corridor Constraints → CTGA
  
  LOCAL_PLANNER:
    ├─ Dynamic Obstacles
    ├─ CTGA + APF Hibrit
    └─ Kaçış Modu Seçim
  
  RECOVERY_LAYER:
    ├─ L1 Lateral Guidance
    └─ Path Tracking
```

---

## 3. TCPA & d_CPA (ÇARPIŞMA RİSK MODELİ)

### 3.1 TCPA Hesaplama

#### Pseudo Kod
```
CALCULATE_TCPA_AND_DCPA(position_self, velocity_self, 
                         position_obstacle, velocity_obstacle):
  // Bağıl konum ve hız
  relative_pos ← position_obstacle - position_self
  relative_vel ← velocity_obstacle - velocity_self
  
  // TCPA: Yaklaşım hızı sıfır olduğunda
  a ← DOT(relative_vel, relative_vel)
  b ← 2 * DOT(relative_pos, relative_vel)
  
  IF a < 1e-6:
    tcpa ← INFINITY
  ELSE:
    tcpa ← -b / (2 * a)
    IF tcpa < 0:
      tcpa ← 0  // Zaten ayrılıyor
  
  // d_CPA: TCPA anındaki mesafe
  closest_pos ← relative_pos + tcpa * relative_vel
  d_cpa ← LENGTH(closest_pos)
  
  // Risk Göstergesi: ρ_dot (Yaklaşım Hızı)
  rho ← LENGTH(relative_pos)
  rho_dot ← DOT(relative_pos, relative_vel) / (rho + 1e-6)
  
  RETURN tcpa, d_cpa, rho_dot
```

#### Formüller

**1. Bağıl Pozisyon ve Hız:**
$$\mathbf{p}_{rel} = \mathbf{p}_{obs} - \mathbf{p}_{self}$$
$$\mathbf{v}_{rel} = \mathbf{v}_{obs} - \mathbf{v}_{self}$$

**2. Time-to-Collision (TCPA):**
$$t_{CPA} = -\frac{\mathbf{p}_{rel} \cdot \mathbf{v}_{rel}}{|\mathbf{v}_{rel}|^2}$$

Eğer $t_{CPA} < 0$ ise, engel zaten açılıyor ($t_{CPA} = 0$).

**3. Closest-Point-of-Approach Mesafesi:**
$$\mathbf{p}_{closest} = \mathbf{p}_{rel} + t_{CPA} \cdot \mathbf{v}_{rel}$$
$$d_{CPA} = |\mathbf{p}_{closest}|$$

**4. Yaklaşım Hızı (Range Rate):**
$$\dot{\rho} = \frac{\mathbf{p}_{rel} \cdot \mathbf{v}_{rel}}{|\mathbf{p}_{rel}|}$$

- $\dot{\rho} < 0$ : Yaklaşıyor (risk)
- $\dot{\rho} \geq 0$ : Ayrılıyor (güvenli)

**5. Risk Eşikleri (Gating):**
- $d_{CPA} < d_{safe} = R_{self} + R_{obs} + m_{safety} + m_{extra}$
- $0 < t_{CPA} < t_{CPA,th}$ (tipik: 30-60s)
- $\dot{\rho} < 0$

---

## 4. CTGA (CORRIDOR-TANGENT GUIDANCE ALGORITHM)

### 4.1 CTGA Kaçış Yolu Oluşturma

#### Pseudo Kod
```
CTGA_BUILD_PATH(position, velocity, rejoin_target, dynamic_obstacle, 
                turn_radius_min, static_boxes):
  
  obstacle_center ← dynamic_obstacle.position[0:2]
  obstacle_radius ← dynamic_obstacle.radius + dynamic_margin
  
  // Kaçış yarıçapı: turn_radius_min + ek marj
  follow_radius ← MAX(obstacle_radius, turn_radius_min + 25)
  
  // Tercih edilen kaçış yönü: hızı obstacle relative konuma çaprazan çarpım
  rel_pos ← obstacle_center - position[0:2]
  velocity_xy ← velocity[0:2]
  cross_pref ← velocity_xy[0]*rel_pos[1] - velocity_xy[1]*rel_pos[0]
  preferred_side ← -1 IF cross_pref >= 0 ELSE 1
  
  candidates ← []
  
  // Her iki kaçış yönünü değerlendir
  FOR orientation IN {+1, -1}:
    
    // Tangent noktalarını hesapla
    entry_angle ← TANGENT_ANGLE(obstacle_center, position[0:2], 
                                 follow_radius, orientation)
    exit_angle ← TANGENT_ANGLE(obstacle_center, rejoin_target[0:2], 
                                follow_radius, -orientation)
    
    // Daire üzerindeki noktalar
    entry_point ← POINT_ON_CIRCLE(obstacle_center, follow_radius, entry_angle)
    exit_point ← POINT_ON_CIRCLE(obstacle_center, follow_radius, exit_angle)
    
    // Yay parametreleri
    arc_sweep ← ARC_SWEEP(entry_angle, exit_angle, orientation)
    arc_length ← |arc_sweep * follow_radius|
    
    // Maliyeti hesapla
    line_distance ← DIST(position[0:2], entry_point) + 
                    DIST(exit_point, rejoin_target[0:2])
    bias ← 0.8 IF orientation == preferred_side ELSE 1.0
    total_cost ← bias * (arc_length + line_distance)
    
    // Yol oluştur: position → entry → arc → exit → rejoin_target
    path ← [position, entry_point, ...arc_points..., exit_point, rejoin_target]
    
    // Statik engel kontrolü
    is_feasible ← PATH_CLEAR_OF_STATIC(path, static_boxes)
    
    candidates.APPEND((is_feasible, total_cost, path))
  
  // En iyi yürürlü yolu seç
  feasible_candidates ← [c FOR c IN candidates IF c.is_feasible]
  
  IF feasible_candidates EMPTY:
    RETURN NULL, follow_radius
  
  feasible_candidates.SORT_BY(cost)
  best_path ← feasible_candidates[0].path
  
  RETURN best_path, follow_radius
```

#### Formüller

**1. Tangent Açısı (Çember Dışında Noktaya):**

Verilen nokta $\mathbf{p}$ ve çember merkezi $\mathbf{c}$, yarıçap $R$:

$$\mathbf{r} = \mathbf{p} - \mathbf{c}$$
$$d = |\mathbf{r}|$$
$$\text{offset} = \arccos\left(\frac{R}{d}\right)$$
$$\theta_{tangent} = \text{atan2}(r_y, r_x) \pm \text{offset}$$

**2. Yay Süpürme Açısı:**

$$\text{sweep} = \text{wrap}(\theta_{exit} - \theta_{entry}) \text{ işareti } \times \text{orientation}$$

Düzenleme aralığı: $(-\pi, \pi]$

**3. Yay Uzunluğu:**
$$L_{arc} = |sweep| \times R$$

**4. Toplam Maliyet Fonksiyonu:**
$$J = \lambda_{bias} \cdot (L_{arc} + L_{straight})$$

Burada $\lambda_{bias} = 0.8$ (tercih edilen taraf) veya $1.0$ (diğer taraf).

**5. Yol Netliği Kontrolü (Statik Engeller):**

Her segment $(p_i, p_{i+1})$ için:
$$\text{clear} = \neg \exists \text{box} : \text{SEGMENT\_INTERSECTS\_AABB}(p_i, p_{i+1}, \text{box})$$

---

## 5. APF (ARTIFICIAL POTENTIAL FIELD)

### 5.1 Eliptik Repülsyon Modeli

#### Pseudo Kod
```
APF_PLAN(position, target, static_boxes, dynamic_obstacle, lookahead_distance):
  
  path ← [position]
  current_pos ← position
  recent_history ← []
  
  FOR iteration = 1 TO max_iterations:
    
    distance_to_goal ← DISTANCE(current_pos, target)
    
    IF distance_to_goal <= goal_tolerance:
      path.APPEND(target)
      RETURN path
    
    // Çekici Kuvvet
    F_attractive ← ATTRACTIVE_FORCE(current_pos, target, distance_to_goal)
    
    // İtici Kuvvetler
    F_repulsive ← 0
    IF dynamic_obstacle.risk_level > 0:
      F_repulsive += ELLIPTICAL_REPULSION(current_pos, dynamic_obstacle, 
                                          target, distance_to_goal)
    
    IF NOT ignore_static:
      FOR EACH box IN static_boxes:
        F_repulsive += BOX_REPULSION(current_pos, box)
    
    // Toplam Kuvvet
    F_total ← F_attractive + F_repulsive
    F_magnitude ← |F_total|
    
    // Durma Durumları (Stall)
    is_stalled ← (F_magnitude <= force_epsilon) OR 
                 IS_OSCILLATING(current_pos, recent_history)
    
    IF is_stalled AND sa_enabled:
      // Simulated Annealing Kaçış
      escaped, new_pos ← SIMULATED_ANNEALING_ESCAPE(current_pos, target, 
                                                     obstacles)
      IF escaped:
        current_pos ← new_pos
        path.APPEND(new_pos)
        recent_history ← UPDATE_HISTORY(recent_history, new_pos)
        CONTINUE
      ELSE:
        BREAK  // Kaçmak imkansız
    
    IF F_magnitude <= force_epsilon:
      BREAK
    
    // Adım At
    step_direction ← F_total / F_magnitude
    step ← step_direction * step_size
    current_pos ← current_pos + step
    path.APPEND(current_pos)
    recent_history ← UPDATE_HISTORY(recent_history, current_pos)
  
  RETURN path

ELLIPTICAL_REPULSION(position, obstacle, target, dist_goal):
  
  rho ← DISTANCE(position, obstacle.position)
  rho_dot ← RANGE_RATE(position, velocity, obstacle)
  influence_dist ← apf_influence_distance
  
  IF rho > influence_dist:
    RETURN 0
  
  // Engel açılıyorsa (rho_dot >= 0) dinamik repülsyon kapat
  IF rho_dot >= 0:
    RETURN 0
  
  // Eliptik Model: Uzunlamasına (uçuş yönü) ve enine (yanal) eksenleri
  heading_to_obstacle ← HEADING(position, obstacle.position)
  relative_heading ← heading_to_obstacle - VELOCITY_HEADING(position, velocity)
  
  // Konik bölge: hedefin ötesindeki engelleri azalt
  angle_to_goal ← HEADING(position, target)
  angle_to_obstacle ← HEADING(position, obstacle.position)
  behind_goal ← ABS(ANGLE_DIFF(angle_to_obstacle, angle_to_goal)) > π/2
  
  IF behind_goal:
    RETURN 0  // Hedefin arkasındaki engelleri ihmal et
  
  // Eliptik İtici Kuvvet
  // Uzunlamasına eksen: apf_long (ör. 1.0)
  // Enine eksen: apf_lat (ör. 0.7)
  
  Q ← BUILD_ELLIPSE_MATRIX(heading_to_obstacle, apf_long, apf_lat)
  d_ellipse ← DISTANCE_TO_ELLIPSE(position, obstacle, Q)
  
  // Ağırlık: rho_dot'a göre dinamik (daha hızlı yaklaşma = daha güçlü repülsyon)
  weight ← repulsion_gain * (1 + rho_dot_scale * ABS(rho_dot))
  
  IF d_ellipse < 1e-6:
    F_rep ← weight * NORMALIZE(position - obstacle.position) / (1e-6)
  ELSE:
    F_rep ← weight * (influence_dist - d_ellipse) / (d_ellipse * influence_dist) * 
            NORMALIZE(position - obstacle.position)
  
  RETURN F_rep
```

#### Formüller

**1. Çekici Kuvvet (Hedef Doğru):**
$$F_{att}(\mathbf{q}) = \begin{cases}
k_{att} \cdot (\mathbf{g} - \mathbf{q}) & \text{if } d \leq d_{ref} \\
k_{att} \cdot d_{ref} \cdot \frac{\mathbf{g} - \mathbf{q}}{d} & \text{if } d > d_{ref}
\end{cases}$$

Burada $d = |\mathbf{g} - \mathbf{q}|$, $d_{ref}$ = referans mesafe.

**2. İtici Kuvvet (Silindir Engeli):**
$$F_{rep}(\mathbf{q}) = \begin{cases}
k_{rep} \cdot \left(\frac{1}{\rho} - \frac{1}{\rho_0}\right) \cdot \frac{1}{\rho^2} \cdot \frac{-(\mathbf{q} - \mathbf{o})}{\rho} & \text{if } \rho < \rho_0 \\
0 & \text{otherwise}
\end{cases}$$

Burada:
- $\rho = |\mathbf{q} - \mathbf{o}|$ (engele mesafe)
- $\rho_0$ = etki alanı (ör. 800m)
- $k_{rep}$ = repülsyon kazanç

**3. Eliptik Dönüşüm (Uzunlamasına & Enine):**

Engel merkezine göre yerel çerçeve:
$$\mathbf{u} = \text{normalleştir}(\mathbf{o} - \mathbf{q})$$
$$\mathbf{v} = \text{perpendiculer}(\mathbf{u})$$

Eliptik mesafe:
$$d_{ellipse} = \sqrt{(a_{long})^2 u^2 + (a_{lat})^2 v^2}$$

Burada $a_{long} = 1.0$, $a_{lat} = 0.7$ (tipik).

**4. Yaklaşım Hızına Dayalı Ağırlık:**
$$w(\dot{\rho}) = k_{rep} \cdot (1 + k_{scale} \cdot |\dot{\rho}|)$$

Burada $\dot{\rho} < 0$ yaklaşma hızıdır.

**5. Dur/Osilasyon Tespiti:**

Son $N$ adım için mesafeleri sakla ($N = 12$):
$$\text{oscillating} = \text{std}(\{d_1, d_2, \ldots, d_N\}) < \text{threshold}$$

---

## 6. CTGA + APF HİBRİD (FAZA KİLİTLİ MİMARİ)

### 6.1 Mod Değiştirme Mantığı

#### Pseudo Kod
```
CTGA_APF_HYBRID_PLAN(position, velocity, goal, dynamic_obstacles, 
                     static_boxes, global_path):
  
  // Risk Değerlendirmesi
  for obs in dynamic_obstacles:
    tcpa, d_cpa, rho_dot ← CALCULATE_TCPA_AND_DCPA(position, velocity, obs)
    
    is_dynamic_risk ← (rho_dot < 0) AND 
                      (0 < tcpa < tcpa_threshold) AND 
                      (d_cpa < d_safe)
    
    IF is_dynamic_risk:
      // CTGA Adayı: statik ayrılı kaçış
      ctga_path, ctga_radius ← CTGA_BUILD_PATH(
        position, velocity, global_path.next_waypoint,
        obs, turn_radius_min, static_boxes
      )
      
      // Mod Seçim: Açı Kontrolü
      delta_angle ← ANGLE_BETWEEN_VELOCITY_AND_OBSTACLE(
        velocity, obs.position
      )
      
      IF delta_angle <= angle_switch_deg:
        // İtici açı: CTGA tercih edilir (daha doğru kaçış)
        mode ← "CTGA"
        IF ctga_path is VALID:
          path ← ctga_path
          follow_radius ← ctga_radius
          ctga_locked ← TRUE
          ctga_timer ← 0
        ELSE:
          // CTGA başarısız → APF'ye geri dön
          mode ← "APF"
          path ← APF_PLAN(position, goal, static_boxes, obs, lookahead_apf)
      ELSE:
        // Arkaya doğru yaklaşan engel → APF
        mode ← "APF"
        path ← APF_PLAN(position, goal, static_boxes, obs, lookahead_apf)
      
      BREAK  // İlk dinamik engeli işle, sonrası L1 ile genel yönetim
  
  // CTGA Faz Kilit Koşulu (osilasyon önleme)
  IF ctga_locked:
    ctga_timer += dt
    
    IF ctga_timer < phase_horizon:
      // Faz kilitli: yolu tut
      heading_cmd ← FOLLOW_PATH_HEADING(position, ctga_path)
      roll_cmd ← COMPUTE_ROLL_FROM_TURN(heading_cmd, velocity, turn_radius_min)
      
      // Kilit kesinleştirme: çarpışma kontrolü
      IF IS_PATH_CLEAR(position, ctga_path, static_boxes):
        lookahead ← EXTRACT_LOOKAHEAD(position, ctga_path, lookahead_dist)
        RETURN CTGAAPFCommand(
          velocity=velocity,
          heading=heading_cmd,
          roll=roll_cmd,
          lookahead=lookahead,
          mode="CTGA_LOCKED",
          finished=FALSE,
          meta={phase_time: ctga_timer}
        )
    ELSE:
      // Faz süresi tamamlandı
      ctga_locked ← FALSE
  
  // Dar Koridor Tespiti
  IF NOT ctga_locked AND static_boxes EXIST:
    corridor_width ← ESTIMATE_CORRIDOR_WIDTH(position, global_path, static_boxes)
    IF corridor_width < narrow_corridor_threshold:
      mode ← "APF"  // Dar geçitte APF daha güvenli
      path ← APF_PLAN(position, goal, static_boxes, dynamic_obstacles, lookahead_apf)
  
  // Varsayılan: APF (statik engeller, dinamik olmayan durum)
  IF path is NULL:
    path ← APF_PLAN(position, goal, static_boxes, 
                    dynamic_obstacles, lookahead_apf)
    mode ← "APF"
  
  // Yönetim: L1 guidance
  guidance_target ← L1_EXTRACT_LOOKAHEAD(position, path)
  cmd ← COMPUTE_L1_COMMAND(position, velocity, guidance_target)
  
  RETURN CTGAAPFCommand(
    velocity=cmd.velocity,
    heading=cmd.heading,
    roll=cmd.roll,
    lookahead=guidance_target,
    mode=mode,
    finished=IS_PATH_FINISHED(position, path),
    meta={tcpa, d_cpa, rho_dot, corridor_width}
  )
```

#### Formüller

**1. Açı Değerlendirmesi (Mod Seçim):**
$$\theta_{obs} = \text{heading}(\mathbf{q}, \mathbf{o})$$
$$\theta_{vel} = \text{atan2}(v_y, v_x)$$
$$\Delta\theta = |\text{angle\_diff}(\theta_{obs}, \theta_{vel})|$$

- $\Delta\theta \leq 70°$ : CTGA (ön çarpışma)
- $\Delta\theta > 70°$ : APF (yanal/arka engel)

**2. Risk Gating (Dinamik Engel Deteksiyonu):**
$$R_{gate} = \dot{\rho} < 0 \quad \mathbb{AND} \quad 0 < t_{CPA} < t_{th} \quad \mathbb{AND} \quad d_{CPA} < d_{safe}$$

Burada:
$$d_{safe} = R_{self} + R_{obs} + m_{safety} + m_{extra}$$

Tipik değerler: $m_{safety} = 60m$, $m_{extra} = 100m$

**3. Koridor Genişliği Tahmini:**
$$w_{corridor} = \min(\text{distance\_to\_left\_wall}, \text{distance\_to\_right\_wall}) \times 2$$

**4. Faz Kilit Süresi:**
$$t_{phase} = \min(t_{CPA}, \text{phase\_horizon})$$

Kilit süresi: $t \in [0, t_{phase}]$

**5. L1 Lookahead Noktası:**
$$\mathbf{q}_{LA} = \mathbf{q}_{closest} + L_1 \cdot \text{normalleştir}(\text{path\_direction})$$

Burada $L_1 = 180m$ (tipik L1 mesafesi).

---

## 7. KONFOR ALANLAR VE KAÇIŞ MODULARİTESİ

### 7.1 APF-SA (Simulated Annealing Kaçış)

#### Pseudo Kod
```
SIMULATED_ANNEALING_ESCAPE(position, goal, obstacles):
  
  temperature ← T_init  // ör. 80K
  T_min ← T_min_threshold  // ör. 1K
  cooling_rate ← 0.92
  perturb_radius ← sa_perturb_radius_m  // ör. 180m
  
  current_candidate ← position
  best_candidate ← position
  best_cost ← EVALUATE_COST(position, goal, obstacles)
  
  FOR iteration = 1 TO max_attempts:  // ör. 30 deneme
    
    // Pertürbasyon: yarıçap dinamik olarak düş
    perturb_radius *= perturb_decay  // ör. 0.85
    perturb_vec ← RANDOM_DIRECTION() * perturb_radius
    
    candidate ← current_candidate + perturb_vec
    
    // Engel çarpışma kontrolü
    IF IS_IN_COLLISION(candidate, obstacles):
      CONTINUE
    
    // Maliyet Değerlendirmesi
    cost ← EVALUATE_COST(candidate, goal, obstacles)
    delta_cost ← cost - EVALUATE_COST(current_candidate, goal, obstacles)
    
    // Metropolis Kriteri (kabul olasılığı)
    IF delta_cost < 0 OR RANDOM() < EXP(-delta_cost / temperature):
      current_candidate ← candidate
      
      IF cost < best_cost:
        best_candidate ← candidate
        best_cost ← cost
    
    // Sıcaklık Azalt (Cooling Schedule)
    temperature ← temperature * cooling_rate
    
    IF temperature < T_min:
      BREAK
  
  IF best_cost < initial_cost:
    RETURN TRUE, best_candidate  // Kaçış başarılı
  ELSE:
    RETURN FALSE, position  // Kaçış başarısız

EVALUATE_COST(position, goal, obstacles):
  
  cost ← 0
  
  // Hedef yakınlığı
  cost += DISTANCE(position, goal)
  
  // Engel penaltı (en yakın engele mesafe)
  min_obstacle_dist ← INFINITY
  FOR obs IN obstacles:
    obs_dist ← DISTANCE_TO_OBSTACLE(position, obs)
    min_obstacle_dist ← MIN(min_obstacle_dist, obs_dist)
  
  IF min_obstacle_dist < safety_margin:
    cost += 1000  // Ceza
  
  RETURN cost
```

#### Formüller

**1. Metropolis Kabul Olasılığı:**
$$P_{accept} = \begin{cases}
1 & \text{if } \Delta E < 0 \\
e^{-\Delta E / T} & \text{otherwise}
\end{cases}$$

Burada:
- $\Delta E = E_{candidate} - E_{current}$ (enerji farkı = maliyet farkı)
- $T$ = sıcaklık

**2. Soğutma Zamanlaması (Exponential):**
$$T(k) = T_0 \cdot \lambda^k$$

Burada $\lambda = 0.92$ (soğutma oranı), $k$ = iterasyon sayısı.

**3. Pertürbasyon Yarıçapı (Dinamik Azalma):**
$$r(k) = r_0 \cdot \mu^k$$

Burada $\mu = 0.85$ (pertürbasyon azalma oranı).

**4. Maliyet Fonksiyonu:**
$$J = w_{goal} \cdot d(\mathbf{q}, \mathbf{g}) + w_{obs} \cdot f_{obs}(\mathbf{q})$$

Burada:
$$f_{obs}(\mathbf{q}) = \begin{cases}
1000 & \text{if } d_{obs} < d_{safe} \\
0 & \text{otherwise}
\end{cases}$$

---

## 8. MANKA (HYBRID PREDICTIVE APF + COMMIT)

### 8.1 MANKA Algoritmı

#### Pseudo Kod
```
MANKA_PLAN(position, velocity, heading, goal, dynamic_obstacle):
  
  // CPA Hesaplama
  tcpa, d_cpa, rho_dot ← CALCULATE_TCPA_AND_DCPA(
    position, velocity, dynamic_obstacle
  )
  
  // Mod Belirleme
  is_soft_risk ← (d_cpa > cpa_soft) OR (tcpa > tcpa_soft)
  is_crit_risk ← (d_cpa < cpa_crit) AND (tcpa < tcpa_crit)
  
  IF is_crit_risk:
    mode ← "ESCAPE"
    
    // Acil Kaçış: APF + Güçlü Repülsyon
    F_attractive ← ATTRACTIVE_FORCE(position, goal)
    F_repulsive ← WEIGHTED_REPULSION(position, dynamic_obstacle, 
                                     w_obs=1.6, rho_dot_weight=TRUE)
    F_total ← F_attractive + F_repulsive
    desired_heading ← ATAN2(F_total[1], F_total[0])
  
  ELSE IF is_soft_risk:
    mode ← "APF"
    
    // Açılı Sapma (Deflection Sampling)
    candidates ← []
    
    FOR delta IN [-delta_max, ..., 0, ..., delta_max] STEP delta_samples:
      deflection_heading ← heading + delta
      
      // Yansıtılmış Hedef (Sapma Uygulandı)
      deflected_target ← GET_DEFLECTED_WAYPOINT(
        position, goal, deflection_heading, lookahead_dist
      )
      
      // APF Değerlendirmesi
      force_attr ← ATTRACTIVE_FORCE(position, deflected_target)
      force_rep ← WEIGHTED_REPULSION(position, dynamic_obstacle,
                                     w_obs=1.6, w_goal=0.6)
      force_total ← force_attr + force_rep
      
      // Maliyet: Açı değişim + hedef uzaklığı + kaçış hızı
      cost ← (w_turn * |delta| + w_goal * DISTANCE(position, goal) + 
              w_clear * (1 / DISTANCE_TO_OBSTACLE(position, dynamic_obstacle)))
      
      candidates.APPEND({delta, force_total, cost})
    
    // En iyi adayı seç
    best_candidate ← argmin(candidates, by=cost)
    delta_best ← best_candidate.delta
    
    // Commit Time: Osilasyon Önlemesi
    IF ABS(delta_best) > epsilon:
      IF committed_time < t_commit:
        // Hala commit durumunda: aynı sapma devam et
        committed_delta ← delta_best
        committed_time += dt
      ELSE:
        // Yeni commit: süreci sıfırla
        committed_delta ← delta_best
        committed_time ← 0
    ELSE:
      committed_time ← 0
    
    desired_heading ← heading + committed_delta
  
  ELSE:
    mode ← "NORMAL"
    desired_heading ← HEADING(position, goal)
  
  // Dikey Manevra Değerlendirmesi (Sınırlı)
  IF mode == "ESCAPE" AND CAN_CLIMB(position, altitude_max, climb_rate):
    IF ALTITUDE_BENEFIT_SIGNIFICANT():
      z_cmd ← altitude + climb_rate * dt
      mode ← "ESCAPE_CLIMB"
  
  // Komut Oluştur
  turn_radius_req ← REQUIRED_RADIUS_FROM_HEADING(
    velocity, desired_heading, heading
  )
  roll_cmd ← ROLL_FROM_TURNING_RADIUS(SPEED(velocity), turn_radius_req)
  
  RETURN MankaCommand(
    velocity=velocity,
    heading=desired_heading,
    roll=roll_cmd,
    lookahead=EXTRACT_LOOKAHEAD(position, desired_heading, lookahead_dist),
    meta={mode, tcpa, d_cpa, delta_best, committed_time}
  )
```

#### Formüller

**1. Ağırlıklı Repülsyon (CPA-Bağımlı):**
$$F_{rep} = k_{rep} \cdot \left(1 + w_{rho\_dot} \cdot |\dot{\rho}|\right) \cdot \frac{\mathbf{q} - \mathbf{o}}{|\mathbf{q} - \mathbf{o}|^2}$$

**2. Sapma Maliyeti Fonksiyonu:**
$$J(\delta) = w_{turn} \cdot |\delta| + w_{goal} \cdot d(\mathbf{q}, \mathbf{g}) + w_{clear} \cdot \frac{1}{d(\mathbf{q}, \text{obs})}$$

Ağırlıklar:
- $w_{turn} = 0.9$ (dönüş maliyeti)
- $w_{goal} = 0.6$ (hedef yakınlığı)
- $w_{clear} = 0.4$ (engel açıklığı)

**3. Commit Histerezisi:**

Sapma seçim sonrası kalış süresi:
$$t_{commit} = 3.0s$$

Osilasyon tetiklemesi:
$$\text{oscillate} = \text{sign}(\delta_k) \neq \text{sign}(\delta_{k-1})$$

**4. Tırmanış Yüksekliği Sınırı:**
$$h_{req} = h_{current} + v_z \cdot t_{recovery}$$

Eğer $h_{req} > h_{max}$ ise tırmanış yapılmaz.

---

## 9. QVO (QUATERNION VELOCITY OBSTACLE)

### 9.1 3D Hız Engeli

#### Pseudo Kod
```
QUATERNION_VO_PLAN(position, velocity, heading, goal, 
                   dynamic_obstacle, dt):
  
  // 3D VO Riski Tespiti
  risk_level, vo_params ← DETECT_VO_RISK(
    position, velocity, dynamic_obstacle
  )
  
  IF risk_level > 0:
    // Kaçış Yönü Seç (çoklu düzlem örneklemesi)
    best_direction ← SELECT_BEST_AVOIDANCE_DIRECTION(
      velocity, vo_params, plane_angles=[-45°, 0°, +45°]
    )
    
    desired_heading ← ATAN2(best_direction[1], best_direction[0])
  ELSE:
    // Normal hareket: hedef doğru
    diff ← goal - position
    desired_heading ← ATAN2(diff[1], diff[0])
  
  // Yaw Oranı Limitlemesi
  yaw_rate_cmd ← LIMIT_YAW_RATE(desired_heading, heading, dt, 
                                max_yaw_rate_dps)
  
  new_heading ← heading + yaw_rate_cmd * dt
  
  // Hız Komutu
  speed_cmd ← cruise_speed
  
  // Dikey Hız (İrtifa Kontrolü)
  vz ← VERTICAL_VELOCITY_TO_GOAL(position, goal, vz_gain)
  
  vel_cmd ← [speed_cmd * COS(new_heading), 
             speed_cmd * SIN(new_heading), 
             vz]
  
  // Roll Hesaplama
  roll_cmd ← COMPUTE_ROLL(vel_cmd, speed_cmd, max_bank_rad, turn_radius_min)
  
  RETURN QVOCommand(
    velocity=vel_cmd,
    heading=new_heading,
    roll=roll_cmd,
    lookahead=EXTRACT_LOOKAHEAD(position, new_heading, lookahead_dist),
    meta={risk_level, vo_params}
  )

DETECT_VO_RISK(position, velocity, obstacle):
  
  // Bağıl Hız Engel (VO) Konisi
  r ← obstacle.position - position
  d_rel ← NORM(r)
  
  v_rel ← obstacle.velocity - velocity
  
  // VO Koni Açısı
  alpha_cpa ← ASIN(obstacle.radius / d_rel) IF d_rel > obstacle.radius ELSE π/2
  
  v_rel_heading ← ATAN2(v_rel[1], v_rel[0])
  r_heading ← ATAN2(r[1], r[0])
  
  // VO konisi içinde mi?
  delta_heading ← ANGLE_DIFF(v_rel_heading, r_heading)
  
  IF ABS(delta_heading) < alpha_cpa AND NORM(v_rel) > 0:
    risk_level ← 1.0 - (ABS(delta_heading) / alpha_cpa)
    RETURN risk_level, {alpha_cpa, delta_heading, v_rel}
  ELSE:
    RETURN 0, NULL

SELECT_BEST_AVOIDANCE_DIRECTION(velocity, vo_params, plane_angles):
  
  v_norm ← NORM(velocity[0:2])
  
  candidates ← []
  
  FOR plane_angle IN plane_angles:
    // Hızı düzleme döndür
    v_rotated ← ROTATE_AROUND_Z(velocity, plane_angle)
    
    // Lateral sapma (birkaç aday açı)
    FOR alpha IN [-alpha_max, 0, +alpha_max]:
      v_sampled ← ROTATE_IN_PLANE(v_rotated, alpha)
      
      // Kinematik uygunluk
      roll_req ← ROLL_FROM_HEADING_CHANGE(velocity, v_sampled, turn_radius_min)
      
      IF |roll_req| <= max_bank_rad:
        // Tekrar VO'yu kontrol et
        new_risk ← DETECT_VO_RISK(position, v_sampled, obstacle)
        
        cost ← new_risk.risk_level + penalty_for_deviation
        candidates.APPEND({v_sampled, cost})
  
  // En düşük riskit yönü seç
  best ← argmin(candidates, by=cost)
  
  RETURN best.direction
```

#### Formüller

**1. Hız Engel (VO) Koni Açısı:**

Engel merkezi $\mathbf{o}$, yarıçap $R$, göreceli konum $\mathbf{r} = \mathbf{o} - \mathbf{p}$:

$$\alpha_{VO} = \arcsin\left(\frac{R}{|\mathbf{r}|}\right)$$

Eğer $|\mathbf{r}| \leq R$ ise $\alpha_{VO} = \pi/2$ (kontakt).

**2. Koni İçinde Olma Testi:**

Göreceli hız: $\mathbf{v}_{rel} = \mathbf{v}_{obs} - \mathbf{v}_{self}$

$$\theta_{rel} = \text{atan2}(v_{rel,y}, v_{rel,x})$$
$$\theta_r = \text{atan2}(r_y, r_x)$$
$$\Delta\theta = |\text{angle\_diff}(\theta_{rel}, \theta_r)|$$

Çarpışma riski: $\Delta\theta < \alpha_{VO}$

**3. Risk Seviyesi (Doğrusal İnterpolasyon):**
$$\text{risk} = 1.0 - \frac{|\Delta\theta|}{\alpha_{VO}}$$

Aralık: $[0, 1]$ (0 = güvenli, 1 = çarpışma kaçınılmaz)

**4. Rotasyon (Düzlem Seçimi):**

Dünya çerçevesinde: $\mathbf{v}_{rotated} = R_z(\phi) \mathbf{v}$

Burada $\phi \in [-45°, 0°, +45°]$ düzlem açıları.

**5. Kuaterniyonlu Yaw Oranı Limitleme:**

$$\dot{\psi}_{cmd} = \text{sign}(\Delta\psi) \cdot \min(|\Delta\psi|/dt, \dot{\psi}_{max})$$

$$\dot{\psi}_{max} = \frac{g \tan(\phi_{max})}{V}$$

---

## 10. ÖZET & ENTEGRASYON

### 10.1 Tam Yol İçinde Katmanlar

```
┌─────────────────────────────────────────────────────────────┐
│                   SENSOR LAYER (1000m)                      │
│  - Sonar/LiDAR                                              │
│  - TCPA & d_CPA Hesaplama                                   │
│  - Risk Gating                                              │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                GLOBAL PLANNING LAYER                        │
│  - Theta* / D* Lite (Statik Engeller)                       │
│  - Gaussian PRM Grafik Oluşturma                            │
│  - Waypoint Sekansı & Koridorlar                            │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│            LOCAL PLANNING / HYBRID LAYER                    │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ Dinamik Engel Deteksiyonu                           │    │
│  │ ├─ CTGA (Ön çarpışma, Δθ ≤ 70°)                     │    │
│  │ ├─ APF (Yanal/Arka, dar geçitler)                   │    │
│  │ ├─ MANKA (CPA-drive kaçış + sapma)                  │    │
│  │ └─ QVO (3D velocity obstacle)                       │    │
│  └─────────────────────────────────────────────────────┘    │
│  Faz Kilit (osilasyon önleme): t < t_CPA                    │
│  APF-SA (kaçış): Simulated annealing kurtarması             │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              RECOVERY / GUIDANCE LAYER                      │
│  - L1 Lateral Guidance                                      │
│  - Path Tracking & Waypoint Following                       │
│  - State Machine (idle, avoidance, recovery)                │
└─────────────────────────────────────────────────────────────┘
```

### 10.2 Algoritmalar Kıyaslaması

| Algoritma | Risk Tipi | Mod | Özellikleri |
|-----------|-----------|-----|------------|
| **THETA*** | Statik | Global | Any-angle, kinematik |
| **D* Lite** | Statik/Dinamik | Global | Optimal replanning |
| **Gaussian PRM** | Statik | Global | Prob. sampling, engel yakın |
| **CTGA** | Dinamik | Local | Daire kaçışı, faz kilit |
| **APF** | Dinamik | Local | Eliptik repülsyon, SA kaçış |
| **MANKA** | Dinamik | Local | CPA-drive, sapma + commit |
| **QVO** | Dinamik | Local | 3D hız engeli, düzlem sampling |
| **L1** | Takip | Recovery | Lateral guidance, yol takibi |

---

## 11. KAYNAKLAR & PARAMETRE TABLOSU

### 11.1 Tipik Konfigürasyon (examples/hybrid_ctga_apf_config.json)

```json
{
  "reference_speed_mps": 45.0,
  "max_bank_deg": 35.0,
  "detection_range_m": 1200.0,
  
  "tcpa_time_threshold_s": 60.0,
  "angle_switch_deg": 70.0,
  "phase_horizon_s": 60.0,
  "phase_samples": 24,
  
  "apf_lookahead_m": 400.0,
  "apf_goal_gain": 1.0,
  "apf_rep_gain": 18.0,
  "apf_influence_m": 800.0,
  
  "apf_rep_ellipse": {
    "long_axis_scale": 1.0,
    "lat_axis_scale": 0.7
  },
  
  "ctga_replan_interval_s": 5.0,
  "narrow_corridor_width_m": 320.0,
  "safety_extra_m": 60.0,
  
  "l1_distance_m": 180.0,
  
  "sa": {
    "temperature_init": 80.0,
    "temperature_min": 1.0,
    "cooling_rate": 0.92,
    "max_attempts": 30,
    "perturb_radius_m": 180.0,
    "perturb_decay": 0.85
  },
  
  "ctga_cost_weights": {
    "distance": 3.0,
    "other_obstacles": 1.5,
    "goal": 0.4
  }
}
```

### 11.2 Sonar/Sensör Modeli

- **Algılama Aralığı:** 1000m
- **Açı Çözünürlüğü:** 1° (300 demeti)
- **Faz Güncellemesi:** 10Hz
- **TCPA Eşiği:** 30-60s (dinamik risk)
- **d_CPA Eşiği:** $R_{self} + R_{obs} + 60m$ (sabit) + $100m$ (ek)

---

**Rapor Hazırlandı:** Path Planning UAV Projesi  
**Algoritma Yelpazesi:** Global (Theta*, D* Lite, Gaussian PRM) → Hiyerarşik (CTGA+APF) → Lokal (MANKA, QVO) → Kurtarma (L1)

