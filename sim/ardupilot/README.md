# ArduPilot SITL entegrasyonu

Bu klasor, yol planlayicinin urettiigi rotayi ArduPilot SITL ve Mission Planner'a tasimak icin gerekli adimlari ve scriptleri icerir. Tumu modulerdir; ana kutuphane koduna dokunmadan calisabilirsiniz.

## 1) Kurulum (WSL uzerinden)

1. WSL/Ubuntu acin ve depo kokune gidin: `cd /mnt/c/Users/PC_6585/Desktop/path_planning_uav`
2. Once scriptteki bagimliliklari kurun ve ArduPilot'u cekin:
   ```bash
   bash sim/ardupilot/setup_sitl.sh
   ```
   - ArduPilot `sim/ardupilot/ardupilot` altina klonlanir.
   - `Tools/environment_install/install-prereqs-ubuntu.sh` cagrilir; GCC, waf vb. kurulur.
   - Klon zaten varsa `git pull` + `git submodule update --init --recursive` yapilir.

Ek MAVLink bagimliligi gerekiyorsa (upload icin): `pip install -r sim/ardupilot/requirements-sitl.txt`

## 2) SITL calistirma

```bash
cd sim/ardupilot/ardupilot
python3 Tools/autotest/sim_vehicle.py -v ArduCopter --console --map --out=udp:0.0.0.0:14550
```

- `--out` bayragi planlayicinin/bridge scriptinin baglanacagi MAVLink 14550 UDP portunu acar.
- Model ve dunya ihtiyaciniza gore `-f` parametresi ekleyebilirsiniz (ornegin `-f gazebo-iris`).

## 3) Planlayici cikisini ArduPilot'a aktarma

1. Normal planlama calisini alin:
   ```bash
   python run.py --params examples/example_params.json --export_ardupilot true
   ```
   - Cikti dosyalari `sim/ardupilot/output/` altinda olusur:
     - `*_path.json` / `*.npy`: ENU ve donusturulmus geodetik nokta listesi.
     - `*_qgc.waypoints`: Mission Planner/QGroundControl ile acilabilir WPL 110 dosyasi.
2. Opsiyonel otomatik yukleme:
   ```bash
   python run.py --params examples/example_params.json --export_ardupilot true --ardupilot_upload true --ardupilot_endpoint udp:127.0.0.1:14550
   ```
   - `pymavlink` kuruluysa gorev direkt SITL'e yuklenir.

## 4) Mission Planner ile kullanma

- Mission Planner > Flight Plan > `Load WP` ile `sim/ardupilot/output/..._qgc.waypoints` dosyasini acin.
- Harita origin'i ile planlayici origin'i (JSON icindeki `ardupilot_origin_lat/ardupilot_origin_lon`) eslestiginden emin olun.
- Modu `AUTO` ya alin ve gorevi baslatin.

## Dosyalar

- `setup_sitl.sh`: WSL uzerinde ArduPilot klonlama ve ortam kurulum scripti.
- `run_sitl.sh`: Basit SITL baslatma ornegi (sim_vehicle.py cagirir).
- `requirements-sitl.txt`: MAVLink upload icin ek Python bagimliligi.
- `bridge.py`: Path -> MAVLink/WPL donusum kodu (planlayicidan cagrilir).
