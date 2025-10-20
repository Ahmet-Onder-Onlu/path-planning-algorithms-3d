UAV Path Planning (3D)

Bu proje, 3B ortamda (10000 x 10000 x 5000) UAV yol planlaması için PRM/Grid tabanlı grafikler ve A*/Dijkstra/Theta* ailesi arama algoritmaları kullanır.

Önemli: Varsayılan parametreler kaldırıldı. Tüm parametreler JSON dosyasından okunur. İsteğe bağlı olarak CLI ile override edebilirsiniz.

Kullanım
- Parametre dosyası: `examples/example_params.json`
- Ortam sınırları: `run.py` içinde sabit 3B ortam (10000,10000,5000)

Çalıştırma (Windows PowerShell):
```powershell
python .\run.py --params .\examples\example_params.json
```

PRM-Biased Ayarları (JSON):
- `optimization_algorithm`: "prm-biased"
- `prm_biased_width`: Başlangıç-hedef koridor genişliği (metre)
- `prm_biased_height`: Z ekseninde koridor yüksekliği (metre)

Tüm zorunlu parametreler JSON'da bulunmalıdır. Eksik bir parametre olduğunda uygulama hata verir.

