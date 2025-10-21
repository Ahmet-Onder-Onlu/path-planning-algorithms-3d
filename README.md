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

