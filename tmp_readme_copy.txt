UAV Path Planning (3D)

Bu proje, 3B ortamda (10000 x 10000 x 5000) UAV yol planlamasÄ± iÃ§in PRM/Grid tabanlÄ± grafikler ve A*/Dijkstra/Theta* ailesi arama algoritmalarÄ± kullanÄ±r.

Ã–nemli: VarsayÄ±lan parametreler kaldÄ±rÄ±ldÄ±. TÃ¼m parametreler JSON dosyasÄ±ndan okunur. Ä°steÄŸe baÄŸlÄ± olarak CLI ile override edebilirsiniz.

KullanÄ±m
- Parametre dosyasÄ±: `examples/example_params.json`
- Ortam sÄ±nÄ±rlarÄ±: `run.py` iÃ§inde sabit 3B ortam (10000,10000,5000)

Ã‡alÄ±ÅŸtÄ±rma (Windows PowerShell):
```powershell
python .\run.py --params .\examples\example_params.json
```

PRM-Biased AyarlarÄ± (JSON):
- `optimization_algorithm`: "prm-biased"
- `prm_biased_width`: BaÅŸlangÄ±Ã§-hedef koridor geniÅŸliÄŸi (metre)
- `prm_biased_height`: Z ekseninde koridor yÃ¼ksekliÄŸi (metre)

TÃ¼m zorunlu parametreler JSON'da bulunmalÄ±dÄ±r. Eksik bir parametre olduÄŸunda uygulama hata verir.

