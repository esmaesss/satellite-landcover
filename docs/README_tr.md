# Uydu görüntüsünden göreli yükseklik (DEM) ve izohips tahmini — model kısmı

CENG481 dönem projesi. Sentinel-2 L2A (B02, B03, B04, B08; 10 m) görüntüsünden her piksel için **göreli yükseklik**
(parça ortalaması çıkarılmış, metre) tahmin edilir. Etiket Copernicus GLO-30 DEM'dir. İzohipsler bu tahminden üretilir.

## Hızlı başlangıç

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_extra.py --out data/extra    # ham.zip'teki eksik/bozuk veriyi tamamlar
export PYTHONPATH=src
.venv/bin/python -m izohips.prepare        # hizalama + maskeler  -> data/processed
.venv/bin/python scripts/qa_alignment.py   # görüntü–DEM hizalama kontrolü
.venv/bin/python -m izohips.splits         # sızıntısız bölme + normalizasyon
.venv/bin/python -m izohips.patches        # sabit doğrulama / test parçaları (ekip sözleşmesi biçimi)
.venv/bin/python -m pytest -q tests        # 20 doğruluk testi
./scripts/run_queue.sh                     # tüm deneyler (eğitim + değerlendirme)
.venv/bin/python scripts/make_figures.py   # şekiller + reports/RESULTS.md
```

`data/raw_zip/ham` ekibin ham arşividir ve **hiç değiştirilmez**. Ham arşivde bulunan sorunlar ve çözümleri:
`reports/DATA_QA.md`.

## Klasörler

| Yol | İçerik |
|---|---|
| `src/izohips/config.py` | sahneler, yollar, sabitler (tek doğruluk kaynağı) |
| `src/izohips/prepare.py` | DEM ve WorldCover'ı her karonun 10 m ızgarasına hizalar, maske bitlerini yazar |
| `src/izohips/splits.py` | dünya koordinatlarında bölme, 2,56 km tampon, normalizasyon istatistikleri |
| `src/izohips/patches.py` | `data/patches/{val,test}/` → `girdi.npy`, `hedef.npy`, `mutlak.npy`, `maske.npy`, `wc.npy`, `konum.csv` |
| `src/izohips/dataset.py` | eğitimde rastgele 256×256 kesit (memmap), sabit parça yükleyici |
| `src/izohips/models.py` | sıfır taban, kayan pencereli MLP, basit CNN, U-Net (ImageNet, kanal sırası düzeltilmiş) |
| `src/izohips/losses.py` | maskeli, parça-merkezli L1 + normalize eğim kaybı; Laplace NLL (belirsizlik) |
| `src/izohips/metrics.py` | MAE/RMSE (10 m ve 30 m), Spearman, yön doğruluğu, eğim ve bakı hatası |
| `src/izohips/train.py` | eğitim (devam ettirme, en iyi model, erken durdurma, deney tablosu) |
| `src/izohips/evaluate.py` | test metrikleri: genel, arazi tipi, orman hariç, arazi örtüsü, kalibrasyon |
| `src/izohips/infer.py` | büyük alan tahmini, pencere ofsetlerinin en küçük kareler ile eşitlenmesi → GeoTIFF |
| `runs/<deney>/` | `config.json`, `history.csv`, `best.pt`, `eval_val/`, `eval_test/` |
| `runs/experiments.csv` | tüm deneylerin tohum, ayar ve sonuç tablosu |

## Kişi C ve D için arayüz

```bash
PYTHONPATH=src .venv/bin/python -m izohips.infer --run unet_r34_unc --scene sug_0912 \
    --row 2000 --col 1000 --size 2048 --out tahmin.tif
```

Çıktı: tek kanallı float32 GeoTIFF, EPSG:32636, 10 m, değerler göreli yükseklik (m). Belirsizlik modeliyle ayrıca
`tahmin_uncertainty.tif` (Laplace ölçeği b, m) yazılır. İzohips aralığı doğrulama MAE'sinin en az iki katı seçilmelidir.
Mutlak rakam gerekiyorsa `--anchor_dem` ortalamayı GLO-30'dan alır (yalnız demo, raporda belirtilmeli).

## Önemli tasarım kararları

* Kanallar ağa **R, G, B, NIR** sırasıyla verilir (ImageNet ağırlıkları RGB'dir); NIR'ın ilk katman filtresi RGB
  filtrelerinin ortalamasıdır. Test: `test_first_conv_matches_imagenet_rgb`.
* Kayıp boyutsuzdur: yükseklik terimi σ_h = 80,2 m'ye, eğim terimi σ_g = 1,72 m'ye bölünür.
* Döndürme/çevirme artırması yoktur (güneş yönü eğim ipucudur); etkisi `ab_rot` ablasyonuyla ölçülür.
* Tüm metrikler test karosunda; arazi tipine göre (relief std eşikleri 19,1 m / 59,9 m) ve orman hariç ayrı.
