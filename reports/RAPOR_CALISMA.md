# Çalışma raporu: model eğitimi (Kişi B), 23–24 Aralık 2026

*Hazırlayan: Claude, Esma Çalış adına. Bu rapor yapılan her işi, denenen her şeyi, sonuçları ve dürüst zayıf noktaları anlatır.
Araştırma bulguları ayrı bir dosyadadır: `reports/ARASTIRMA_RAPORU.md`. Veri kalitesi ayrıntıları: `reports/DATA_QA.md`.*

<!-- DURUM -->

---

## 0. Kısa özet

<!-- OZET -->

---

## 1. Görev ve hedef tanımı

* **Girdi:** Sentinel-2 L2A, bantlar B02 (mavi), B03 (yeşil), B04 (kırmızı), B08 (yakın kızılötesi), 10 m.
* **Çıktı:** Her piksel için **göreli yükseklik** (metre): 256×256 parçanın (2,56 km) yükseklik ortalaması çıkarılmış hali.
  Mutlak yükseklik tek görüntüden öğrenilemez (aynı görüntü 300 m'de de 1.500 m'de de olabilir); göreli yükseklik
  izohips için yeterlidir.
* **Etiket:** Copernicus GLO-30 DEM (30 m), Sentinel-2'nin 10 m ızgarasına çift doğrusal enterpolasyonla hizalandı.
* **Bölge:** Konya (36SVG), Karaman/Ereğli (36SWG), Mut (36SWF) eğitim; **Beyşehir (36SUG) bağımsız test**.

## 2. Adım adım yapılanlar

### Adım 1: Proje belgelerinin incelenmesi
Üç PDF (proje raporu, kılavuz, öneri) satır satır okundu ve 22 maddelik teknik inceleme belgesi çıkarıldı
(`docs/model_egitimi_teknik_inceleme.pdf`; her madde KRİTİK / ÖNEMLİ / ÖNERİ / ÖNEMSİZ olarak işaretli). En önemli bulgular:
eğim kaybının ölçek sorunu, karo örtüşmesinden doğan test sızıntısı riski, U-Net ilk katmanının kanal sırası hatası.

### Adım 2: Ham verinin denetimi (`ham.zip`)
Arşiv `data/raw_zip/ham/` altına açıldı ve **hiç değiştirilmedi**. Kodla yapılan kontrollerde 5 ciddi sorun bulundu
(ayrıntı: `reports/DATA_QA.md`):

| Sorun | Çözüm |
|---|---|
| 36SVG/B03.tif bozuk: 484 bloğun 484'ü okunamıyor | Aynı sahne Planetary Computer'dan indirildi; sağlam önizleme katmanıyla karşılaştırıldı: korelasyon 1,00000, fark 0 |
| 36SWG/36SWF sahneleri şerit kenarında: geçerli piksel %15,5 / %6,0 | Aynı mevsimden (11 Eylül 2025, bulut %0) tam sahneler eklendi; 17 Eylül sahneleri ikinci tarih olarak tutuldu |
| Test karosu 36SUG yok | 12 Eylül 2025 sahnesi eklendi (36SVG ile aynı uydu geçişi) |
| DEM kapsamı eksik | 6 GLO-30 karosu eklendi |
| Bulut/su maskesi (SCL) yok | SCL bantları ve ESA WorldCover 2021 eklendi |

Araç: `scripts/download_extra.py` (pystac-client + planetary-computer; boyutu HEAD isteğiyle doğrulayan, `.part` dosyasıyla
yarıda kalmaya dayanıklı indirme).

### Adım 3: Hizalama ve maskeler (`src/izohips/prepare.py`)
* DEM ve WorldCover karoları `rasterio.merge` ile birleştirilip her MGRS karosunun 10 m ızgarasına `rasterio.warp.reproject`
  ile taşındı (DEM: bilinear, WorldCover: nearest).
* Görüntüler uint16 memmap olarak yazıldı (sahne başına 4×10980² ≈ 0,96 GB); eğitim diskten rastgele kesit okur, RAM 7 GB'a sığar.
* Her piksel için bit bayrakları: görüntü var, DEM var, bulut/gölge/kar (SCL 0,1,3,8,9,10,11), su (SCL 6 veya WorldCover 80),
  ağaç (WorldCover 10), yapı (WorldCover 50). Bellek taşmasını önlemek için uint8 aritmetiği.
* **Hizalama kontrolü** (`scripts/qa_alignment.py`): DEM'den sahnenin gerçek güneş açısıyla kabartma üretilip görüntüyle
  ±3 piksel kaydırarak korelasyon arandı. Kaymalar ≤ 1 piksel ve yönü tutarsız → düzeltme gerekmedi. (Bu betikte bir işaret
  hatası buldum ve düzelttim: `cos(az − aspect)`.)

### Adım 4: Sızıntısız bölme (`src/izohips/splits.py`)
* **Test:** 36SUG'nin x < 397.400 m kısmı (eğitim karolarının 2,56 km batısı). Karolar ~9,8 km örtüştüğü için örtüşme şeridi
  testten çıkarıldı. **1.453 test parçası.**
* **Doğrulama:** 20,48 km'lik dünya ızgarasından, relief üçlülerine göre katmanlı seçilmiş 11 hücre. **690 parça.**
* **Eğitim:** kalan alan, doğrulama hücreleri etrafında 2,56 km tampon. Eğitim kesitleri ≥ %90 kullanılabilir ve tamamen
  eğitim etiketli konumlardan, her adımda rastgele seçilir (**1.026.373 olası konum**, 16 piksellik kafes + titreşim).
* Normalizasyon istatistikleri **yalnız eğitim piksellerinden**: bant ortalama/std, σ_h = 80,15 m, σ_g = 1,72 m.
* **Bellek hatası ve düzeltmesi:** ilk sürüm ~9 bin parçanın tüm piksellerini float64 toplayıp 13 GB'ı aştı ve süreç öldü;
  rastgele alt örneklemeye (600 kesit × 4.096 piksel/sahne) çevrildi.

### Adım 5: Sabit doğrulama/test parçaları (`src/izohips/patches.py`)
Ekip sözleşmesindeki biçim: `girdi.npy` (float16, normalize), `hedef.npy` (göreli, m), `mutlak.npy`, `maske.npy`, `wc.npy`,
`konum.csv`. Her parçaya arazi sınıfı (relief std eşikleri 19,06 m / 59,91 m, eğitim kesitlerinin %33/%67'lik dilimleri) ve
ağaç oranı yazıldı.

**Önemli bulgu:** test karosu doğrulamadan çok daha zor: parça relief medyanı **97 m (test) vs 29 m (doğrulama)**, test
parçalarının **%85'i ormanlık** (≥ %10 ağaç). Bu nedenle sonuçlar arazi tipine göre ve orman hariç ayrıca raporlanıyor.

### Adım 6: Modeller (`src/izohips/models.py`)
| Model | Açıklama | Parametre |
|---|---|---|
| `zero` | her yerde 0 tahmini (göreli hedefte "düz arazi" tabanı) | 0 |
| `mlp` | 15×15 pencereli piksel MLP'si (kayan pencere, evrişim olarak verimli uygulanmış) | |
| `cnn` | 3 havuzlamalı basit CNN, ×8 yukarı örnekleme | |
| `unet` | segmentation_models_pytorch U-Net, ResNet34 ImageNet kodlayıcı, scSE dikkat | 24,4 M |

**Bulunan ve düzeltilen kütüphane tuzağı:** smp, 4 kanal istendiğinde ImageNet ilk katman ağırlıklarını
`[R, G, B, R]·3/4` olarak çoğaltıyor. Bizim kanal sırası B02, B03, B04, B08 (B, G, R, NIR) olduğu için mavi bant "kırmızı"
filtreyle işlenirdi. Çözüm: girdi R, G, B, NIR sırasına çevrildi, ağırlıklar orijinal RGB filtrelere geri yüklendi, NIR
filtresi RGB filtrelerinin ortalaması yapıldı. Birim testi: `test_first_conv_matches_imagenet_rgb`.

### Adım 7: Kayıp fonksiyonu (`src/izohips/losses.py`)
`L = |p − t| / σ_h  +  λ · |∇p − ∇t| / σ_g`
* Tahmin, maskeli piksellerde ortalaması sıfır olacak şekilde merkezlenir (hedef de öyle): ağ ofset öğrenmek zorunda kalmaz.
* İki terim de boyutsuz ve O(1) büyüklükte. Orijinal planda eğim terimi metre cinsindendi; σ_h/σ_g ≈ 46 olduğu için
  pratikte etkisiz kalacaktı (inceleme belgesi madde 4).
* Seçenekler: Laplace NLL ile **belirsizlik** (2. çıkış kanalı log b; Kendall & Gal 2017), **ölçekten bağımsız** sürüm,
  **çok ölçekli eğim eşleştirme** (MiDaS, Ranftl ve ark. 2022, Eq. 11).

### Adım 8: Metrikler (`src/izohips/metrics.py`)
* MAE, RMSE (10 m) ve 30 m'de (3×3 ortalama; etiketin gerçek çözünürlüğü).
* **Spearman** (sıralama) ve Pearson korelasyonu: şekil doğru mu?
* **Yön doğruluğu:** 3 ve 10 piksel aralıklı piksel çiftlerinde "hangisi yüksek" sorusunun doğru yanıt oranı;
  |Δh| < 1 m çiftleri atlanır, şans düzeyi 0,5.
* **Eğim hatası (°)** ve **bakı hatası (°)** 30 m'de (bakı yalnız eğim > 2° olan yerlerde): izohips kalitesinin doğrudan ölçüsü.
* Tüm metrikler arazi tipine göre, orman hariç ve WorldCover sınıfına göre ayrıca.

### Adım 9: Eğitim döngüsü (`src/izohips/train.py`)
AdamW (lr 3e-4, ağırlık çürümesi 1e-4), ısınma + kosinüs öğrenme oranı, bf16 otomatik karışık hassasiyet, `channels_last`
bellek düzeni (**ölçülen hızlanma %13**: 5,08 → 5,75 adım/s), gradyan kırpma 5, doğrulama MAE'sine göre en iyi model ve erken
durdurma. Kontrol noktaları **atomik** yazılır (geçici dosya + `os.replace`): okunurken yarım dosya olmaz. `last.pt` ile kaldığı
yerden devam. Her deney `runs/experiments.csv`'ye tüm ayarları ve tohumuyla eklenir.

Veri artırma: fotometrik (kazanç U(0,9; 1,1), ofset N(0; 0,1)). Döndürme/çevirme **yok** (güneş yönü eğim ipucudur; etkisi
`ab_rot` ablasyonuyla ölçülüyor).

### Adım 10: Değerlendirme ve genlik kalibrasyonu (`src/izohips/evaluate.py`)
* Sabit parçalarda **fp32** tahmin (eğitimdeki bf16 değil).
* **Genlik kalibrasyonu:** L1 kaybı belirsiz bölgelerde tahmin genliğini küçültür. `min_s Σ|s·p − t|` çözümü ağırlıklı medyandır;
  **yalnız doğrulamada** hesaplanıp teste aynen uygulanır. Raporda ham ve kalibre sonuçlar ayrı verilir.
* Belirsizlik kalibrasyonu: tahmin edilen b dilimlerine göre gerçek hata ve %90 aralığın kapsama oranı.

### Adım 11: Büyük alan tahmini (`src/izohips/infer.py`)
256'lık pencereler, 128 adım. Her pencere kendi ortalamasına göre tahmin ettiği için pencereler arasındaki bilinmeyen ofsetler,
örtüşme bölgelerindeki farklardan kurulan seyrek doğrusal sistemle (`scipy.sparse.linalg.lsqr`, toplam sıfır koşulu) birlikte
çözülür; sonra Hann ağırlığıyla harmanlanır → dikişsiz GeoTIFF. Birim testi bu adımı doğrularken tanı metriğinde bir işaret
hatası buldum ve düzelttim.

### Adım 12: Testler (`tests/test_core.py`)
<!-- TESTLER -->

## 3. Deneyler ve sonuçlar

<!-- SONUCLAR -->

## 4. Gece yaşanan sorunlar (dürüstçe)

1. **GPU çakışması:** Ana eğitim sürerken GPU'da ikinci bir hata ayıklama değerlendirmesi çalıştırdım; CUDA iki kez
   "unknown error" verip eğitimi düşürdü (6 GB GPU). Kayıp yok: `last.pt`'den devam edildi. Ders: aynı anda tek GPU işi;
   kuyruk betiği artık hata durumunda 3 kez yeniden deniyor ve kontrol noktaları atomik.
2. **Bilgisayar uykuya geçti, eğitim ~8,8 saat durdu.** Windows olay günlüğü (Kernel-Power 42 ve 187): sistem 23:14:17'de
   uykuya alınmış; uykuyu Windows'un zamanlayıcısı değil **`AsusOptimization.exe`** (MyASUS / ASUS kısayol servisi)
   `SetSuspendState` API'siyle istemiş. Uyanma 07:59. Windows ayarları zaten "uyuma" durumundaydı (kapak: hiçbir şey yapma;
   bekleme: 0). Eğitim kaybolmadı, uyanınca kaldığı yerden sürdü; ama gece planlanan deneylerin çoğu sabaha yetişmedi.
   Önlem: Windows'a "sistem gerekli" isteği gönderen küçük bir arka plan süreci başlattım. ASUS servisinin doğrudan uyku
   komutunu bu engelleyemez. Kalıcı çözüm için MyASUS'ta pil/akıllı uyku özelliklerine bakılmalı veya bilgisayar prizde,
   kapak açık bırakılmalı.
3. **Güç ayarı değişikliği (izinle):** pilde bekleme süresi 180 sn → 0 yapıldı. Geri almak için:
   `powercfg /change standby-timeout-dc 3` (dakika).

## 5. Dürüst zayıf noktalar ve geliştirilmesi gerekenler

<!-- ZAYIF -->

## 6. Kullanılan araçlar

Python 3, PyTorch 2.6 (CUDA 12.4), segmentation-models-pytorch 0.6, rasterio 1.4, NumPy 2.2, SciPy (lsqr, cKDTree,
ndimage), pandas, matplotlib, pystac-client + planetary-computer, pytest. Donanım: RTX 4050 (6 GB), WSL2, 7 GB RAM.
Tüm sürümler `requirements.txt` içinde sabit.

## 7. Nasıl yeniden üretilir

```bash
.venv/bin/python scripts/download_extra.py --out data/extra
export PYTHONPATH=src
.venv/bin/python -m izohips.prepare && .venv/bin/python scripts/qa_alignment.py
.venv/bin/python -m izohips.splits && .venv/bin/python -m izohips.patches
.venv/bin/python -m pytest -q tests
./scripts/run_queue.sh            # tüm deneyler; yarıda kalırsa tekrar çalıştırın, biten deneyleri atlar
.venv/bin/python scripts/make_figures.py
```
