# Çalışma raporu: model eğitimi (Kişi B), 23–24 Aralık 2026

*Hazırlayan: Claude, Esma Çalış adına. Bu rapor yapılan her işi, denenen her şeyi, sonuçları ve dürüst zayıf noktaları anlatır.
Araştırma bulguları ayrı bir dosyadadır: `reports/ARASTIRMA_RAPORU.md`. Veri kalitesi ayrıntıları: `reports/DATA_QA.md`.*

> **Durum (24 Aralık 2026, 22:30):** Tüm deneyler tamamlandı: 2 ana model, 2 temel model, 7 ablasyon, kalibrasyon ve
> izohips demosu. 20 testin tamamı geçiyor. Tüm sayılar
> `runs/*/eval_*/metrics.json` dosyalarından alınmıştır ve `scripts/make_figures.py` ile yeniden üretilebilir.

---

## 0. Kısa özet

* **Görev:** Tek Sentinel-2 görüntüsünden (4 bant, 10 m) göreli yükseklik haritası ve izohips üretmek.
* **En iyi model:** U-Net + ResNet34 (ImageNet), 24,6 M parametre. **Eğitimde hiç görülmeyen Beyşehir test karosunda**
  (1.453 parça, 2,56 km × 2,56 km):

  | Metrik | Sıfır tahmin (taban) | **U-Net** | İyileşme |
  |---|---|---|---|
  | MAE | 87,4 m | **31,5 m** | −%64 |
  | RMSE | 105,6 m | **39,4 m** | −%63 |
  | Eğim hatası | 15,8° | **4,8°** | −%70 |
  | Bakı hatası | 93,8° | **31,9°** | −%66 |
  | Spearman (şekil) | — | **0,86** | |
  | Yön doğruluğu (şans 0,5) | 0,5 | **0,84** | |

  Dağlık arazide Spearman **0,93**; orman dışı parçalarda MAE **22,7 m**.
* **30,7 km × 30,7 km demo haritası:** gölgeli kabartma gerçeğine çok benziyor, yerel ayrıntı korelasyonu **r = 0,939**.
  2,56 km'den büyük bölgesel eğilim tek görüntüden öğrenilemiyor. Bu eğilim kaba bir DEM'den alınıp ayrıntı modelden
  gelince MAE **23,5 m**; yalnız kaba DEM ile 68,7 m.
* **Belirsizlik modeli:** her piksel için hata ölçeği b üretiyor. Ham hali fazla kendinden emin (%90 aralık %75 kapsıyor).
  Doğrulamada bulunan tek katsayıyla (×1,83) testte **%94,5** kapsama elde edildi.
* **Veri:** Ham arşivde 5 ciddi sorun bulundu ve düzeltildi (bozuk bant, eksik test karosu, eksik DEM, eksik maske,
  şerit kenarı sahneler).
* **Doğruluk güvencesi:** Mekânsal sızıntısız bölme ve 20 otomatik test (sızıntı, kayıp, metrik, birleştirme, kalibrasyon).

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
  Not: titreşim (0–15 piksel) kesiti doğrulanmış pencerenin en fazla 150 m dışına, tampon bölgeye taşıyabilir. Doğrulama
  ve test piksellerine hiçbir zaman değmez (test edildi); etkin ayrım mesafesi en az 2,41 km'dir.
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
| `mlp` | 15×15 pencereli piksel MLP'si (kayan pencere, evrişim olarak verimli uygulanmış) | 0,30 M |
| `cnn` | 3 havuzlamalı basit CNN, ×8 yukarı örnekleme | 1,39 M |
| `unet` | segmentation_models_pytorch U-Net, ResNet34 ImageNet kodlayıcı, scSE dikkat | 24,4 M |

**Bulunan ve düzeltilen kütüphane tuzağı:** smp, 4 kanal istendiğinde ImageNet ilk katman ağırlıklarını
`[R, G, B, R]·3/4` olarak çoğaltıyor. Bizim kanal sırası B02, B03, B04, B08 (B, G, R, NIR) olduğu için mavi bant "kırmızı"
filtreyle işlenirdi. Çözüm: girdi R, G, B, NIR sırasına çevrildi, ağırlıklar orijinal RGB filtrelere geri yüklendi, NIR
filtresi RGB filtrelerinin ortalaması yapıldı (dört kanalın toplam etkisi üç kanallı girdiyle aynı kalsın diye hepsi 3/4
ölçeğinde tutuldu). Birim testi: `test_first_conv_matches_imagenet_rgb`.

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
`PYTHONPATH=src .venv/bin/python -m pytest -q tests` komutuyla çalışan **20 test** (17 test fonksiyonu; model boyutu testi 4 model için ayrı ayrı çalışır):

| Test | Neyi garanti eder |
|---|---|
| `test_loss_zero_for_perfect_prediction_up_to_offset` | Tahmin hedefe sabit bir sayı eklenmiş hali ise kayıp 0 (göreli hedef doğru uygulanıyor) |
| `test_gradient_loss_value` | Eğim kaybı elle hesaplanan değere eşit |
| `test_mask_excludes_pixels` | Maskeli (bulut/su) pikseller kaybı hiç etkilemiyor |
| `test_laplace_loss_finite_and_uncertainty_used` | Belirsizlik kaybı aşırı değerlerde sonlu |
| `test_multiscale_grad_*` | Çok ölçekli eğim kaybı K=1'de eskisiyle birebir aynı, büyük ölçekli hatayı yakalıyor |
| `test_models_shape` (×4) | Dört modelin çıktı boyutu doğru |
| `test_first_conv_matches_imagenet_rgb` | U-Net ilk katmanı ImageNet RGB filtreleriyle aynı (kanal sırası hatası yok) |
| `test_metrics_perfect_and_inverted` | Mükemmel tahminde hata 0 / korelasyon 1; ters tahminde yön doğruluğu 0 |
| `test_direction_accuracy_skips_flat_pairs` | Yön doğruluğu düz çiftleri sayımdan çıkarıyor |
| `test_slope_error_ignores_blocks_next_to_masked_pixels` | Göl/bulut kenarında eğim hatası maskeli komşudan bozulmuyor (eski kodun hatasını yakalar) |
| `test_no_train_pixel_near_val_or_test_in_world_coordinates` | Dünya koordinatlarında hiçbir eğitim pikseli doğrulama/test pikselinin 2.560 m yakınında değil |
| `test_training_crops_never_touch_val_or_test` | Rastgele eğitim kesitleri hiçbir zaman doğrulama/test piksellerine değmiyor |
| `test_fixed_patches_targets_centred` | Sabit parçaların hedef ortalaması 0 |
| `test_l1_scale_recovers_amplitude` | Genlik kalibrasyonu bilinen katsayıyı aykırı değerlere rağmen buluyor |
| `test_uncertainty_factor_restores_nominal_coverage` | Belirsizlik kalibrasyonu bilinen fazla güveni düzeltiyor, kapsama %90 |
| `test_sliding_window_stitching_*` | Büyük alan birleştirmesi dikişsiz, 1 mm'den küçük hata |
| `test_experiment_table_stays_rectangular_*` | Deney tablosu yeni ayar eklense de bozulmuyor |

## 3. Deneyler ve sonuçlar

### 3.1 Sağlık kontrolleri
* **Sıfır taban:** doğrulama MAE 42,35 m, test MAE 87,38 m (test karosu çok daha engebeli).
* **20 parçaya aşırı öğrenme:** veri kaybı 0,36 → 0,04, eğim kaybı 2,2 → 0,22. Model ve kayıp öğrenebiliyor.
* **Hizalama:** ≤ 1 piksel, düzeltme gerekmedi.

### 3.2 Ana model: U-Net ResNet34 (`runs/unet_r34`)
40 epoch planlandı. Erken durdurma 36. epoch'ta tetiklendi; en iyi model 26. epoch, doğrulama MAE **15,75 m**.
Öğrenme eğrisi: `reports/figures/fig1_ogrenme_egrileri.png`.

**Test (36SUG, 1.453 parça), arazi tipine göre:**

| Arazi | n | Relief std | MAE | Spearman | Yön doğr. | Eğim hatası |
|---|---|---|---|---|---|---|
| düz | 124 | 10,7 m | 8,64 m (sıfır: 8,51) | 0,42 | 0,66 | 1,80° (sıfır: 2,69°) |
| tepelik | 256 | 40,2 m | 17,78 m (sıfır: 31,77) | 0,80 | 0,80 | 3,55° (sıfır: 8,68°) |
| dağlık | 1.073 | 132,2 m | 37,39 m (sıfır: 109,76) | 0,93 | 0,87 | 5,39° (sıfır: 18,93°) |
| **orman hariç** | 220 | 67,1 m | 22,68 m (sıfır: 55,23) | 0,74 | 0,79 | 3,37° (sıfır: 10,75°) |
| **tümü** | 1.453 | | **31,48 m** (sıfır: 87,38) | **0,86** | **0,84** | **4,76°** (sıfır: 15,74°) |

**Arazi örtüsüne göre MAE (WorldCover, test):** sulak alan 7,1 m · tarım 11,7 m · yapılaşma 13,4 m · çayır 32,0 m ·
ağaç 33,8 m · çalılık 37,4 m · çıplak/seyrek 46,8 m. Tarım alanları düz olduğundan kolay; çıplak alanlar burada genelde
yüksek dağ sırtları.

**Genlik kalibrasyonu:** doğrulamadan bulunan katsayı ×1,032 (çok küçük; model genliği zaten iyi öğrenmiş).
Test MAE 31,48 → 31,20 m, eğim 4,76° → 4,69°.

**Doğrulama ve test farkı:** Doğrulama MAE'si 15,75 m, test MAE'si 31,48 m. Bu fark aşırı öğrenme değil, arazi farkıdır:
testte parça relief medyanı 97 m, doğrulamada 29 m. Aynı arazi tipinde karşılaştırınca fark küçük (dağlık: doğrulama
26,5 m, test 37,4 m; tepelik: 14,9 m ve 17,8 m). Kalan fark testin %85 ormanlık olmasından geliyor.

### 3.3 Belirsizlik modeli (`runs/unet_r34_unc`)
Aynı mimari, ikinci çıkış kanalı log b, Laplace NLL kaybı, 25 epoch (zaman kısıtı nedeniyle ana modelden kısa).
* **Doğruluk:** test MAE 36,82 m, Spearman 0,83, eğim 5,67°; ana modelden biraz kötü. Bunun iki nedeni var: daha az epoch
  ve NLL kaybının zor piksellere daha az ağırlık vermesi (Kendall & Gal 2017'deki "öğrenilen zayıflatma"nın bilinen bedeli).
* **Belirsizlik kalitesi:** b ile gerçek hata arasındaki korelasyon 0,50. Model nerede yanılacağını biliyor.
* **Kalibrasyon:** ham %90 aralık testte yalnız %75,4 kapsıyor (fazla güven). Doğrulamada tek katsayı bulundu
  (k = 1,825, yani b'nin 0,9-kantili ölçütü). Teste aynen uygulanınca **%90 kapsama %94,5, %50 kapsama %49,0**; dilim
  bazında tahmin edilen ve gerçek hata %10 içinde (`reports/figures/fig5_kalibrasyon.png`). Bu, sınıflandırmadaki
  "temperature scaling" yönteminin regresyon karşılığıdır.

### 3.4 Büyük alan izohips demosu (`reports/figures/fig7_izohips_demo.png`)
Test bölgesinde 30,7 km × 30,7 km (3.072 × 3.072 piksel) alan, 529 pencere, en küçük kareler ofset eşitlemesi.
* Tahmin ile GLO-30'un gölgeli kabartmaları görsel olarak çok benzer: sırtlar, vadiler ve drenaj ağı yerinde.
* **Yerel ayrıntı (2,56 km altı) korelasyonu: r = 0,939.**
* Alanın tamamına göre MAE 242 m. Bu büyük hata **bölgesel eğilimden** geliyor (alan içindeki relief std'si 556 m). Model
  yalnız 2,56 km pencere içindeki göreli yüksekliği bilir; 30 km ölçeğindeki eğilim tek görüntüden çıkarılamaz.
* **Pratik çözüm:** 2,56 km çözünürlüklü kaba bir DEM (veya birkaç yükseklik noktası) eğilimi verir, model ayrıntıyı.
  Böylece MAE **23,5 m**; yalnız kaba DEM ile 68,7 m. Model ayrıntı hatasını %66 azaltıyor.
* 7,7 km'lik yakın planda 50 m aralıklı gerçek ve tahmin izohipsleri büyük ölçüde üst üste.

### 3.5 Model karşılaştırması

| Model | Parametre | Görüş alanı | Epoch | Test MAE | Spearman | Yön doğr. | Eğim hatası | Bakı hatası |
|---|---|---|---|---|---|---|---|---|
| Sıfır tahmin | 0 | — | — | 87,38 m | — | 0,5 | 15,74° | 93,8° |
| Piksel MLP (15×15) | 0,30 M | 150 m | 10 | 86,89 m | 0,23 | 0,59 | 13,62° | 74,2° |
| Basit CNN | 1,39 M | 1,48 km (148 piksel, ölçüldü) | 10 | 62,90 m | 0,63 | 0,75 | 6,80° | 46,3° |
| **U-Net ResNet34** | 24,6 M | tüm parça (2,56 km) | 36 (erken durdu) | **31,48 m** | **0,86** | **0,84** | **4,76°** | **31,9°** |

* **MLP:** her piksele yalnız 150 m'lik komşuluktan bakar. Hedef, pikselin 2,56 km'lik parça ortalamasına göre
  yüksekliği olduğundan bu bilgi yetersizdir. Metre hatası sıfır tahminle aynı kalır, ama yerel şekli zayıf da olsa öğrenir
  (yön 0,59, eğim hatası 15,7° → 13,6°). Genliği çok küçüktür; doğrulamadan bulunan katsayı ×4,4 çıkar.
* **CNN:** görüş alanı 1,48 km'ye çıkınca (gradyan yöntemiyle ölçüldü) hata 63 m'ye düşer.
* **U-Net:** kodlayıcı–çözücü yapısı ve atlama bağlantılarıyla parçanın tamamını görür, ImageNet ön eğitiminden ve çok
  daha derin bir yapıdan da yararlanır. Hata 31,5 m'ye iner.
* **Sonuç:** Yerel doku tek başına yetmez (MLP); model yükseltinin vadi mi sırt mı olduğunu çevresindeki drenaj ağından ve
  gölge düzeninden çıkarır. MLP'den CNN'e geçişteki kazancın ana kaynağı geniş bağlamdır. CNN'den U-Net'e geçişte ise
  bağlam farkı küçüktür (1,5 km'ye karşı 2,56 km); kazanç ön eğitim, derinlik ve atlama bağlantılarından gelir. Ön eğitimin
  tek başına etkisi `ab_scratch` ablasyonunda ölçülüyor.
* **Adillik notu:** temel modeller zaman kısıtı nedeniyle 10 epoch eğitildi, U-Net 36 epoch. Ancak MLP'nin doğrulama
  hatası 10 epoch boyunca hiç değişmedi (42,3 → 42,2 m). CNN'inki 41,2 → 32,1 m oldu ve hâlâ yavaş iniyordu; daha uzun
  eğitimle CNN biraz daha iyileşebilir, ama U-Net ile arasındaki 2 kat fark kapanmaz.

### 3.6 Ablasyonlar: her tasarım kararı ölçüldü
Her ablasyon referansla (`ab_ref`: U-Net ResNet34, aynı ayarlar) **aynı bütçede** (8 epoch × 500 adım) eğitildi ve yalnız bir
şey değiştirildi. Şekil: `reports/figures/fig3_ablasyon.png`. Tablo: `reports/RESULTS.md`.

| Deney | Değişen | Doğr. MAE | Test MAE | Test Spearman | Test yön | Test eğim | Yorum |
|---|---|---|---|---|---|---|---|
| `ab_ref` | — | 19,13 m | 42,95 m | 0,783 | 0,797 | 5,73° | referans |
| `ab_scratch` | ImageNet ön eğitimi yok | 36,07 m | **69,28 m** | 0,512 | 0,707 | 7,87° | **en büyük etki**: ön eğitim şart |
| `ab_rot` | döndürme/çevirme artırması | 24,22 m | 49,28 m | 0,739 | 0,744 | 7,15° | zararlı: güneş yönü ipucunu bozuyor |
| `ab_lam0` | eğim kaybı yok (λ = 0) | 21,54 m | 44,83 m | 0,761 | 0,749 | 6,89° | eğim kaybı şekli belirgin iyileştiriyor |
| `ab_rgb` | NIR bandı yok | 20,14 m | 44,32 m | 0,768 | 0,780 | 6,16° | NIR orta düzeyde katkı sağlıyor |
| `ab_scaleinv` | ölçekten bağımsız kayıp | 21,07 m | 44,91 m | 0,767 | 0,790 | 5,80° | fayda yok |
| `ab_msgrad` | çok ölçekli eğim (K = 4, MiDaS) | 20,45 m | 41,67 m | 0,797 | 0,797 | 5,94° | karışık: testte MAE −1,3 m, doğrulamada +1,3 m |

**Sonuçlar:**
1. **ImageNet ön eğitimi en kritik bileşen** (test MAE +%61, doğrulama +%89 kötüleşiyor). CNN ile U-Net arasındaki
   farkın büyük kısmını da bu açıklıyor.
2. **Döndürme/çevirme artırması zararlı** (test MAE +6,3 m, yön doğruluğu 0,80 → 0,74). Sentinel-2 her zaman aynı saatte
   geçtiği için güneş hep güney-güneydoğudan gelir. Görüntüyü döndürmek gölgeleri fiziksel olarak imkânsız yönlere çevirir.
   Projenin baştan aldığı "döndürme yok" kararı doğrulandı. Leyva ve ark. (2026) çevirme kullanmıştı.
3. **Normalize eğim kaybı izohips kalitesini artırıyor:** eğim hatası %20, bakı hatası %18 kötüleşiyor, yön doğruluğu
   0,80'den 0,75'e düşüyor. Leyva ve ark. (2026) gradyan kaybından fayda görmemişti; muhtemel fark, bizim iki terimi
   σ_h ve σ_g ile aynı ölçeğe getirmemiz (inceleme belgesi madde 4).
4. **NIR bandı** doğrulamada ve testte aynı yönde küçük bir katkı sağlıyor (−1,0 / −1,4 m).
5. **MiDaS çok ölçekli eğim** ve **ölçekten bağımsız kayıp** açık bir kazanç göstermedi; referans kayıp korundu.
6. **Uyarı:** her deney tek tohumla eğitildi. Yaklaşık ±1,5 m'nin altındaki farklar (NIR, MiDaS, ölçekten bağımsız kayıp)
   gürültü olabilir; büyük farklar (ön eğitim, döndürme, eğim kaybının eğime etkisi) hem doğrulamada hem testte aynı
   yönde ve güvenilir.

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

1. **Problemin doğası:** Tek görüntüden yükseklik kötü konumlanmış bir problemdir. Model şekli çok iyi öğreniyor
   (dağlıkta Spearman 0,93), ama metre hatası dağlıkta hâlâ ~37 m.
2. **Düz arazi:** MAE sıfır tahminle aynı düzeyde (8,6 m ve 8,5 m), Spearman 0,42. Yön doğruluğu 0,66 ve eğim hatası
   sıfırdan iyi, ama düzlükte görüntüde neredeyse hiç yükseklik bilgisi yok. Düz alanlarda izohips kalitesi düşüktür ve
   belirsizlik haritası bunu göstermelidir.
3. **Bölgesel eğilim:** 2,56 km'den büyük ölçekte göreli yükseklik bilinmiyor; büyük alan haritaları için kaba bir DEM ya da
   yükseklik noktaları gerekir (bölüm 3.4).
4. **Etiket bir yüzey modeli (DSM):** Ormanda etiket ağaç tepesidir. Test karosunun %85'i ormanlık; ağaç örtüsünde MAE
   33,8 m, tarımda 11,7 m.
5. **30 m etiketi 10 m'de öğreniliyor:** 30 m altındaki ayrıntı aslında enterpolasyondur.
6. **Tek tohum:** GPU tek ve 6 GB olduğundan her deney bir kez eğitildi. Ablasyonlardaki küçük farklar (yaklaşık ±1,5 m altı) gürültü
   olabilir; en az 3 tohumla tekrar edilmeli.
7. **GPU kararsızlığı:** WSL altında aralıklı "CUDA unknown error" hataları ve birkaç dakikalık sanal makine duraklamaları
   yaşandı. Hiçbir sonuç kaybolmadı (atomik kontrol noktası ve otomatik yeniden deneme), ama `ab_scratch` iki kez yeniden
   başlatıldı.
8. **Kısaltılmış bütçeler:** Gece uyku sorunu nedeniyle belirsizlik modeli 25, temel modeller 10, ablasyonlar 8 epoch
   eğitildi. Ana model ise 36 epoch'ta erken durdu. Ablasyonlar birbirleriyle eşit bütçede karşılaştırılıyor, ana modelle değil.
9. **Tek mevsim ve tek bölge:** Eylül 2025, İç Anadolu. Başka mevsim, iklim veya güneş açısında başarı test edilmedi.
10. **Belirsizlik modeli ana modelden %17 daha kötü MAE veriyor.** Daha uzun eğitim veya iki ayrı modelden (doğruluk için
   L1, belirsizlik için NLL) yararlanma denenebilir.
11. **Geliştirme önerileri** (araştırma raporundan): GAM/CBAM dikkat modülleri (Leyva 2026'da ~3–5 m kazanç), birden çok
    tarihli görüntü (farklı güneş açıları gölgeden daha fazla bilgi verir), Sentinel-1 radar ile füzyon, test zamanı
    artırma, model topluluğu (ensemble), daha büyük pencere (512 px) ile bağlam artırma.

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
