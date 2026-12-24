# Veri kalite raporu (ham.zip) — 23 Aralık 2026

Hazırlayan: model ekibi (Kişi B). Tüm kontroller kodla yapıldı; komutlar en altta.

## 1. Ham arşivde bulunan sorunlar

| # | Sorun | Ölçüm | Etki | Çözüm |
|---|---|---|---|---|
| 1 | `s2/36SVG/B03.tif` bozuk (indirme yarıda kesilmiş) | 484 karenin **484'ü** tam çözünürlükte okunamıyor; yalnız önizleme katmanları sağlam | En büyük eğitim karosu kullanılamazdı | Aynı sahne (`S2C_MSIL2A_20250912T083611_R064_T36SVG_20250912T142415`) Planetary Computer'dan yeniden indirildi. Bozuk dosyanın sağlam önizlemesiyle karşılaştırma: korelasyon 1,00000, ortalama fark 0 → birebir aynı veri |
| 2 | 36SWG ve 36SWF sahneleri (17 Eylül, yörünge R064) uydu tarama şeridinin kenarında | Geçerli piksel: 36SWG **%15,5**, 36SWF **%6,0** | Planlanan ~5.300 parçanın büyük kısmı yok | Aynı mevsimden tam kapsamalı sahneler eklendi: 11 Eylül 2025, yörünge R021, bulut %0,00, boşluk %0 |
| 3 | Test karosu 36SUG (Beyşehir) arşivde yok | — | Bağımsız test yapılamazdı | 12 Eylül 2025 sahnesi eklendi: 36SVG ile **aynı uydu geçişi**, güneş açısı aynı |
| 4 | DEM yalnız 32–34° D, 36–38° K'yi kapsıyor | 36SVG'nin batı şeridi, 36SWG/36SWF'nin doğu şeridi ve 36SUG'nin tamamı DEM dışında | Bu alanlar etiketsiz kalırdı | 6 GLO-30 karosu eklendi (N36/N37 × E030, E031, E034) |
| 5 | Parça düzeyinde bulut ve su maskesi yok (SCL indirilmemiş) | — | Bulut, deniz ve göl eğitime girerdi | Her sahnenin SCL bandı indirildi; ayrıca orman/su/yapılaşma için ESA WorldCover 2021 (10 m) eklendi |

Ek veriyi indiren betik: `scripts/download_extra.py`. Ekibin ham dosyaları **hiç değiştirilmedi**. 17 Eylül sahneleri atılmadı; aynı arazinin ikinci tarihli görüntüsü olarak eğitimde kullanılıyor (kılavuzun önerdiği en ucuz veri artırma yöntemi).

## 2. Doğrulanan noktalar

* **Karo kodları:** MGRS hesabıyla ve dosyaların koordinatlarıyla doğru (36SVG Konya, 36SWG Karaman/Ereğli, 36SWF Mut, 36SUG Beyşehir).
* **Dosya biçimi:** Tüm Sentinel-2 bantları uint16 GeoTIFF (deflate, 512 piksellik kareler), EPSG:32636, 10 m, 10980×10980, nodata = 0. DEM float32, EPSG:4326, 1 yay saniyesi.
* **Yansıma ölçeği:** Tüm sahneler işleme sürümü 05.11 → yansıma = (DN − 1000) / 10000. Sahneler arasında tutarlı.
* **Ortak ızgara:** Dört karonun da sol üst köşesi 10 m'nin katı (300000, 399960, 499980) → tüm karolar aynı piksel kafesinde, bölme kuralları dünya koordinatlarında tutarlı.
* **Görüntü–DEM hizası** (`scripts/qa_alignment.py`, `reports/qa/alignment.png`): DEM'den sahnenin gerçek güneş açısıyla gölgelendirilmiş kabartma üretildi ve görüntüyle −3…+3 piksel kaydırılarak korelasyona sokuldu. Tepe noktaları: 36SVG (dy −1, dx 0), 36SWG (−1, +1), 36SWF (0, +0,5) piksel. Kaymalar ≤ 1 piksel (10 m) ve yönü sahneden sahneye değişiyor; GLO-30'un sistematik yarım piksel hatası (her yerde aynı yönde ~1,2–1,5 piksel) yok. Kalan sapma Sentinel-2'nin konum doğruluğu sınırında ve etiketin 30 m çözünürlüğünün altında; **düzeltme uygulanmadı**.

## 3. Hazırlanan veri

| Sahne | Rol | Kullanılabilir piksel | Su | Ağaç örtüsü |
|---|---|---|---|---|
| svg_0912 (36SVG) | eğitim/doğrulama | %99,5 | %0,5 | %7,7 |
| swg_0911 (36SWG) | eğitim/doğrulama | %99,8 | %0,2 | %1,1 |
| swf_0911 (36SWF) | eğitim/doğrulama | %83,4 | %16,6 (Akdeniz) | %25,3 |
| swg_0917, swf_0917 | ikinci tarih (eğitim) | %15,5 / %6,0 | | |
| sug_0912 (36SUG) | **test** | %94,0 | %6,0 (Beyşehir Gölü) | **%44,8** |

Kullanılabilir piksel = görüntü var, DEM var, bulut/gölge/kar yok, su yok.

## 4. Bölme (sızıntısız)

* **Test:** 36SUG'nin, eğitim karolarının batı sınırından (x = 399960 m) en az 2.560 m batıda kalan kısmı (x < 397400 m). Sentinel-2 karoları ~9,8 km örtüştüğü için örtüşme şeridi ve tampon testten çıkarıldı. Sonuç: **1.453 test parçası**.
* **Doğrulama:** Eğitim karoları üzerinde 20,48 km'lik küresel ızgaradan, yükselti farkına göre üç gruba ayrılarak seçilmiş 11 hücre (%15). **690 doğrulama parçası** (252 düz, 208 tepelik, 230 dağlık).
* **Eğitim:** Geri kalan alan, doğrulama hücrelerinin çevresinde 256 piksel (2,56 km) tampon bırakılarak. Eğitim kesitleri tamamen eğitim etiketli piksellerin içinden ve eğitim sırasında rastgele kesiliyor (~1,03 milyon olası konum).
* Otomatik test (`tests/test_core.py`): dünya koordinatlarında hiçbir eğitim pikseli doğrulama veya test pikselinin 2.560 m yakınında değil.

**Önemli bulgu:** Test karosu eğitimden belirgin şekilde daha zor. Parça başına yükselti farkının (std) medyanı testte 97 m, doğrulamada 29 m. Test parçalarının %85'inde ağaç örtüsü %10'un üstünde. DEM bir yüzey modeli (DSM) olduğu için ormanda etiket ağaç tepesinin yüksekliği. Bu yüzden test sonuçları **arazi tipine göre** ve **orman hariç** ayrı raporlanıyor.

## 5. Normalizasyon (yalnız eğitim piksellerinden, `data/processed/stats.json`)

| Bant | Ortalama yansıma | Std |
|---|---|---|
| B02 | 0,1038 | 0,0565 |
| B03 | 0,1457 | 0,0656 |
| B04 | 0,1835 | 0,0904 |
| B08 | 0,3123 | 0,0866 |

Göreli hedefin std'si σ_h = 80,2 m, komşu piksel farklarının std'si σ_g = 1,72 m. Oran ~46: normalize edilmeyen eğim kaybının neden etkisiz kalacağını sayısal olarak doğruluyor (inceleme belgesi, madde 4).

## 6. Yeniden üretme

```
python scripts/download_extra.py --out data/extra
PYTHONPATH=src python -m izohips.prepare
python scripts/qa_alignment.py
PYTHONPATH=src python -m izohips.splits
PYTHONPATH=src python -m izohips.patches
PYTHONPATH=src python -m pytest -q tests
```
