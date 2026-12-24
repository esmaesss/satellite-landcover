# Araştırma raporu: tek uydu görüntüsünden yükseklik tahmini

*24 Aralık 2026 gecesi, model eğitilirken yapılan literatür ve teknik araştırma. Hazırlayan: Claude (model ekibi adına).
Her bilginin kaynağı verilmiştir; "doğrulanmadı" yazan sayılar ikincil özetten alınmıştır.*

---

## 1. Problemin doğası: neden zor?

Tek bir optik görüntüden yükseklik tahmini **kötü konumlanmış (ill-posed)** bir problemdir: aynı görüntüyle uyumlu sonsuz
sayıda yükseklik haritası vardır (Karatsiolis & Kamilaris, proje raporunda da alıntılanmış). Modelin kullanabileceği ipuçları:

* **Gölgelenme (shading):** Güneşe bakan yamaç parlak, karşı yamaç karanlık. Sentinel-2 her zaman yerel saatle ~10:30'da
  geçer, Eylül'de güneş güney-güneydoğudan (azimut ~153–159°) ve 52–55° yükseklikten gelir. En güçlü ipucu budur.
* **Doku ve arazi örtüsü:** Dere yatakları, tarlalar (genelde düz), orman (genelde eğimli), kayalık.
* **Drenaj ağı:** Vadi tabanları ve sırt çizgileri görüntüde seçilebilir.

Bu ipuçları **şekli** (neresi yüksek, neresi alçak, eğim yönü) verir; **genliği** (vadi 50 m mi 300 m mi derin) zayıf
verir. Bizim deneylerimizde de tam olarak bu görüldü (bkz. sonuç raporu): sıralama korelasyonu yüksek, metre hatası yüksek.

## 2. Literatürdeki en yakın çalışmalar

| Çalışma | Girdi → hedef | Bölme | En iyi sonuç | Not |
|---|---|---|---|---|
| **Leyva, Ortega, de Moura (2026)**, PFG [1] | S2 RGB (30 m'ye örneklenmiş) / Landsat 9 → **Copernicus GLO-30**, İber Yarımadası, 10.237 adet 256×256 (7,68 km) karo | 4 **rastgele** bölme 70/15/15 | "Shift" (göreli) normalizasyon: **MAE ≈ 65–68 m**, RMSE ≈ 103–108 m (Pix2Pix/DRPAN + GAM dikkat). Düz MAE 32–34 m, dağlık 89–92 m | Bizim probleme en yakın çalışma; aynı etiket |
| **Panagiotou ve ark. (2020)**, Remote Sensing [2] | S2 TCI RGB → AW3D30 (30 m DSM), Yunanistan, ~65.000 örtüşen 256 karo | belirtilmemiş | Mutlak hata ~268–296 m (aralığın %8,7–9,9'u; doğrulanmadı) | Döndürme ve rastgele kesme bilinçli olarak kullanılmamış |
| arXiv 2511.21985 (2025) [3] | Landsat RGB → SRTM, pix2pix, 12K çift | 80/10/10 | [-1,1] ölçeğinde RMSE 0,467; metre yok | Düzlükte zayıf |
| arXiv 2602.17250 (2026) [4] | AlphaEarth gömmeleri → IGN DSM (Fransa) | **mekânsal** | test RMSE 16,4 m, R² 0,84 | Girdi zaten DEM bilgisi içeriyor → kıyaslanamaz |

**Çıkarımlar ve projemize etkisi:**

1. **Leyva ve ark.'nın "Shift" normalizasyonu** her karonun *minimumunu* sıfıra çeker. Bizim hedefimiz her parçanın
   *ortalamasını* çıkarır. MAE açısından ortalama (daha da iyisi medyan) çıkarmak, minimum çıkarmaktan daha iyi bir ofset
   seçimidir; minimum aykırı tek bir piksele bağlıdır. Ayrıca onların bölmesi **rastgele**: komşu karolar eğitim ve teste
   düşebilir (bizim inceleme belgesindeki madde 2). Bizim test karomuz mekânsal olarak ayrı ve eğitim karolarından 2,56 km
   uzakta. Yani bizim sayılarımız daha zor ve daha dürüst bir ölçümdür.
2. **Karo boyutu farkı:** Onların karosu 7,68 km, bizimki 2,56 km. Büyük karoda yükselti farkı (relief) daha büyük olduğu
   için MAE doğal olarak daha büyüktür. Sayıları doğrudan kıyaslamak yerine **relief'e göre normalize hata** (MAE / parça
   std'si) ve sıralama metrikleri kıyaslanmalıdır.
3. **Gradyan kaybı onlarda yardım etmemiş** (U-Net S2: 73,1 → 75,6 m). Onların gradyan kaybı tek ölçekli ve ağırlığı 20.
   Bizim inceleme belgesindeki madde 4'te açıkladığımız ölçek sorunu, gradyan teriminin ya baskın ya etkisiz olmasına yol açar.
   Biz terimleri normalize ettik: eğim kaybını kaldırmak eğim hatasını 5,73°'den 6,89°'ye çıkardı (`ab_lam0`). Çok ölçekli
   sürümü de denedik (`ab_msgrad`); açık bir ek kazanç görülmedi (bkz. bölüm 4).
4. **Veri artırma:** Leyva ve ark. yatay/dikey çevirme kullanmış, Panagiotou ve ark. kullanmamış. Fiziksel olarak çevirme
   güneş yönünü değiştirir. Kendi ablasyonumuzda (`ab_rot`) döndürme/çevirme test MAE'sini 43,0 m'den 49,3 m'ye
   kötüleştirdi.
5. **Dikkat mekanizması (GAM, scSE):** Leyva ve ark.'nda en büyük kazanç GAM'den gelmiş (~3–5 m). Bizim U-Net'te kodlayıcıya
   karşılık decoder'da **scSE** (eşzamanlı kanal + uzamsal sıkıştır-uyar) dikkat blokları açık (`decoder_attention_type="scse"`).
6. **Yaygın sorun aşırı öğrenme ve veri azlığı** (Panagiotou: "the paucity of data is to blame"). Bizim çözümümüz: sabit
   parçalar yerine eğitim sırasında rastgele kesit (≈1 milyon olası konum) ve ikinci tarihli sahneler.

## 3. Kullandığımız / uyarladığımız yöntemler (kaynaklı)

### 3.1 Ölçek ve kaymadan bağımsız kayıp ve gradyan eşleştirme (MiDaS) [5]
Ranftl ve ark. (TPAMI 2022) farklı veri setlerini karıştırırken derinliğin ölçek ve kayması bilinmediği için:
* Eq. 5: `t(d) = median(d)`, `s(d) = (1/M) Σ |d_i − t(d)|`; Eq. 6: `d̂ = (d − t)/s`
* Eq. 7: `L_ssitrim = (1/2M) Σ_{en küçük %80} |d̂ − d̂*|` (her görüntüde en büyük %20 kalıntı atılır)
* Eq. 11: `L_reg = (1/M) Σ_{k=1}^{K} Σ_i (|∇x R_i^k| + |∇y R_i^k|)`, `R = d̂ − d̂*`, **K = 4** ölçek, her seviyede çözünürlük yarıya
* Eq. 12: `L = L_ssi + 0,5 · L_reg`

**Projede:**
* Bizim hedef zaten kaymadan bağımsız (parça ortalaması çıkarılmış, `masked_center`).
* **Ölçekten bağımsız kayıp** seçeneği (`--scale_invariant`): kalıntıyı parçanın kendi relief'ine böler; düz parçalar dağlık
  parçalar kadar ağırlık alır. Ablasyon `ab_scaleinv`: fayda yok (test MAE 42,95 → 44,91 m).
* **Çok ölçekli gradyan eşleştirme** (`losses.multiscale_grad`, `--grad_scales 4`): kalıntının gradyanı 10, 20, 40, 80 m'de
  hesaplanır; ölçek k'da komşu farkı σ_g·2^k ile normalize edilir. Gerekçe: GLO-30'un gerçek bilgisi 30 m'dedir, 10 m'deki komşu
  farkları büyük ölçüde enterpolasyondur; kaba ölçekler etiketin gerçekten bilgi taşıdığı yerdir. Ablasyon `ab_msgrad`: testte MAE −1,3 m, doğrulamada +1,3 m;
  tutarlı bir kazanç yok.
  Birim testi: K=1 eski tek ölçekli kayıpla birebir aynı.

### 3.2 Aleatorik belirsizlik: öğrenilen zayıflatma (Kendall & Gal, NeurIPS 2017) [6]
Ağ her piksel için ikinci bir çıkış `log b` üretir; kayıp Laplace negatif log-olabilirliği `|r|/b + log b`. Gürültülü / belirsiz
piksellerde (düz alan, orman) model `b`'yi büyütüp kaybı zayıflatmayı öğrenir. Laplace için `E|r| = b` ve merkezi %90 aralık
`|r| ≤ b·ln 10` olduğundan kalibrasyon doğrudan ölçülebilir (`evaluate.calibration`). Kullanım: izohips aralığı ve arayüzde
güvenilmeyen bölgeleri soluk gösterme.

### 3.3 Genlik kalibrasyonu: L1-optimal tek ölçek katsayısı (ağırlıklı medyan)
`min_s Σ |s·p_i − t_i| = Σ |p_i|·|s − t_i/p_i|` → çözüm, `t_i/p_i` oranlarının `|p_i|` ağırlıklı **medyanıdır** (klasik L1
regresyon sonucu). **Yalnızca doğrulama setinde** hesaplanır ve teste aynen uygulanır (`evaluate.l1_scale`; birim testi:
aykırı değerlere rağmen 2,0 katsayısını buluyor). L1 kaybıyla eğitilen modeller belirsiz bölgelerde koşullu medyana, yani
genliği küçülten tahmine yönelir; bu adım bu sistematik yanlılığı düzeltir. Test verisi hiç kullanılmadığından meşrudur ve
raporda ham ile kalibre sonuçlar ayrı verilir.

### 3.4 Dikişsiz büyük alan tahmini: pencere ofsetlerinin en küçük kareler çözümü (kendi türetimimiz)
Her pencere kendi ortalamasına göre tahmin yapar, yani bilinmeyen bir ofseti vardır. %50 örtüşen pencereler için
`o_i − o_j = mean_örtüşme(p_j − p_i)` denklemleri ve `Σ o_i = 0` ayar koşuluyla aşırı belirlenmiş seyrek doğrusal sistem
`scipy.sparse.linalg.lsqr` ile çözülür, ardından pencereler Hann ağırlığıyla harmanlanır. Birim testi: her penceresi kendi
ortalamasını kaybetmiş sentetik bir yüzeyi 1 mm'den küçük hatayla, dikişsiz geri kuruyor. (Bu test sırasında tanı
metriğinde bir işaret hatası bulundu ve düzeltildi.)

### 3.5 Görüntü–DEM hizalama kontrolü: gölgelendirilmiş kabartma korelasyonu
DEM'den sahnenin gerçek güneş azimut/yüksekliğiyle kabartma (hillshade, standart formül `cos z·cos s + sin z·sin s·cos(A − a)`)
üretilip görüntüyle alt-piksel kaydırmalarla korelasyon arandı. Tepe noktaları ≤ 1 piksel. Bu, Sentinel-2'nin kendi geometrik
doğruluğuyla uyumlu: GRI ile mutlak konum < 6 m, çok zamanlı eş-kayıt < 5,1 m CE90 [8]. Sonuç: GLO-30 yarım piksel hatası yok.

### 3.6 Etiketin kendi doğruluğu
Copernicus GLO-30: mutlak dikey doğruluk < 4 m (LE90), göreli dikey < 2 m (eğim ≤ %20), < 4 m (eğim > %20) [7]. Bizim
hatalarımız onlarca metre olduğundan hata kaynağı etiket gürültüsü değil, problemin belirsizliği ve modeldir. Ancak GLO-30 bir
**yüzey modeli**dir (DSM): ormanda ağaç tepesi, şehirde çatı yüksekliği. Test karosunun %45'i orman olduğundan bu önemli.

### 3.7 Diğer teknik araçlar
* **MGRS ızgarası ve karo örtüşmesi:** Sentinel-2 karoları 109,8 km, ızgara 100 km → komşu karolar ~9,8 km örtüşür; test
  sızıntısının kaynağı ve çözümü.
* **ESA WorldCover 2021 (10 m)** [9]: orman/su/yapı maskeleri ve arazi örtüsüne göre hata analizi.
* **Planetary Computer STAC + pystac-client** [10]: bozuk ve eksik sahnelerin aynı kaynaktan, aynı değer ölçeğiyle indirilmesi.
* **segmentation_models_pytorch 0.6**: `in_channels=4` için ilk evrişimi `[R,G,B,R]·3/4` olarak yamadığı kaynak kodda
  doğrulandı (`encoders/_utils.py: patch_first_conv`); kanal sırası ve NIR filtresi düzeltildi.
* **channels_last + bf16 otomatik karışık hassasiyet:** eğitim %13 hızlandı (ölçüldü: 5,08 → 5,75 it/s). Değerlendirme fp32.

## 4. Kendi deneylerimiz literatürle nasıl karşılaştı?

| Literatürdeki iddia / uygulama | Bizim deneyimiz (aynı bütçe, test karosu) | Yorum |
|---|---|---|
| Leyva 2026: gradyan kaybı yardım etmedi (MAE 73,1 → 75,6 m) | Eğim kaybını kaldırınca eğim hatası 5,73° → 6,89°, MAE 43,0 → 44,8 m | Normalize edilmiş eğim kaybı işe yarıyor; fark muhtemelen terimlerin ölçeklenmesi |
| Leyva 2026: rastgele yatay/dikey çevirme artırması | Döndürme/çevirme ile MAE 43,0 → 49,3 m | Güneş yönü sabit olduğundan geometrik artırma zararlı. Panagiotou 2020 de döndürmeyi kullanmamıştı |
| MiDaS (Ranftl 2022): çok ölçekli gradyan eşleştirme (K = 4) | Test MAE −1,3 m, doğrulama MAE +1,3 m | Açık kazanç yok; MiDaS'ın asıl derdi farklı veri setlerinin ölçek belirsizliğiydi, bizde etiket tek ve tutarlı |
| Kendall & Gal 2017: aleatorik belirsizlik | b ile hata korelasyonu 0,50; ham aralıklar fazla güvenli, doğrulamada tek katsayıyla düzeldi (%94,5) | Belirsizlik kullanışlı ama kalibrasyon şart |
| Panagiotou 2020: multispektral bantlar ortalamada iyileştirmedi | NIR'ı kaldırınca MAE +1,4 m (doğrulamada +1,0 m) | Küçük ama tutarlı katkı |
| Genel: ImageNet ön eğitimi uydu görüntüsünde de faydalı | Ön eğitimsiz MAE 43,0 → 69,3 m | En büyük tek etki |

## 5. Okuma listesi (kaynaklar)

1. Leyva S., Ortega M., de Moura J. (2026). *Deep Learning Approaches to DEM Generation: Attention Mechanisms and
   Gradient-Based Loss Functions.* PFG. doi:10.1007/s41064-026-00393-y —
   https://ruc.udc.es/entities/publication/267ba36c-c40e-4f29-a273-c72a871351bd/full ; veri: https://zenodo.org/records/14647632
2. Panagiotou E. ve ark. (2020). *Generating Elevation Surface from a Single RGB Remotely Sensed Image Using Deep Learning.*
   Remote Sensing 12(12):2002 — https://www.mdpi.com/2072-4292/12/12/2002
3. *Digital Elevation Model Estimation from RGB Satellite Imagery using Generative Deep Learning* (2025) —
   https://arxiv.org/abs/2511.21985
4. *Inferring Height from Earth Embeddings: First insights using Google AlphaEarth* (2026) — https://arxiv.org/abs/2602.17250
5. Ranftl R. ve ark. *Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer.*
   TPAMI 2022 — https://arxiv.org/abs/1907.01341 (denklemler: https://ar5iv.labs.arxiv.org/html/1907.01341)
6. Kendall A., Gal Y. (2017). *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?* NeurIPS —
   https://arxiv.org/abs/1703.04977
7. Copernicus DEM ürün bilgisi —
   https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM
8. Rengarajan R. ve ark. (2024). *Co-registration accuracy between Landsat-8 and Sentinel-2 orthorectified products.* RSE —
   https://pubs.usgs.gov/publication/70254589 ; ESA GRI: https://sentinel.esa.int/web/sentinel/global-reference-image
9. ESA WorldCover 2021 v200 — https://esa-worldcover.org
10. Microsoft Planetary Computer, Sentinel-2 L2A STAC — https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a
