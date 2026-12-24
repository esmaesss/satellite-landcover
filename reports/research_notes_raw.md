# Ham araştırma notları (23–24 Aralık 2026 gecesi) — rapora işlenecek

## 1. Leyva, Ortega, de Moura (2026) PFG, doi:10.1007/s41064-026-00393-y — "Deep Learning Approaches to DEM Generation: Attention Mechanisms and Gradient-Based Loss Functions"
Kaynak: https://ruc.udc.es/entities/publication/267ba36c-c40e-4f29-a273-c72a871351bd/full (tam metin PDF okundu)
Veri: Sat2DEM (Zenodo 14647632) — Sentinel-2 L2A RGB 30 m'ye örneklenmiş + Landsat 9; hedef Copernicus GLO-30; İber Yarımadası;
  10.237 adet 256×256 (7,68 km) karo; EPSG:3035.
Bölme: 4 rastgele bölme, 70-15-15 (mekânsal değil). Artırma: rastgele yatay+dikey çevirme. 500 epoch, batch 32, Adam lr 2e-4 (β1 0,5),
  ReduceLROnPlateau. Instance Norm (BatchNorm sorunlu bulunmuş).
Normalizasyon: Global ([-1,1], tüm veri min/max → mutlak) vs Shift (her karonun minimumu -1'e → göreli). Shift genellemeyi iyileştirmiş
  (eğitim–doğrulama farkı küçülmüş).
Gradyan kaybı: 1. dereceden dikey+yatay gradyan L1 (Yang ve ark. 2024'ten), ağırlık μ=20 (ablasyon 10–50, farklar küçük).
  Tablo 3: U-Net S2 Shift MAE 73,13 m; U-Net+Grad 75,56 m → gradyan kaybı YARDIM ETMEMİŞ.
En iyi: Pix2Pix/DRPAN + GAM (Global Attention Mechanism), Shift, MAE ≈ 65 m (Landsat 9), S2 ile 68,0 m; RMSE ~103–108 m.
  Arazi tipi (Tablo 5, Shift, Landsat9): düz MAE 32–34 m, dağlık 89–92 m. Düzde R² ≈ 0,08–0,18 (düşük relief'te R² anlamsızlaşıyor).
  Global normalizasyon (mutlak): MAE 168–201 m.
Yorumumuz: onların karosu 7,68 km (bizimki 2,56 km) → relief daha büyük; sayılar doğrudan kıyaslanamaz. Shift (minimum çıkarma) MAE için
  ortalama çıkarmadan daha kötü bir ofset seçimi. Rastgele bölme mekânsal sızıntıya açık. Bizim test karosu mekânsal olarak ayrı.

## 2. Panagiotou ve ark. (2020) Remote Sensing 12(12):2002 — https://www.mdpi.com/2072-4292/12/12/2002
S2 TCI RGB → AW3D30 (30 m DSM), Yunanistan, 2500 adet 512×512 görüntü, örtüşen 256'lık karolarla ~65.000 çift.
Hedef: tüm veri min/max ile [-1,1] (gerçek yükseklik için dış min/max gerekir). Modeller: pix2pix (U-Net + PatchGAN), U-Net, CycleGAN.
Kayıp: adversarial + 100·L1. Döndürme ve rastgele kesmeyi bilinçli olarak KULLANMAMIŞLAR. Bölme yöntemi belirtilmemiş.
Sonuç (özet tablodan, doğrulanmadı): eşit sürede U-Net 267,7 m, CycleGAN 273,2 m, pix2pix 275,7 m hata (≈ %8,7–8,9 aralık).
Multispektral (9 bant) ortalamada iyileştirmemiş. Yazarlar: "veri azlığı" ve güçlü aşırı öğrenme.

## 3. arXiv 2511.21985 (2025) — Landsat RGB → SRTM 30 m, pix2pix, 12K çift, küresel; hedef göreli+%2–98 germe; metrik [-1,1]
  ölçeğinde RMSE 0,467, SSIM 0,21. Düz/yerleşim alanında zayıf, dağlıkta daha iyi (sayısal değil). Metre cinsinden sonuç yok.

## 4. arXiv 2602.17250 (2026) — AlphaEarth gömmeleri (64 bant, 10 m; içinde Copernicus DEM de var!) → IGN DSM, Fransa, mekânsal bölme,
  U-Net++ ResNet18, MSE: test RMSE 16,4 m, R² 0,84. Eğitim RMSE 7,3 m → güçlü eğitim–test farkı (dağılım kayması).
  Not: girdi zaten DEM bilgisi içerdiği için bizim problemle doğrudan karşılaştırılamaz.

## 5. Ranftl ve ark. (MiDaS, TPAMI 2022, arXiv 1907.01341) — ar5iv HTML'den, Bölüm 5
Eq.5: t(d)=median(d), s(d)=(1/M)Σ|d_i − t(d)|. Eq.6: d̂=(d−t)/s. Eq.7: L_ssitrim = (1/2M) Σ_{j≤0,8M} |d̂_j − d̂*_j| (en büyük %20 atılır).
Eq.11: L_reg = (1/M) Σ_{k=1..K} Σ_i (|∇x R_i^k| + |∇y R_i^k|), R = d̂ − d̂*, K = 4, her seviyede çözünürlük yarıya.
Eq.12: L = L_ssi + α·L_reg, α = 0,5.
→ Uyguladık: losses.multiscale_grad (K ölçek, ölçek k'da σ_g·2^k ile normalize), --grad_scales.

## 6. Kendall & Gal (NeurIPS 2017) arXiv 1703.04977 — aleatorik belirsizlik, "öğrenilen zayıflatma" (learned attenuation):
  heteroskedastik regresyon kaybı; L1/Laplace sürümü |r|/b + log b. Bizim --uncertainty kaybı bu.

## 7. Copernicus DEM GLO-30 doğruluğu (EEA katalog / Product Handbook v5.0)
  Mutlak dikey < 4 m (LE90); göreli dikey < 2 m (eğim ≤ %20), < 4 m (eğim > %20). → Bizim hatalarımız (onlarca m) etiket gürültüsünden
  çok büyük; hata kaynağı model/problemin belirsizliği, etiket değil.
  https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM

## 8. Sentinel-2 geometrik doğruluk
  GRI ile mutlak konum < 6 m; L1C çok zamanlı eş-kayıt < 5,1 m CE90 (Rengarajan ve ark. 2024, RSE; https://pubs.usgs.gov/publication/70254589);
  ESA gereksinimi 12,5 m CE95. → Hizalama testimizdeki ≤ 1 piksel (10 m) sapma bu belirsizliğin içinde; düzeltme gereksiz kararını destekliyor.
