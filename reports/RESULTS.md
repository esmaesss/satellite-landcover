# Sonuçlar (otomatik üretildi: scripts/make_figures.py)

## Model karşılaştırması: 36SUG test karosu

| Model | Param. | MAE [m] | RMSE [m] | MAE 30 m | Spearman | Yön doğr. | Eğim hatası [°] | Bakı hatası [°] | MAE orman hariç |
|---|---|---|---|---|---|---|---|---|---|
| Sıfır tahmin (taban) | 0.00 M | 87.38 | 105.63 | 87.13 | — | — | 15.74 | — | 55.23 |
| MLP (15×15) | 0.30 M | 86.89 | 105.03 | 86.64 | 0.228 | 0.589 | 13.62 | 74.2 | 55.11 |
| Basit CNN | 1.39 M | 62.90 | 76.62 | 62.68 | 0.626 | 0.752 | 6.80 | 46.3 | 40.52 |
| U-Net ResNet34 | 24.55 M | 31.48 | 39.42 | 31.34 | 0.860 | 0.836 | 4.76 | 31.9 | 22.68 |
| U-Net ResNet34 + belirsizlik | 24.55 M | 36.82 | 46.24 | 36.66 | 0.831 | 0.807 | 5.67 | 37.0 | 26.32 |

Yön doğruluğu: gerçek yükseklik farkı ≥ 1 m olan, 30 m ve 100 m aralıklı piksel çiftlerinde hangisinin yüksek olduğunu doğru bilme oranı; rastgele tahmin = 0,5. Sabit (sıfır) tahminin sıralaması ve yönü olmadığından bu sütunlar '—'.

## Arazi tipine göre (test)

| Model | Arazi | n | Relief [m] | MAE [m] | Spearman | Yön doğr. | Eğim [°] |
|---|---|---|---|---|---|---|---|
| Sıfır tahmin | düz | 124 | 10.7 | 8.51 | — | — | 2.69 |
| Sıfır tahmin | tepelik | 256 | 40.2 | 31.77 | — | — | 8.68 |
| Sıfır tahmin | dağlık | 1073 | 132.2 | 109.76 | — | — | 18.93 |
| MLP (15×15) | düz | 124 | 10.7 | 8.71 | -0.039 | 0.543 | 2.09 |
| MLP (15×15) | tepelik | 256 | 40.2 | 31.50 | 0.140 | 0.588 | 6.99 |
| MLP (15×15) | dağlık | 1073 | 132.2 | 109.13 | 0.279 | 0.595 | 16.54 |
| Basit CNN | düz | 124 | 10.7 | 14.72 | 0.241 | 0.611 | 2.37 |
| Basit CNN | tepelik | 256 | 40.2 | 28.21 | 0.509 | 0.713 | 4.50 |
| Basit CNN | dağlık | 1073 | 132.2 | 76.74 | 0.698 | 0.778 | 7.87 |
| U-Net ResNet34 | düz | 124 | 10.7 | 8.64 | 0.423 | 0.661 | 1.80 |
| U-Net ResNet34 | tepelik | 256 | 40.2 | 17.78 | 0.804 | 0.800 | 3.55 |
| U-Net ResNet34 | dağlık | 1073 | 132.2 | 37.39 | 0.925 | 0.865 | 5.39 |
| U-Net ResNet34 + belirsizlik | düz | 124 | 10.7 | 8.57 | 0.375 | 0.633 | 1.84 |
| U-Net ResNet34 + belirsizlik | tepelik | 256 | 40.2 | 19.77 | 0.768 | 0.768 | 4.02 |
| U-Net ResNet34 + belirsizlik | dağlık | 1073 | 132.2 | 44.16 | 0.899 | 0.837 | 6.50 |

## Ablasyon ve hiperparametre deneyleri (8 epoch, tek tohum)

| Deney | En iyi epoch | Doğr. MAE [m] | Test MAE [m] | Test Spearman | Test yön doğr. | Test eğim [°] |
|---|---|---|---|---|---|---|
| ab_ref | 6 | 19.13 | 42.95 | 0.783 | 0.797 | 5.73 |
| ab_lam0 | 7 | 21.54 | 44.83 | 0.761 | 0.749 | 6.89 |
| ab_rot | 7 | 24.22 | 49.28 | 0.739 | 0.744 | 7.15 |
| ab_rgb | 6 | 20.14 | 44.32 | 0.768 | 0.780 | 6.16 |
| ab_scratch | 5 | 36.07 | 69.28 | 0.512 | 0.707 | 7.87 |
| ab_msgrad | 7 | 20.45 | 41.67 | 0.797 | 0.797 | 5.94 |
| ab_scaleinv | 6 | 21.07 | 44.91 | 0.767 | 0.790 | 5.80 |

## Genlik kalibrasyonu (katsayı yalnız doğrulamada bulunur, teste aynen uygulanır)

| Model | Katsayı | Test MAE ham → kalibre [m] | Test eğim hatası ham → kalibre [°] |
|---|---|---|---|
| MLP (15×15) | ×4.444 | 86.89 → 85.67 | 13.62 → 10.01 |
| Basit CNN | ×1.241 | 62.90 → 61.87 | 6.80 → 6.48 |
| U-Net ResNet34 | ×1.032 | 31.48 → 31.20 | 4.76 → 4.69 |
| U-Net ResNet34 + belirsizlik | ×1.124 | 36.82 → 36.38 | 5.67 → 5.38 |

## Belirsizlik (unet_r34_unc, test)

* Ham: %90 aralık kapsaması 75.4 % (ideal 90 %), %50 kapsama 28.4 % (ideal 50 %)
* Tahmin edilen b ile gerçek |hata| korelasyonu: 0.500
* Doğrulamada bulunan katsayı ×1.825 ile: %90 kapsama 94.5 %, %50 kapsama 49.0 %
