# TraceX – Çevrim İçi Ödeme İşlemlerinde Dolandırıcılık Tespiti

**Ders:** FET445 – Veri Madenciliği  
**Ekip Adı:** TraceX  
**Proje Türü:** İkili Sınıflandırma

[TraceX sunum videosunu YouTube’da izleyin (5:03)](https://youtu.be/ORe5iD_Ujz0)

## Proje Dosyaları

| Dosya | Bağlantı |
|---|---|
| Proje Raporu | [PDF](docs/final/TraceX_FET445_ProjectReport.pdf) |
| PowerPoint Sunumu | [PPTX](docs/final/TraceX_FET445_Presentation.pptx) |
| Sunum Videosu | [MP4](docs/final/TraceX_FET445_Presentation.mp4) |

## 1. Proje Amacı

Bu projede IEEE-CIS Fraud Detection veri seti kullanılarak
çevrim içi ödeme işlemlerindeki dolandırıcılık faaliyetlerinin
makine öğrenmesi yöntemleriyle tespit edilmesi amaçlanmaktadır.

## 2. Araştırma Sorusu

Farklı öznitelik seçim yöntemleri ve makine öğrenmesi
modelleri, dolandırıcılık tespitinde hangi performansı
göstermektedir?

## 3. Veri Seti

- Veri seti: IEEE-CIS Fraud Detection
- Kaynak: Kaggle
- Veri sağlayıcısı: Vesta Corporation
- İşlem sayısı: 590.540
- Sütun sayısı: 394
- Ham aday öznitelik sayısı: 391
- Hedef değişken: `isFraud`
- Normal işlem sayısı: 569.877
- Dolandırıcılık sayısı: 20.663
- Dolandırıcılık oranı: yaklaşık %3,50

Veri setindeki her satır bir ödeme işlemini temsil etmektedir.

Veri sözlüğü: `docs/data_dictionary.json`

Veri seti bağlantısı:
https://www.kaggle.com/competitions/ieee-fraud-detection/data

Veri dosyalarının kullanımı Kaggle yarışma koşullarına
tabidir. Ham veri dosyaları bu depoda paylaşılmamaktadır.

## 4. Ortak Veri Hazırlama

Tüm ekip üyeleri aşağıdaki ortak veri hazırlama
prosedürünü kullandı.

- Sayısal eksik değerlerde medyan ataması
- Eksik değer göstergeleri
- Kategorik eksik değerlerin özel bir kategoriyle temsil edilmesi
- One-Hot Encoding ve nadir kategori gruplandırması
- Minimum kategori sıklığı: 20
- StandardScaler ile sayısal ölçeklendirme
- CSR seyrek matris ve float32 veri tipi

Ham veriden iki yeni öznitelik türetilmiştir:

- `TransactionAmt_log`
- `MissingFeatureCount`

Öznitelik mühendisliği sonrasında 393 aday öznitelik
elde edilmektedir. Kodlama sonrasındaki öznitelik sayısı
ilgili eğitim katmanına göre değişebilir.

TransactionID, TransactionDT ve isFraud model
girdilerine dahil edilmemektedir.

## 5. Öznitelik Seçimi

| Ekip Üyesi | Öznitelik Seçim Yöntemi |
|---|---|
| Mohamad Ghannam | Extra Trees Importance |
| Raha Alhussain | L1 Regularization |
| Roula Haji | ANOVA F-test |

Tüm işlenmiş özniteliklerin kullanıldığı küme,
ortak referans olarak korundu.

Aktif modelleme çalışmalarında
`build_selection_pipeline()` kullanıldı.

Ön işleme ve öznitelik seçimi, veri sızıntısını önlemek
amacıyla çapraz doğrulama Pipeline'ı içerisinde uygulandı.

## 6. Ortak Değerlendirme Protokolü

| Ayar | Değer |
|---|---|
| Eğitim oranı | %80 |
| Nihai test oranı | %20 |
| Eğitim kaydı | 472.432 |
| Nihai test kaydı | 118.108 |
| Veri bölme yöntemi | Stratified Split |
| Random state | 42 |
| Çapraz doğrulama | 3-fold StratifiedKFold |
| Birincil metrik | Average Precision |

Tüm ekip üyeleri aynı eğitim/test ayrımını ve
aynı çapraz doğrulama katmanlarını kullandı.

Sınıf dengesizliği, model geliştirme sırasında
eğitim katmanları içerisinde class_weight yaklaşımı
ile ele alındı.

Ortak değerlendirme metrikleri:

- Average Precision (AP)
- Precision
- Recall
- F1-Score

Çapraz doğrulama sonuçları ortalama ve standart
sapma olarak raporlandı.

Hiperparametre seçimi yalnızca eğitim bölümünde yapıldı.
Nihai test puanları seçilen tek model içindir. Diğer
adayların puanları çapraz doğrulama sonuçlarıdır.

## 7. Karşılaştırılan Modeller

Her ekip üyesi aşağıdaki modelleri kendi öznitelik
seçim yaklaşımı ve ortak referans kümesi ile
karşılaştırdı.

### Temel Modeller

- Logistic Regression
- Decision Tree

### Topluluk Öğrenmesi Modelleri

- Random Forest
- Extra Trees

### Ortak Referans Model

DummyClassifier (`most_frequent`)

Ortak çapraz doğrulama sonucunda elde edilen
Average Precision değeri: 0,034989.

## 8. Proje Yapısı

- `notebooks/`: Analiz, veri hazırlama ve modelleme
- `src/data_split.py`: Ortak veri bölme işlemleri
- `src/preprocessing.py`: Öznitelik mühendisliği ve ön işleme
- `src/feature_selection.py`: Ortak ve bireysel seçim yöntemleri
- `src/modeling.py` — ortak model ayarları ve Pipeline
- `figures/` — doğrulama grafikleri ve test hata matrisi
- `src/evaluation.py`: Ortak değerlendirme metrikleri
- `docs/data_dictionary.json`: Veri sözlüğü
- `results/`: Özet deney ve değerlendirme sonuçları
- `requirements.txt`: Python bağımlılıkları

## 9. Kurulum ve Çalıştırma

Proje deposunu klonlayın:

```bash
git clone https://github.com/moh4mmd/TraceX.git
cd TraceX
```

Sanal ortamı oluşturun ve bağımlılıkları yükleyin:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Yerel geliştirmede Python 3.14 ve Colab deneylerinde Python 3.13 kullanıldı.
Son deneyin paket sürümleri `results/fast13/protocol.json` içindedir.
Ortak kodun testlerini proje kökünden çalıştırabilirsiniz.

```powershell
python -m unittest discover -s tests -v
```

**Kayıtlı sonuçları incelemek için** 12 ve 13 numaralı defterleri
açın. 13 numaralı defter sonuç dosyalarını okur ve doğrular.
Ham veri veya yeniden eğitim gerektirmez. Aşağıdaki veri
kurulumu ham veriyle çalışacak adımlar içindir.

Kaggle üzerinden `train_transaction.csv` dosyasını
indirin ve aşağıdaki konuma yerleştirin:

```text
data/raw/train_transaction.csv
```

VS Code veya Jupyter Notebook üzerinden proje
sanal ortamını Kernel olarak seçin.

Notebook dosyalarını numara sırasına göre çalıştırın:

1. Veri setinin tanıtımı ve veri sözlüğü
2. Ortak veri bölme protokolü
3. Keşifsel veri analizi
4. Öznitelik mühendisliği ve veri ön işleme
5. Öznitelik seçimi
6. Ortak değerlendirme ve DummyClassifier
7. Modelleme altyapısı, pilot eğitim ve bellek kontrolleri
8. Dört sınıflandırıcının öznitelik seçimsiz sonuçları
9. Extra Trees önemine göre seçim
10. L1 düzenlemesiyle seçim
11. ANOVA F testiyle seçim
12. Yöntemlerin karşılaştırılması ve adayların belirlenmesi
13. Sınırlı hiperparametre taraması ve nihai test sonuçlarının doğrulanması

13 numaralı defter varsayılan ayarda kayıtlı sonuçları okur.
Bağımsız bir Colab oturumunda yalnızca çapraz doğrulamayı
yeniden üretmek için özgün veriyi
`MyDrive/TraceX_FET445/data/raw/train_transaction.csv` konumuna
koyup `REPEAT_CV = True` seçeneğini kullanın. Çıktılar
`results/fast13_reproduction` dizinine yazılır. Nihai test
tamamlandığı için test yordamı yeniden çağrılmaz.

## 10. Ekip ve görev dağılımı

Ekip, üç öznitelik seçimi yöntemini aynı veri bölümleri, doğrulama katları ve
ölçütlerle karşılaştırdı. Aşağıdaki tabloda defterler, dosya adında yer alan
ekip üyesine göre gruplandırılmıştır. Numaralar ilgili defteri açar.

| Ekip üyesi | Ortak çalışmaya katkısı | Bireysel öznitelik seçimi |
|---|---|---|
| Mohamad Ghannam | Veri tanıtımı, bölme ve keşifsel analiz ([1](notebooks/MohamadGhannam_22040301195_TraceX_FET445_1.ipynb), [2](notebooks/MohamadGhannam_22040301195_TraceX_FET445_2.ipynb), [3](notebooks/MohamadGhannam_22040301195_TraceX_FET445_3.ipynb)), modelleme ve referans sonuçları ([6](notebooks/MohamadGhannam_22040301195_TraceX_FET445_6.ipynb), [7](notebooks/MohamadGhannam_22040301195_TraceX_FET445_7.ipynb), [8](notebooks/MohamadGhannam_22040301195_TraceX_FET445_8.ipynb)), karşılaştırma ve nihai değerlendirme ([12](notebooks/MohamadGhannam_22040301195_TraceX_FET445_12.ipynb), [13](notebooks/MohamadGhannam_22040301195_TraceX_FET445_13.ipynb)) | [9](notebooks/MohamadGhannam_22040301195_TraceX_FET445_9.ipynb) · Extra Trees ile öznitelik önemi |
| Raha Alhussain | Öznitelik türetme ve ortak ön işleme ([4](notebooks/RahaAlhussain_22040301004_TraceX_FET445_4.ipynb)) | [10](notebooks/RahaAlhussain_22040301004_TraceX_FET445_10.ipynb) · L1 düzenlemeli lojistik regresyon |
| Roula Haji | Ortak öznitelik seçimi altyapısı ([5](notebooks/RoulaHaji_23040301004_TraceX_FET445_5.ipynb)) | [11](notebooks/RoulaHaji_23040301004_TraceX_FET445_11.ipynb) · ANOVA F testi |

### Ortak ve bireysel çalışmalar

- **1–8. defterler** üç deneyin ortak veri hazırlama ve değerlendirme adımlarını kapsar. Ekip, 8. defterdeki seçimsiz model sonuçlarını referans aldı.
- **9–11. defterlerde** her üye kendi seçim yöntemiyle aynı dört sınıflandırıcıyı değerlendirdi. Böylece her yöntemin etkisi aynı modelin seçimsiz sonucuyla karşılaştırılabildi.
- **12–13. defterler** üç üyenin sonuçlarını bir araya getirir. Ekip 12. defterde yöntemleri karşılaştırdı. 13. defter sınırlı ayar aramasını ve seçilen tek modelin test sonuçlarını gösterir.

## 11. Sonuçlar ve sınırlılıklar

Ön karşılaştırmada L1 ve Random Forest en yüksek ortalama
AP değerini elde etti (0,550449). Eğitim bütçesi nedeniyle
kısa taramada ANOVA ve 16 ağaçlı Random Forest kullanıldı.
İki derinliğin üçer kattaki sonuçları `results/fast13/cv.csv`
dosyasındadır. Derinlik 14 her üç katta derinlik 10’u geçti.
Nihai model 472.432 eğitim kaydında yeniden öğrenildi.

| Değerlendirme | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Çapraz doğrulama ortalaması | 0,547607 | 0,213241 | 0,723472 | 0,329373 |
| Ayrılmış test | 0,558844 | 0,205314 | 0,747883 | 0,322181 |

118.108 test işleminde 3.091 dolandırıcılık yakalandı,
1.042 vaka gözden kaçtı ve 11.964 yanlış alarm oluştu.
[Hata matrisi ve öznitelik önemleri](figures/fast13/test.png)
ile [test tablosu](results/fast13/test.csv) bu sonuçları özetler.

Proje önerisindeki kronolojik veri ayrımı, güncellenen
değerlendirme ölçütlerine uyum amacıyla tabakalı veri
ayrımıyla değiştirilmiştir.

Önceki keşifsel analizler pilot çalışma olarak
değerlendirilmiştir. Yeni test kümesindeki bazı kayıtların
önceki keşifsel analizlerde yer almış olması metodolojik
bir sınırlılıktır.

Rastgele veri ayrımı, zamansal genelleme performansını
doğrudan ölçmemektedir.

## 12. Kaynaklar

[1] IEEE Computational Intelligence Society,
"IEEE-CIS Fraud Detection," Kaggle, 2019.
https://www.kaggle.com/competitions/ieee-fraud-detection

[2] Kaggle, "IEEE-CIS Fraud Detection: Competition Rules."
https://www.kaggle.com/competitions/ieee-fraud-detection/rules
