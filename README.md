# TraceX – Çevrim İçi Ödeme İşlemlerinde Dolandırıcılık Tespiti

**Ders:** FET445 – Veri Madenciliği  
**Ekip Adı:** TraceX  
**Proje Türü:** İkili Sınıflandırma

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
prosedürünü kullanacaktır:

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
ortak referans olarak korunacaktır.

Aktif modelleme çalışmalarında
`build_selection_pipeline()` kullanılacaktır.

Ön işleme ve öznitelik seçimi, veri sızıntısını önlemek
amacıyla çapraz doğrulama Pipeline'ı içerisinde uygulanacaktır.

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
aynı çapraz doğrulama katmanlarını kullanacaktır.

Sınıf dengesizliği, model geliştirme sırasında
eğitim katmanları içerisinde class_weight yaklaşımı
ile ele alınacaktır.

Ortak değerlendirme metrikleri:

- Average Precision (AP)
- Precision
- Recall
- F1-Score

Çapraz doğrulama sonuçları ortalama ve standart
sapma olarak raporlanacaktır.

Hiperparametre seçimi yalnızca eğitim kümesi üzerinde
gerçekleştirilecektir. Nihai test kümesi, model seçimi
tamamlandıktan sonra seçilen nihai modellerin
değerlendirilmesi amacıyla kullanılacaktır.

## 7. Modelleme Planı

Her ekip üyesi aşağıdaki modelleri kendi öznitelik
seçim yaklaşımı ve ortak referans kümesi ile
karşılaştıracaktır.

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

Geliştirme sırasında kullanılan Notebook kayıtlarında
Python 3.14.4 sürümü bulunmaktadır.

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

## 10. Ekip ve Görev Dağılımı

| Ekip Üyesi | Sorumluluk Alanı | Bireysel Seçim Yöntemi |
|---|---|---|
| Mohamad Ghannam | EDA ve ortak değerlendirme güncellemeleri | Extra Trees |
| Raha Alhussain | Veri ön işleme | L1 Regularization |
| Roula Haji | Öznitelik seçimi | ANOVA F-test |

Her ekip üyesi dört sınıflandırma modelini geliştirecek,
değerlendirecek ve sonuçlarını raporlayacaktır.

Bireysel katkılar final raporunda gerçekleştirilen
fiili çalışmalara göre belirtilecektir.

## 11. Proje Durumu ve Sınırlılıklar

Ortak veri hazırlama ve değerlendirme altyapısı tamamlanmıştır.

Bireysel model geliştirme çalışmaları bir sonraki aşamada
gerçekleştirilecektir.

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
