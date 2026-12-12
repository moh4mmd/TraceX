# TraceX – Teknik Karar Günlüğü

## 01. Proje Ortamının Hazırlanması

| Teknik Karar | Gerekçe |
|---|---|
| Python kullanılması | Veri analizi ve makine öğrenmesi için uygun kütüphane desteği sağlaması. |
| VS Code kullanılması | Python ve Jupyter Notebook entegrasyonunun bulunması. |
| Jupyter Notebook kullanılması | Analizlerin, deneylerin, görselleştirmelerin ve açıklamaların birlikte sunulabilmesi. |
| Sanal ortam (.venv) kullanılması | Bağımlılıkların izole edilmesi ve kütüphane sürümlerinin yönetilmesi. |
| Scikit-learn kullanılması | Veri ön işleme, sınıflandırma, çapraz doğrulama ve performans değerlendirme işlemlerini desteklemesi. |
| Git ve GitHub kullanılması | Sürüm kontrolünün ve ekip içi iş birliğinin sağlanması. |
| Ham verilerin ayrı tutulması | Orijinal veri dosyalarının değiştirilmeden korunması. |
| Veri dosyalarının GitHub'a yüklenmemesi | Veri setinin kullanım koşullarına uygun hareket edilmesi. |
| Modüler klasör yapısının kullanılması | Kod, veri, deney sonuçları ve dokümantasyonun düzenli biçimde yönetilmesi. |


## 02. Veri Setinin Teknik Ön İncelemesi

| Teknik Karar | Gerekçe |
|---|---|
| Taşınabilir dosya yollarının kullanılması | Projenin farklı bilgisayarlarda yeniden çalıştırılabilmesi. |
| Sütun başlıklarının önceden okunması | Veri setinin tamamını belleğe yüklemeden yapısal kontrollerin gerçekleştirilmesi. |
| TransactionID sütununun doğrulanması | İşlem kimliklerinin benzersizliğinin ve veri bütünlüğünün kontrol edilmesi. |
| TransactionDT sütununun incelenmesi | Kronolojik eğitim-test ayrımına uygunluğun doğrulanması. |
| 10.000 kayıtlık teknik örnek kullanılması | Veri tiplerinin ve bellek gereksinimlerinin düşük işlem maliyetiyle incelenmesi. |
| Bellek kullanımının ölçülmesi | Veri yükleme ve model geliştirme aşamalarında kaynak kullanımının planlanması. |
| Veri tipi dönüşümlerinin ertelenmesi | Bilgi kaybının ve gerekçesiz veri dönüşümlerinin önlenmesi. |
| İstatistiksel analizlerin eğitim-test ayrımından sonra yapılması | Veri sızıntısının önlenmesi ve adil model değerlendirmesinin sağlanması. |


## 03. Özniteliklerin Anlaşılması ve Veri Sözlüğü

| Teknik Karar | Gerekçe |
|---|---|
| 394 sütunun anlamsal gruplara ayrılması | Veri setinin yapısının sistematik olarak anlaşılması. |
| Python veri tipi ile istatistiksel türün ayrı değerlendirilmesi | Sayısal olarak saklanan kategorik değişkenlerin yanlış işlenmesinin önlenmesi. |
| TransactionID değişkeninin model girdilerinden çıkarılması | Tanımlayıcı niteliğindeki değişkenin yapay ilişkiler oluşturma riskinin azaltılması. |
| TransactionDT değişkeninin zamansal ayrımda kullanılması | Eğitim ve test kümeleri arasında kronolojik ayrımın sağlanması. |
| Aynı zaman değerindeki işlemlerin aynı zaman bölümünde tutulması | Eğitim ve değerlendirme dönemlerinin kesin olarak ayrılması. |
| İkili özniteliklerin eğitim verisi üzerinde doğrulanması | Veri tiplerine ilişkin varsayımların gerçek değerler üzerinden kontrol edilmesi. |
| Vesta özelliklerinin anlamlarının varsayılmaması | Bilimsel doğruluğun korunması ve yanlış yorumlamanın önlenmesi. |
| Veri sözlüğünün JSON formatında saklanması | Ekip üyeleri arasında ortak ve yeniden kullanılabilir dokümantasyon sağlanması. |
| Temel deneylerde transaction tablosunun kullanılması önerisi | Proje önerisinde belirlenen kapsamın korunması ve işlem maliyetinin sınırlandırılması. |


## 04 — Zamansal Veri Bölme ve Değerlendirme Tasarımı

| Karar | Gerekçe |
|---|---|
| Kronolojik %80/%20 veri ayrımı | Gelecekteki işlemler üzerinde gerçekçi değerlendirme |
| Aynı zaman değerlerinin ayrılmaması | Zamansal örtüşmenin önlenmesi |
| 3 katlı genişleyen pencereli çapraz doğrulama | Zamansal tutarlılık ve işlem maliyetinin dengelenmesi |
| Average Precision temel metriği | Sınıf dengesizliğine uygun değerlendirme |
| Precision, Recall, F1 ve ROC-AUC | Model performansının farklı açılardan incelenmesi |
| Ortalama ve standart sapma | Model performansının ve kararlılığının değerlendirilmesi |
| Ortak Python fonksiyonları | Adil karşılaştırma ve yeniden üretilebilirlik |
| n_jobs=1 | Bellek kullanımının kontrol altında tutulması |

### Uygulama Kuralları

- Nihai test kümesi model geliştirme sırasında kullanılmayacaktır.
- Veri ön işleme ve öznitelik seçimi, çapraz doğrulamanın her eğitim katmanı içerisinde öğrenilecektir.
- Tüm ekip üyeleri aynı zamansal veri ayrımını ve değerlendirme metriklerini kullanacaktır.
- Hiperparametreler ve karar eşikleri yalnızca eğitim ve doğrulama sonuçlarına göre belirlenecektir.
- Eğitim verilerinin satır sırası korunacaktır.
- TransactionID model girişlerinden çıkarılacaktır.
- TransactionDT değişkeninin model girdisi olarak kullanılması daha sonra değerlendirilecektir.


## 05 — Keşifsel Veri Analizi (EDA)

| Karar | Gerekçe |
|---|---|
| Analizlerin yalnızca eğitim kümesinde yapılması | Nihai test kümesinin bağımsızlığının korunması |
| Yedi günlük zaman aralıklarının kullanılması | Dolandırıcılık oranındaki zamansal değişimlerin incelenmesi |
| Parçalı veri okuma | Bellek kullanımının azaltılması |
| Sınıflara göre eksik değer analizi | Eksiklik bilgisinin potansiyel katkısının değerlendirilmesi |
| Logaritmik görselleştirme | Sağa çarpık işlem tutarı dağılımının daha anlaşılır gösterilmesi |
| Kategorik frekans analizi | Nadir kategorilerin ve kodlama gereksinimlerinin belirlenmesi |
| 20.000 kayıtlık korelasyon örneği | İşlem maliyetinin azaltılması |
| Mutlak korelasyon eşiği: 0,95 | Güçlü doğrusal ilişkilerin belirlenmesi |
| IQR tabanlı aykırı değer analizi | Sınıflar arasındaki aykırı değer farklılıklarının incelenmesi |
| Aykırı değerlerin otomatik silinmemesi | Potansiyel dolandırıcılık bilgisinin korunması |

### Sonuç

EDA aşamasında ham veri üzerinde herhangi bir değer atama, öznitelik silme veya aykırı değer temizleme işlemi yapılmamıştır.

Veri ön işleme ve öznitelik seçimi yöntemleri, zamansal çapraz doğrulamanın eğitim katmanlarında öğrenilecek ve doğrulama performansına göre değerlendirilecektir.


## 06 — Veri Ön İşleme

| Karar | Gerekçe |
|---|---|
| 371 sayısal ve 20 kategorik öznitelik | Özniteliklerin anlamsal türlerine uygun işlenmesi |
| TransactionDT'nin başlangıç modelinden çıkarılması | Ham zaman değerine doğrudan bağımlılığın önlenmesi |
| Medyan değer ataması | Çarpık dağılımlara ve aykırı değerlere karşı dayanıklılık |
| Eksik değer göstergeleri | Eksiklik bilgisinin korunması |
| Kategorik sabit değer ataması | Eksik kategorilerin temsil edilmesi |
| One-Hot Encoding | Kategoriler arasında yapay sıralama oluşturulmaması |
| Minimum kategori frekansı: 20 | Yüksek kardinalitenin oluşturduğu maliyetin azaltılması |
| İsteğe bağlı ölçeklendirme | Farklı model türlerine uygun ön işleme |
| Float32 ve seyrek matris | Bellek maliyetinin azaltılması |
| ColumnTransformer ve Pipeline | Tekrar kullanılabilirlik ve veri sızıntısının önlenmesi |

### Doğrulama Sonuçları

İlk zamansal doğrulama katmanında 118.108 eğitim ve 118.108 doğrulama kaydı başarıyla işlenmiştir.

Ön işleme sonucunda 2.032 öznitelik elde edilmiş ve eğitim çıktı matrisinin bellek maliyeti %47,27 azaltılmıştır.

Nihai test kümesi kullanılmamıştır. Ön işleme seçeneklerinin tahmin performansına etkisi model geliştirme aşamasında değerlendirilecektir.


## 07 — Öznitelik Seçimi

| Karar | Gerekçe |
|---|---|
| Varyans eşiği: 0 | Sabit özniteliklerin çıkarılması |
| Pearson korelasyon eşiği: 0,95 | Yüksek doğrusal ilişkilerin azaltılması |
| Korelasyon örneklem büyüklüğü: 20.000 | Hesaplama maliyetinin azaltılması |
| Korelasyon seçiminin sayısal özniteliklere uygulanması | Kategorik bilgilerin ve eksik değer göstergelerinin korunması |
| ANOVA F-testi | Özniteliklerin hedef değişken ile ilişkilerinin değerlendirilmesi |
| SelectPercentile: %50 | Denetimli boyut azaltmanın test edilmesi |
| Yapılandırılabilir Pipeline | Farklı seçim yöntemlerinin karşılaştırılabilmesi |
| Eğitim katmanına özel seçim | Veri sızıntısının önlenmesi |

### Doğrulama Sonuçları

İlk zamansal doğrulama katmanında 118.108 eğitim ve 118.108 doğrulama kaydı kullanılmıştır.

Birleşik öznitelik seçimi ile öznitelik sayısı 2.032'den 962'ye düşürülmüş, %52,66 boyut azaltma ve %27,88 eğitim çıktı matrisi bellek tasarrufu sağlanmıştır.

Nihai yöntem, sınıflandırma modellerinin doğrulama performansına göre belirlenecektir.


## 08 — Temel Karşılaştırma Modeli

| Karar | Gerekçe |
|---|---|
| DummyClassifier (most_frequent) | Basit ve yorumlanabilir bir referans model oluşturulması |
| Üç katmanlı zamansal çapraz doğrulama | Diğer modellerle adil karşılaştırma yapılması |
| Average Precision | Dengesiz sınıf dağılımına uygun değerlendirme |
| CSV formatında sonuç kaydı | Model karşılaştırmalarının tekrarlanabilirliği |

### Sonuç

Referans modelin Average Precision değeri 0,0389 ± 0,0011, ROC-AUC değeri ise 0,5000 olarak hesaplanmıştır.

Precision, Recall ve F1-score değerleri sıfırdır.

Nihai test kümesi kullanılmamıştır.