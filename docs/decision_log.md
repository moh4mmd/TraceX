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