# Makine Öğrenmesi ile Çevrim İçi Ödeme İşlemlerinde Dolandırıcılık Tespiti
 
**Ders:** FET445 – Veri Madenciliği
**Ekip Adı:** TraceX
**Proje Türü:** Sınıflandırma (Classification)
 
## 1. Proje Hakkında
 
Bu projede, IEEE-CIS Fraud Detection veri seti kullanılarak çevrim içi ödeme işlemlerindeki dolandırıcılık faaliyetlerinin makine öğrenmesi yöntemleriyle tespit edilmesi amaçlanmaktadır.
 
Veri ön işleme, eksik değerlerin işlenmesi, keşifsel veri analizi (EDA) ve öznitelik seçimi aşamalarının ardından farklı sınıflandırma modelleri geliştirilecek ve performansları karşılaştırılacaktır.
 
## 2. Araştırma Sorusu
 
IEEE-CIS Fraud Detection veri setinde, çevrim içi ödeme işlemlerindeki dolandırıcılığı tespit etmek için hangi makine öğrenmesi tabanlı sınıflandırma yöntemi daha başarılıdır?
 
## 3. Veri Seti
 
**Veri Seti:** IEEE-CIS Fraud Detection
**Kaynak:** Kaggle
**Veri Sağlayıcısı:** Vesta Corporation
 
**Bağlantı:** https://www.kaggle.com/competitions/ieee-fraud-detection/data
 
Eğitim işlem verisinin özellikleri:
 
- 590.540 işlem kaydı
- 394 sütun
- 392 potansiyel giriş özelliği
- Hedef değişken: `isFraud`
- Normal işlemler (`0`): 569.877 (%96,50)
- Dolandırıcılık işlemleri (`1`): 20.663 (%3,50)

Veri setinde sınıf dengesizliği, eksik değerler ve anlamları tam olarak açıklanmamış özellikler bulunmaktadır.
 
### Veri Setinin İndirilmesi
 
1. Kaggle hesabınızla veri seti bağlantısını açın.
2. Yarışma kullanım koşullarını inceleyip kabul edin.
3. `train_transaction.csv` dosyasını indirin.
4. Gerekirse ek kimlik bilgileri için `train_identity.csv` dosyasını kullanın.

Veri dosyaları, Kaggle yarışma kullanım koşulları nedeniyle bu GitHub deposunda paylaşılmamaktadır.
 
## 4. Kullanılacak Yöntemler
 
Modellerin karşılaştırılmasında aşağıdaki yöntemler kullanılacaktır:
 
- **Baseline (Çoğunluk Sınıfı):** Performans karşılaştırması için temel referans modeli.
- **Logistic Regression:** İkili sınıflandırma için doğrusal model.
- **Decision Tree:** Yorumlanabilir karar kurallarına dayalı sınıflandırma modeli.
- **Random Forest:** Birden fazla karar ağacını birleştiren topluluk öğrenmesi modeli.

## 5. Veri Hazırlama ve Analiz
 
Proje kapsamında aşağıdaki işlemler gerçekleştirilecektir:
 
- Veri temizleme ve eksik değerlerin işlenmesi
- Keşifsel Veri Analizi (EDA) ve görselleştirme
- Kategorik değişkenlerin kodlanması
- Gerekli özelliklerin ölçeklendirilmesi
- Öznitelik seçimi
- Sınıf dengesizliğinin incelenmesi ve uygun yöntemlerle ele alınması

Veri sızıntısını önlemek amacıyla öğrenilen ön işleme adımları eğitim verileri ve çapraz doğrulama kapsamında gerçekleştirilecektir.
 
## 6. Model Değerlendirme
 
Etiketli eğitim verisi, `TransactionDT` değişkenine göre kronolojik olarak %80 eğitim ve %20 nihai test verisine ayrılacaktır.
 
Eğitim verileri üzerinde 3 katlı zaman serisi çapraz doğrulaması uygulanacaktır.
 
Modeller aşağıdaki performans metrikleriyle değerlendirilecektir:
 
- Average Precision (AP)
- Precision
- Recall
- F1-Score
- ROC-AUC

Sınıf dengesizliği nedeniyle temel değerlendirme metriği olarak Average Precision kullanılacaktır.
 
## 7. Ekip Üyeleri ve Görev Dağılımı

|Ekip Üyesi|Sorumluluk|
|---|---|
|Raha Al Hussain|Veri temizleme, eksik değerlerin işlenmesi, Logistic Regression|
|Roula Hajı|Öznitelik seçimi, Decision Tree|
|Mohamad Ghannam|Keşifsel Veri Analizi (EDA), görselleştirme, Random Forest|
 
Veri hazırlama, model karşılaştırması, raporlama ve sunum çalışmaları ekip üyeleri tarafından ortak yürütülecektir.
 
## 8. Proje Durumu
 
Proje, öneri ve planlama aşamasındadır.
 
Veri analizi, model geliştirme, performans karşılaştırması ve yeniden üretilebilir çalıştırma talimatları proje ilerledikçe bu depoya eklenecektir.
 
## 9. Kaynaklar
 
[1] IEEE Computational Intelligence Society, "IEEE-CIS Fraud Detection," Kaggle, 2019.
https://www.kaggle.com/competitions/ieee-fraud-detection
 
[2] Kaggle, "IEEE-CIS Fraud Detection: Competition Rules."
https://www.kaggle.com/competitions/ieee-fraud-detection/rules
