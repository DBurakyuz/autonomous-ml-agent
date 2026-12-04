# 🤖 Otonom Makine Öğrenmesi ve Akademik Rapor Ajanı (`OtonomMLAjani`)

**LangGraph + Resmi Google GenAI SDK (`google-genai`)** kullanılarak geliştirilmiş, `%100` ücretsiz katmanda (*Free Tier*) çalışan çoklu yapay zekâ ajanı (Multi-Agent) sistemi.

Kullanıcının verdiği bir araştırma konusundan (veya yüklediği CSV dosyasından) başlayarak veri setini bulur, sızıntısız (`Pipeline`) 8 sınıflandırıcıyı ve KÖAK öznitelik seçimini çalıştırır, 200 dpi Türkçe bilimsel grafikleri çizer, görsel denetim yapar ve sıfır halüsinasyonla **GU J Sci, Part C** formatında **`Rapor_Otonom.docx` + `Rapor_Otonom.pdf`** üretir.

---

## Mimari (5 Uzman LangGraph Düğümü + Koşullu Öz-Onarım Döngüsü)

1. **`dataset_agent` (🔍 Veri Keşif Ajanı):** Konuya göre yerel CSV deposunu, Kaggle (`kagglehub` / Kaggle API) veya API anahtarsız ücretsiz **OpenML** kataloğunu tarayıp veri setini indirir.
2. **`eda_planner_agent` (🧪 Veri Analisti & Planlayıcı Ajan):** Veri şemasını çıkarır; `gemini-4-hydrogen` yapılandırılmış JSON çıktısı (`ExperimentPlan`) ile hedef sütunu, çıkarılacak kimlik/sızıntı sütunlarını ve türetilecek özellikleri planlar.
3. **`ml_engineer_agent` (⚙️ ML Mühendisi Ajan):** Ders Notundaki 8 sınıflandırıcı + `Dummy` referansı, 9 ölçüt (`Accuracy`, `Precision`, `Recall`, `Specificity`, `F1`, `MCC`, `Kappa`, `AUROC`, `AUPR`), `KÖAK (CFS)`, ölçekleme/SMOTE sızıntısı, aşırı öğrenme (`max_depth`) ve `Prevalans–PPV` analizlerini içeren `proje_otonom.py` betiğini üretip çalıştırır.
4. **`critic_vision_agent` (📊 Denetçi & Görsel Kontrol Ajanı):** Hata oluşursa planı onarıp koşullu ok (`conditional_edges`) ile tekrar `ml_engineer_agent` düğümüne gönderir (*Self-Healing*); başarılıysa `gemini-4-hydrogen` görsel yeteneğiyle üretilen grafikleri denetler.
5. **`academic_writer_agent` (📝 Akademik Yazar Ajan):** Yalnızca `sonuclar.json` içindeki gerçek sayıları kullanarak yorum metinlerini yazar ve Word OMML denklemli **`Rapor_Otonom.docx`** + **`Rapor_Otonom.pdf`** üretir.

---

## Kurulum ve Çalıştırma (Ücretsiz)

1. **Ücretsiz Gemini API Anahtarı Alın (Kredi Kartsız):**
   - https://aistudio.google.com/apikey adresinden `Create API key` ile anahtarınızı alın.
   - `.env.example` dosyasını `.env` olarak kopyalayıp `GEMINI_API_KEY=...` satırına yapıştırın (veya doğrudan Streamlit sol menüsünden girin).

2. **Uygulamayı Başlatın:**
```powershell
cd c:\Users\Burak\OtonomMLAjani
.\.venv\Scripts\streamlit.exe run app.py
```
