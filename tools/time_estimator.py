from typing import Dict, List


def estimate_stage_times(
    n_rows_raw: int,
    n_features: int,
    n_classes: int,
    execution_mode: str,
    has_api_key: bool,
) -> Dict[str, object]:
    """
    Veri setinin satır sayısına (n), öznitelik sayısına (p), sınıf sayısına (K) ve
    seçilen çalışma moduna göre her ajan aşamasının gerçekçi tahmini süresini hesaplar.
    """
    n_eff = min(n_rows_raw, 6000) if execution_mode == "fast_demo" else n_rows_raw
    n_folds = 5 if execution_mode == "fast_demo" else 10
    tree_factor = 0.5 if execution_mode == "fast_demo" else 1.0

    # Ölçek katsayısı: 6.000 satır × 30 özellik × 5 katlama referans (~55 sn gerçek ölçümümüz!)
    work_units = (n_eff / 6000.0) * max(0.4, n_features / 25.0) * (n_folds / 5.0) * max(1.0, n_classes / 3.0)

    t_plan = 4.5 if has_api_key else 1.0
    t_eda = round(max(1.5, 2.0 * (n_eff / 10000.0)), 1)
    # GradientBoosting ve SVM Nyström satır sayısıyla doğrusal-üstü artar
    t_cv8 = round(max(4.0, 32.0 * work_units * tree_factor + (n_eff / 2000.0) ** 1.15), 1)
    t_koak = round(max(2.0, 12.0 * work_units * 0.6), 1)
    t_diag = round(max(2.5, 11.0 * work_units * 0.5), 1)
    t_critic = 5.0 if has_api_key else 1.0
    t_writer = 9.0 if has_api_key else 3.5

    stages: List[Dict[str, object]] = [
        {"asama": "1. 🧪 Veri Analizi & Gemini Planlayıcı Ajan", "tahmini_sn": round(t_eda + t_plan, 1)},
        {"asama": f"2. ⚙️ 8 Sınıflandırıcı {n_folds}-Kat Çapraz Doğrulama", "tahmini_sn": t_cv8},
        {"asama": "3. 🎯 KÖAK (CFS) Öznitelik Seçimi Deneyi", "tahmini_sn": t_koak},
        {"asama": "4. 🔬 Sızıntı, Aşırı Öğrenme & Permütasyon Analizi", "tahmini_sn": t_diag},
        {"asama": "5. 📊 Görsel Denetçi Ajan (Grafik Kontrolü)", "tahmini_sn": t_critic},
        {"asama": "6. 📝 Akademik Yazar Ajan (DOCX & PDF Üretimi)", "tahmini_sn": t_writer},
    ]
    total_sec = round(sum(float(s["tahmini_sn"]) for s in stages), 1)

    if total_sec < 60:
        human_total = f"~{int(round(total_sec))} saniye"
    else:
        human_total = f"~{total_sec / 60.0:.1f} dakika ({int(round(total_sec))} sn)"

    return {
        "analiz_edilecek_satir": n_eff,
        "katlama_sayisi": n_folds,
        "stages": stages,
        "toplam_sn": total_sec,
        "toplam_metin": human_total,
    }
