from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field


class DerivedRatioSpec(BaseModel):
    new_name: str = Field(description="Yeni türetilecek sütun adı (snake_case).")
    turkish_label: str = Field(description="Yeni sütunun Türkçe açıklaması.")
    op: str = Field(description="İşlem türü: 'ratio' (bölme) veya 'sum' (toplama).")
    col_a: str = Field(description="Birinci kaynak sayısal sütun adı.")
    col_b: str = Field(description="İkinci kaynak sayısal sütun adı.")


class ExperimentPlan(BaseModel):
    report_title_tr: str = Field(description="GU J Sci formatına uygun Türkçe akademik makale başlığı.")
    report_title_en: str = Field(description="İngilizce makale başlığı.")
    target_col: str = Field(description="Tahmin edilecek sınıflandırma hedef (target) sütun adı.")
    drop_cols: List[str] = Field(
        default_factory=list,
        description="Kimlik (ID) veya hedef sızıntısı oluşturabilecek çıkarılacak sütun adları.",
    )
    primary_positive_class: str = Field(
        description="Klinik/uygulama açısından en kritik pozitif veya azınlık sınıfın adı."
    )
    derived_features: List[DerivedRatioSpec] = Field(
        default_factory=list,
        description="Satır içi (sızıntısız) türetilebilecek en fazla 2 anlamlı oran/toplam özelliği.",
    )
    domain_summary_tr: str = Field(
        description="Problemin ve veri setinin 2-3 cümlelik Türkçe bilimsel özeti."
    )
    keywords_tr: List[str] = Field(description="4-5 adet Türkçe anahtar kelime.")
    keywords_en: List[str] = Field(description="4-5 adet İngilizce anahtar kelime.")


class VisionCritique(BaseModel):
    approved: bool = Field(description="Grafikler okunaklı ve eksiksiz mi?")
    visual_notes_tr: str = Field(
        description="Grafiklerin okunabilirliği, renk kontrastı ve bulgu özeti hakkında 2 cümlelik Türkçe değerlendirme."
    )


class AcademicNarrative(BaseModel):
    oz_tr: str = Field(
        description="En fazla 140 kelimelik Türkçe Öz. Yalnızca sağlanan gerçek sayıları kullanmalı."
    )
    abstract_en: str = Field(
        description="Türkçe Öz'ün birebir İngilizce karşılığı (en fazla 145 kelime)."
    )
    giris_tr: str = Field(
        description="Problemin önemi, literatür bağlamı, veri sızıntısı/dengesizlik riskleri ve çalışmanın amacını anlatan 3 paragraflık Türkçe Giriş metni (paragrafları \\n\\n ile ayır)."
    )
    bulgular_yorumu_tr: str = Field(
        description="Tablolardaki gerçek sayılara dayanarak model sıralamasını, KÖAK etkisini, sızıntı ve aşırı öğrenme deneylerini yorumlayan 3 paragraflık Türkçe tartışma metni (paragrafları \\n\\n ile ayır)."
    )
    sinirliliklar_ve_sonuc_tr: str = Field(
        description="Çalışmanın metodolojik/klinik sınırlılıklarını ve ana sonuçlarını özetleyen 2 paragraflık Türkçe metin (paragrafları \\n\\n ile ayır; 'kanıtlar' yerine 'işaret eder, destekler' kullan)."
    )


class AgentState(TypedDict, total=False):
    # Kullanıcı girdileri
    user_query: str
    uploaded_csv_path: Optional[str]
    selected_dataset_path: Optional[str]
    selected_dataset_source: Optional[str]
    user_target_col: Optional[str]
    user_drop_cols: Optional[List[str]]
    model_name: str
    api_key: str
    execution_mode: str  # "fast_demo" | "full"
    run_dir: str

    # Ajan 1: Veri Keşif çıktıları
    dataset_path: str
    dataset_source: str

    # Ajan 2: EDA & Planlama çıktıları
    schema_profile: Dict[str, Any]
    plan: Dict[str, Any]

    # Ajan 3 & 4: ML Mühendisi + Denetçi çıktıları
    script_path: str
    exec_ok: bool
    exec_error: str
    retry_count: int
    results_json_path: str
    vision_review: Dict[str, Any]

    # Ajan 5: Akademik Yazar çıktıları
    docx_path: str
    pdf_path: str

    # Canlı arayüz logları, adım süreleri ve token kullanımı
    logs: List[str]
    step_timeline: List[Dict[str, Any]]
    token_usage: List[Dict[str, Any]]
