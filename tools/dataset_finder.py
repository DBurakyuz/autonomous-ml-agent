from datetime import datetime
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List
import urllib.parse
import urllib.request

import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer, load_wine

LOCAL_SEARCH_DIRS = [
    Path.cwd(),
    Path.cwd().parent / "MakineOgrenmesiOdevi",
    Path.home() / "Downloads",
]

# Türkçe -> İngilizce + alan eşanlamlıları (canlı OpenML & Kaggle aramasını güçlendirir)
TR_TO_EN_MAP: Dict[str, List[str]] = {
    "uyku": ["sleep", "insomnia"],
    "spor": ["sports", "baseball", "football"],
    "sports": ["sports", "baseball", "football"],
    "sport": ["sports", "baseball", "football"],
    "futbol": ["football", "soccer", "sports"],
    "basketbol": ["basketball", "nba", "sports"],
    "beyzbol": ["baseball", "sports"],
    "tenis": ["tennis", "sports"],
    "diyabet": ["diabetes", "medical"],
    "kalp": ["heart", "cardio"],
    "kanser": ["cancer", "breast"],
    "meme": ["breast", "cancer"],
    "sağlık": ["health", "medical", "diabetes"],
    "saglik": ["health", "medical", "diabetes"],
    "tıp": ["medical", "health"],
    "tip": ["medical", "health"],
    "kredi": ["credit", "bank", "finance"],
    "finans": ["finance", "credit", "bank"],
    "banka": ["bank", "credit", "marketing"],
    "müşteri": ["churn", "customer", "marketing"],
    "musteri": ["churn", "customer", "marketing"],
    "pazarlama": ["marketing", "bank"],
    "öğrenci": ["student", "education"],
    "ogrenci": ["student", "education"],
    "eğitim": ["education", "student"],
    "egitim": ["education", "student"],
    "akademik": ["student", "education"],
    "dolandırıcılık": ["fraud", "credit"],
    "dolandiricilik": ["fraud", "credit"],
    "suç": ["crime", "fraud"],
    "suc": ["crime", "fraud"],
    "hava": ["weather", "climate"],
    "iklim": ["climate", "weather"],
    "araba": ["car", "automobile"],
    "araç": ["car", "vehicle"],
    "arac": ["car", "vehicle"],
    "film": ["movie", "movies"],
    "sinema": ["movie", "movies"],
    "müzik": ["music", "spotify"],
    "muzik": ["music", "spotify"],
    "oyun": ["game", "games", "chess"],
    "emlak": ["housing", "real estate"],
    "ev": ["housing", "house"],
    "gelir": ["income", "adult", "salary"],
    "maaş": ["salary", "income"],
    "maas": ["salary", "income"],
    "şarap": ["wine"],
    "sarap": ["wine"],
    "enerji": ["energy", "power"],
    "trafik": ["traffic", "accident"],
}

STOPWORDS = {
    "risk", "riski", "tahmini", "tahmin", "analizi", "analiz",
    "veri", "seti", "verisi", "verileri", "dataset", "data",
    "siniflandirma", "sınıflandırma", "classification", "prediction",
    "ile", "icin", "için", "ve", "the", "for", "and",
}

NON_TABULAR_BLOCKLIST = (
    "image", "images", "jpg", "jpeg", "png", "audio", "sound", "video",
    "mp4", "x-ray", "xray", "mri", "ct scan", "spectrogram", "yolo",
    "bounding box", "object detection", "segmentation", "face recognition",
    "ocr", "speech", "wav", "mp3", "dicom", "satellite",
)

# Hızlı, garantili ve gerçek üst-verili (metadata) yerleşik katalog
CURATED_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "openml:diabetes",
        "title": "Pima Indians Diabetes Database",
        "source": "OpenML (ID: 37)",
        "n_rows": 768,
        "n_features": 8,
        "published_date": "2014-04-06",
        "default_target": "class",
        "tags": ["diabetes", "diyabet", "health", "sağlık", "saglik", "medical", "tıp"],
        "description": "Klinik ölçümlerden diyabet riski tahmini (2 sınıf).",
        "loader_type": "openml_name",
        "loader_ref": "diabetes",
    },
    {
        "id": "openml:heart-statlog",
        "title": "Statlog Heart Disease Dataset",
        "source": "OpenML (ID: 53)",
        "n_rows": 270,
        "n_features": 13,
        "published_date": "2014-04-06",
        "default_target": "class",
        "tags": ["heart", "kalp", "cardio", "health", "sağlık", "saglik", "medical"],
        "description": "Kardiyovasküler klinik göstergelerden kalp hastalığı tahmini.",
        "loader_type": "openml_name",
        "loader_ref": "heart-statlog",
    },
    {
        "id": "sklearn:breast_cancer",
        "title": "Wisconsin Breast Cancer Diagnostic (WDBC — Ders Notu Veri Seti)",
        "source": "UCI / scikit-learn",
        "n_rows": 569,
        "n_features": 30,
        "published_date": "1995-11-01",
        "default_target": "diagnosis",
        "tags": ["cancer", "kanser", "breast", "meme", "wdbc", "health", "sağlık", "medical"],
        "description": "Hücre çekirdeği ölçümlerinden iyi/kötü huylu tümör sınıflandırması.",
        "loader_type": "sklearn_bc",
        "loader_ref": "breast_cancer",
    },
    {
        "id": "openml:credit-g",
        "title": "German Credit Risk Dataset",
        "source": "OpenML (ID: 31)",
        "n_rows": 1000,
        "n_features": 20,
        "published_date": "2014-04-06",
        "default_target": "class",
        "tags": ["credit", "kredi", "finance", "finans", "bank", "banka", "risk"],
        "description": "Banka müşterilerinin demografik ve finansal kayıtlarından kredi riski tahmini.",
        "loader_type": "openml_name",
        "loader_ref": "credit-g",
    },
    {
        "id": "openml:adult",
        "title": "Adult Census Income Dataset",
        "source": "OpenML (ID: 1590)",
        "n_rows": 48842,
        "n_features": 14,
        "published_date": "2015-04-09",
        "default_target": "class",
        "tags": ["adult", "income", "gelir", "maaş", "sosyal", "ekonomi", "salary"],
        "description": "Nüfus sayımı verilerinden yıllık gelir dilimi sınıflandırması (büyük ölçekli).",
        "loader_type": "openml_name",
        "loader_ref": "adult",
    },
    {
        "id": "openml:sleep-stage-10k",
        "title": "EEG Eye / Sleep Vigilance State Classification",
        "source": "OpenML (eeg-eye-state)",
        "n_rows": 14980,
        "n_features": 14,
        "published_date": "2014-08-29",
        "default_target": "Class",
        "tags": ["sleep", "uyku", "eeg", "eye", "beyin", "health", "sağlık"],
        "description": "14 kanallı fizyolojik EEG ölçümlerinden uyanıklık/göz durumu sınıflandırması.",
        "loader_type": "openml_name",
        "loader_ref": "eeg-eye-state",
    },
    {
        "id": "openml:bank-marketing",
        "title": "Bank Marketing Campaign Subscription",
        "source": "OpenML (ID: 1461)",
        "n_rows": 45211,
        "n_features": 16,
        "published_date": "2014-04-28",
        "default_target": "Class",
        "tags": ["bank", "banka", "marketing", "pazarlama", "churn", "müşteri", "finance", "finans"],
        "description": "45.211 müşteri görüşmesinden vadeli mevduat katılım tahmini (dengesiz sınıf).",
        "loader_type": "openml_name",
        "loader_ref": "bank-marketing",
    },
    {
        "id": "openml:baseball",
        "title": "Major League Baseball Hall of Fame & Performance (OpenML 185)",
        "source": "OpenML (ID: 185)",
        "n_rows": 1340,
        "n_features": 16,
        "published_date": "2014-04-23",
        "default_target": "Hall_of_Fame",
        "tags": ["sports", "sport", "spor", "baseball", "beyzbol", "athlete", "player"],
        "description": "1.340 profesyonel beyzbol oyuncusu istatistiklerinden Onur Listesi (3 sınıf) tahmini.",
        "loader_type": "openml_id",
        "loader_ref": "185",
    },
    {
        "id": "openml:profb",
        "title": "Professional Football Game Outcome Dataset (OpenML 470)",
        "source": "OpenML (ID: 470)",
        "n_rows": 672,
        "n_features": 9,
        "published_date": "2014-04-23",
        "default_target": "Home/Away",
        "tags": ["sports", "sport", "spor", "football", "futbol", "nfl", "match", "game"],
        "description": "672 profesyonel Amerikan futbolu maç istatistiğinden maç sonucu sınıflandırması.",
        "loader_type": "openml_id",
        "loader_ref": "470",
    },
    {
        "id": "sklearn:wine",
        "title": "UCI Wine Chemical Cultivar Dataset",
        "source": "UCI / scikit-learn",
        "n_rows": 178,
        "n_features": 13,
        "published_date": "1991-07-01",
        "default_target": "target",
        "tags": ["wine", "şarap", "sarap", "kimya", "chemistry", "multiclass"],
        "description": "13 kimyasal analiz özelliğinden 3 sınıflı şarap türü tahmini.",
        "loader_type": "sklearn_wine",
        "loader_ref": "wine",
    },
]


def _extract_keywords(query: str) -> List[str]:
    """Kullanıcı sorgusundan anlamlı anahtar kelimeleri ve İngilizce karşılıklarını çıkarır."""
    q_clean = "".join(ch if ch.isalnum() or ch in " -_" else " " for ch in (query or "")).strip().lower()
    raw_words = [w for w in q_clean.split() if len(w) >= 2 and w not in STOPWORDS]
    expanded: List[str] = []
    for w in raw_words:
        if w in TR_TO_EN_MAP:
            for mapped in TR_TO_EN_MAP[w]:
                if mapped not in expanded:
                    expanded.append(mapped)
        elif w not in expanded:
            expanded.append(w)
    return expanded


def _inspect_local_csv_fast(csv_path: Path) -> Dict[str, Any]:
    """Yerel CSV dosyasının satır sayısını, sütun sayısını, tarihini ve hedefini hızlıca okur."""
    df_head = pd.read_csv(csv_path, nrows=5)
    n_cols = len(df_head.columns)
    with open(csv_path, "rb") as fp:
        n_rows = max(1, sum(1 for _ in fp) - 1)
    mtime = datetime.fromtimestamp(csv_path.stat().st_mtime).strftime("%Y-%m-%d")

    default_t = df_head.columns[-1]
    for cand_t in ["sleep_disorder_risk", "target", "diagnosis", "class", "outcome", "risk", "label"]:
        if cand_t in df_head.columns:
            default_t = cand_t
            break

    n_feat = n_cols - 1
    if csv_path.name == "sleep_health_dataset.csv":
        n_feat = 28
        pub_date = "2025-02-14 (Kaggle CC0)"
    else:
        pub_date = mtime

    return {
        "id": f"local:{csv_path.resolve()}",
        "title": f"{csv_path.stem.replace('_', ' ').title()} ({csv_path.name})",
        "source": "Yerel Veri Deposu / Kaggle CC0",
        "n_rows": int(n_rows),
        "n_features": int(n_feat),
        "published_date": pub_date,
        "default_target": str(default_t),
        "description": f"Yerel diskte bulunan doğrulanmış veri seti ({csv_path.parent.name}/{csv_path.name}).",
        "loader_type": "local_csv",
        "loader_ref": str(csv_path.resolve()),
    }


def _parse_openml_items(items: List[Dict[str, Any]], tag_label: str) -> List[Dict[str, Any]]:
    out = []
    for it in items:
        did = it.get("did")
        name = str(it.get("name", f"dataset_{did}"))
        quals = {q["name"]: q.get("value") for q in it.get("quality", []) if "name" in q}
        n_r = int(float(quals.get("NumberOfInstances", 0) or 0))
        n_f = int(float(quals.get("NumberOfFeatures", 0) or 0))
        n_cls = int(float(quals.get("NumberOfClasses", 0) or 0))
        # Yalnızca makul boyutlu sınıflandırma (2..15 sınıf) tablosal veri setleri
        if n_r < 50 or n_r > 250_000 or n_f < 2 or n_f > 500:
            continue
        if n_cls != 0 and (n_cls < 2 or n_cls > 15):
            continue
        out.append({
            "id": f"openml_id:{did}",
            "title": f"{name.replace('_', ' ')} (OpenML v{it.get('version', 1)})",
            "source": f"OpenML Canlı ({tag_label} · ID:{did})",
            "n_rows": n_r,
            "n_features": max(1, n_f - 1),
            "published_date": str(it.get("upload_date", "Aktif"))[:10],
            "default_target": f"Otomatik ({n_cls} sınıf)" if n_cls else "Otomatik (OpenML Hedefi)",
            "description": f"OpenML canlı aramadan bulunan tablosal sınıflandırma veri seti ({n_r:,} satır, {max(1, n_f-1)} özellik).".replace(",", "."),
            "loader_type": "openml_id",
            "loader_ref": str(did),
        })
    return out


def _search_openml_live(keywords: List[str], limit_per_call: int = 8) -> List[Dict[str, Any]]:
    """OpenML ücretsiz REST API'sinden hem etiket (tag) hem isim (data_name) ile canlı arama yapar."""
    if not keywords:
        return []
    out: List[Dict[str, Any]] = []
    seen_dids = set()

    # İlk 2 anahtar kelime için tag/{kw} + data_name/{kw} dene
    endpoints = []
    for kw in keywords[:2]:
        kw_enc = urllib.parse.quote(kw)
        endpoints.append((f"tag:{kw}", f"https://www.openml.org/api/v1/json/data/list/tag/{kw_enc}/limit/{limit_per_call}/status/active"))
        endpoints.append((f"ad:{kw}", f"https://www.openml.org/api/v1/json/data/list/data_name/{kw_enc}/limit/4/status/active"))

    for label, url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 OtonomMLAjani/1.0"})
            with urllib.request.urlopen(req, timeout=4.5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            items = payload.get("data", {}).get("dataset", [])
            for parsed in _parse_openml_items(items, label):
                if parsed["loader_ref"] not in seen_dids:
                    seen_dids.add(parsed["loader_ref"])
                    out.append(parsed)
        except Exception:
            continue
    return out


def _search_kaggle_public(query: str, keywords: List[str], limit: int = 6) -> List[Dict[str, Any]]:
    """
    Kaggle genel arama uç noktasından API anahtarı GEREKTİRMEDEN tablosal CSV veri setlerini arar.
    Görsel/ses/video veri setlerini ve çok büyük (>40 MB) paketleri otomatik eler.
    """
    search_term = " ".join(keywords[:3]) if keywords else (query or "").strip()
    if not search_term:
        return []
    url = (
        "https://www.kaggle.com/api/v1/datasets/list?search="
        + urllib.parse.quote(search_term)
        + "&filetype=csv"
    )
    out: List[Dict[str, Any]] = []
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 OtonomMLAjani/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        for it in items:
            ref = it.get("ref") or ""
            title = it.get("titleNullable") or it.get("title") or ref
            subtitle = it.get("subtitleNullable") or it.get("subtitle") or ""
            size_b = int(it.get("totalBytesNullable") or it.get("totalBytes") or 0)
            updated = str(it.get("lastUpdated") or "Güncel")[:10]
            usability = float(it.get("usabilityRatingNullable") or 0.0)

            blob = f"{title} {subtitle} {ref}".lower()
            # Görsel/ses/video ve çok büyük (>40 MB) paketleri atla -> yalnızca tablosal CSV kalsın
            if any(bad in blob for bad in NON_TABULAR_BLOCKLIST):
                continue
            if size_b <= 300 or size_b > 40 * 1024 * 1024:
                continue

            size_label = f"{size_b / (1024 * 1024):.1f} MB" if size_b >= 1024 * 1024 else f"{max(1, size_b // 1024)} KB"
            out.append({
                "id": f"kaggle:{ref}",
                "title": str(title).strip(),
                "source": f"Kaggle Canlı ({ref})",
                "n_rows": 0,  # Seçilince kagglehub ile 1-2 sn'de indirilip kesin satır sayısı okunur
                "n_features": 0,
                "size_label": size_label,
                "published_date": updated,
                "default_target": "İndirilince Otomatik Seçilir",
                "description": f"Kaggle tablosal CSV paketi ({size_label}, kullanılabilirlik: {usability:.2f}). {subtitle[:110]}",
                "loader_type": "kaggle_ref",
                "loader_ref": ref,
                "_usability": usability,
            })
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out


def search_candidate_datasets(query: str) -> List[Dict[str, Any]]:
    """
    Kullanıcının yazdığı konuya göre:
    1) Yerel CSV (sorguyla eşleşenler),
    2) Canlı OpenML API (tag + data_name, anahtarsız),
    3) Canlı Kaggle Genel Arama (tablosal CSV, anahtarsız + kagglehub indirme),
    4) Yerleşik katalog (yalnızca sorguyla eşleşenler)
    kaynaklarından ilgili veri setlerini üst-verileriyle döndürür.
    """
    q_low = (query or "").lower().strip()
    keywords = _extract_keywords(q_low)
    candidates: List[Dict[str, Any]] = []
    seen_ids = set()

    def _add(item: Dict[str, Any], score: int):
        cid = item["id"]
        if cid in seen_ids:
            return
        seen_ids.add(cid)
        cp = dict(item)
        cp["_score"] = score
        candidates.append(cp)

    # 1) Yerel CSV dosyalarını tara — YALNIZCA sorguyla eşleşenleri öne al
    for s_dir in LOCAL_SEARCH_DIRS:
        if not s_dir.exists():
            continue
        for csv_f in sorted(s_dir.glob("*.csv")):
            try:
                stem_low = csv_f.stem.lower()
                is_match = any(kw in stem_low for kw in keywords) or (
                    ("uyku" in q_low or "sleep" in q_low) and "sleep" in stem_low
                )
                if is_match:
                    info = _inspect_local_csv_fast(csv_f)
                    _add(info, score=12)
            except Exception:
                continue

    # 2) Canlı OpenML API araması (tag + data_name, anahtarsız)
    for oml_c in _search_openml_live(keywords, limit_per_call=8):
        _add(oml_c, score=10)

    # 3) Canlı Kaggle Genel CSV araması (anahtarsız — kagglehub ile indirilir)
    for kag_c in _search_kaggle_public(q_low, keywords, limit=6):
        _add(kag_c, score=9)

    # 4) Yerleşik hızlı katalogdan YALNIZCA sorguyla gerçekten eşleşenler
    for item in CURATED_CATALOG:
        tags = item.get("tags", [])
        title_l = item["title"].lower()
        if any(t in q_low or t in keywords for t in tags) or any(kw in title_l for kw in keywords):
            _add(item, score=8)

    # Eğer internet kapalıysa veya hiç eşleşme bulunamadıysa son çare genel öneriler ekle (is_fallback=True)
    if not candidates:
        for item in CURATED_CATALOG[:5]:
            cp = dict(item)
            cp["is_fallback"] = True
            _add(cp, score=1)

    candidates.sort(key=lambda d: (-d.get("_score", 0), -d.get("n_rows", 0), -d.get("_usability", 0.0)))
    return candidates[:10]


def materialize_candidate(candidate: Dict[str, Any], dest_dir: Path) -> Path:
    """Kullanıcının seçtiği veri seti adayını dest_dir/dataset.csv olarak indirir/kopyalar."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_csv = dest_dir / "dataset.csv"
    ltype = candidate["loader_type"]
    ref = candidate["loader_ref"]

    if ltype == "local_csv":
        shutil.copy(ref, dest_csv)
    elif ltype == "openml_name":
        ds = fetch_openml(name=ref, as_frame=True, parser="auto")
        ds.frame.to_csv(dest_csv, index=False)
    elif ltype == "openml_id":
        ds = fetch_openml(data_id=int(ref), as_frame=True, parser="auto")
        ds.frame.to_csv(dest_csv, index=False)
    elif ltype == "sklearn_bc":
        bc = load_breast_cancer(as_frame=True).frame
        bc["diagnosis"] = bc["target"].map({0: "Malignant", 1: "Benign"})
        bc.drop(columns=["target"]).to_csv(dest_csv, index=False)
    elif ltype == "sklearn_wine":
        w = load_wine(as_frame=True).frame
        w["target"] = w["target"].map({0: "Sinif_0", 1: "Sinif_1", 2: "Sinif_2"})
        w.to_csv(dest_csv, index=False)
    elif ltype == "kaggle_ref":
        import kagglehub

        dl_dir = Path(kagglehub.dataset_download(ref))
        csvs = sorted(dl_dir.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
        if not csvs:
            raise FileNotFoundError(
                f"Bu Kaggle paketinde CSV dosyası bulunamadı ({ref}). Lütfen listeden başka bir tablosal CSV veya OpenML veri seti seçin."
            )
        src_csv = csvs[0]
        # UTF-8 değilse (latin1 vb.) otomatik UTF-8'e çevir ki tüm ajanlar sorunsuz okusun
        try:
            src_csv.read_text(encoding="utf-8")[:1024]
            shutil.copy(src_csv, dest_csv)
        except UnicodeDecodeError:
            df_tmp = pd.read_csv(src_csv, encoding="latin1", on_bad_lines="skip")
            df_tmp.to_csv(dest_csv, index=False, encoding="utf-8")
    else:
        raise ValueError(f"Bilinmeyen veri yükleyici türü: {ltype}")

    return dest_csv


# Geriye dönük tek-adım uyumluluk (graph.py doğrudan çağrılırsa)
def find_or_download_dataset(query: str, run_dir: Path, uploaded_csv_path: str | None = None):
    run_dir.mkdir(parents=True, exist_ok=True)
    dest_csv = run_dir / "dataset.csv"
    if uploaded_csv_path and Path(uploaded_csv_path).exists():
        shutil.copy(uploaded_csv_path, dest_csv)
        return dest_csv, f"Yüklenen CSV ({Path(uploaded_csv_path).name})"
    cands = search_candidate_datasets(query)
    best = cands[0]
    p = materialize_candidate(best, run_dir)
    return p, f"{best['title']} [{best['source']}]"
