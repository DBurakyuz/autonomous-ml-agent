import json
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

from agents.graph import build_agent_graph, set_progress_callback, set_stop_event
from tools.data_inspector import inspect_dataset
from tools.dataset_finder import materialize_candidate, search_candidate_datasets
from tools.time_estimator import estimate_stage_times

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Otonom ML Araştırma Ajanı",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1180px; }
    .step-pill {
        background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 10px;
        padding: 9px 12px; text-align: center; font-size: 0.85rem; font-weight: 600; color: #334155;
    }
    .step-pill-active {
        background: #eff6ff; border: 2px solid #2563eb; border-radius: 10px;
        padding: 9px 12px; text-align: center; font-size: 0.85rem; font-weight: 700; color: #1d4ed8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def start_background_job(
    csv_path: str,
    csv_source: str,
    query: str,
    target_col: str,
    drop_cols: list,
    model_name: str,
    api_key: str,
    execution_mode: str,
    eta_text: str,
):
    """Önceki çalışan iş varsa durdurur ve yeni 5-ajan LangGraph akışını arka planda otomatik başlatır."""
    old_job = st.session_state.get("active_job")
    if old_job and old_job.get("running"):
        old_job["stop_event"].set()

    ts_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = (BASE_DIR / "runs" / f"run_{ts_id}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    stop_ev = threading.Event()
    job = {
        "running": True,
        "stopped": False,
        "error": "",
        "pct": 5,
        "stage_text": "🚀 Ajan ekibi otomatik başlatıldı...",
        "eta_text": eta_text,
        "target_col": target_col,
        "drop_cols": list(drop_cols),
        "start_time": time.time(),
        "end_time": None,
        "logs": [],
        "final_state": None,
        "stop_event": stop_ev,
        "run_dir": str(run_dir),
    }

    init_state = {
        "user_query": query,
        "selected_dataset_path": csv_path,
        "selected_dataset_source": csv_source,
        "user_target_col": target_col,
        "user_drop_cols": drop_cols,
        "model_name": model_name,
        "api_key": api_key,
        "execution_mode": execution_mode,
        "run_dir": str(run_dir),
        "logs": [],
        "step_timeline": [],
        "token_usage": [],
    }

    def _worker():
        def _cb(pct: int, msg: str):
            job["pct"] = max(0, min(99, int(pct)))
            job["stage_text"] = msg

        set_stop_event(stop_ev)
        set_progress_callback(_cb)
        final_st = dict(init_state)
        try:
            graph = build_agent_graph()
            for event in graph.stream(init_state):
                for _, upd in event.items():
                    final_st.update(upd)
                    lgs = upd.get("logs", [])
                    if lgs:
                        job["logs"] = list(lgs)
                if stop_ev.is_set():
                    break
            job["final_state"] = final_st
            job["stopped"] = stop_ev.is_set()
            if not job["stopped"]:
                job["pct"] = 100
                job["stage_text"] = "✅ Tüm 5 ajan başarıyla tamamlandı!"
            else:
                job["stage_text"] = "⏹️ İşlem kullanıcı tarafından durduruldu."
        except Exception as exc:
            job["error"] = str(exc)
            job["stage_text"] = f"❌ Hata: {exc}"
        finally:
            set_progress_callback(None)
            set_stop_event(None)
            job["end_time"] = time.time()
            job["running"] = False

    t = threading.Thread(target=_worker, daemon=True)
    job["thread"] = t
    st.session_state["active_job"] = job
    st.session_state.pop("last_run_state", None)
    t.start()


# -----------------------------------------------------------------------------
# SOL KENAR ÇUBUĞU (Ayarlar)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Ajan Ayarları")
    env_key = os.environ.get("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Google Gemini API Anahtarı (Ücretsiz)",
        value=env_key,
        type="password",
        placeholder="AIzaSy...",
        help="https://aistudio.google.com/apikey adresinden kredi kartsız ücretsiz alabilirsiniz. Boş bırakırsanız çevrimdışı hızlı şablonla çalışır.",
    )
    model_name = st.selectbox(
        "Gemini Modeli (Free Tier)",
        options=["gemini-4-hydrogen", "gemini-3.5-flash-lite"],
        index=0,
    )
    exec_label = st.radio(
        "Deney Çalışma Modu",
        options=[
            "⚡ Hızlı Canlı Sunum (En fazla 6.000 satır, 5-Kat ÇD)",
            "🔬 Tam Akademik Veri (%100 Satır, 10-Kat ÇD)",
        ],
        index=0,
        help="Hızlı mod büyük veride sınıf oranlarını koruyarak 6.000 satır örnekler; Tam Akademik Mod tüm satırları 10-kat ÇD ile işler.",
    )
    execution_mode = "fast_demo" if exec_label.startswith("⚡") else "full"

    st.divider()
    uploaded_file = st.file_uploader(
        "İsteğe Bağlı Kendi CSV Dosyanı Yükle",
        type=["csv"],
        help="CSV yüklerseniz doğrudan incelenir ve ajan otomatik başlatılır.",
    )
    if uploaded_file is not None:
        up_cache = BASE_DIR / "runs" / "_uploaded"
        up_cache.mkdir(parents=True, exist_ok=True)
        up_dest = (up_cache / uploaded_file.name).resolve()
        up_dest.write_bytes(uploaded_file.getvalue())
        if st.session_state.get("selected_csv_path") != str(up_dest):
            prof_up = inspect_dataset(up_dest)
            st.session_state["selected_csv_path"] = str(up_dest)
            st.session_state["selected_csv_source"] = f"Kullanıcı Dosyası ({uploaded_file.name})"
            st.session_state["selected_profile"] = prof_up
            st.session_state["selected_preview"] = pd.read_csv(up_dest, nrows=5)
            t_def = prof_up["heuristic_target"]
            d_def = [c for c in prof_up["likely_id_cols"] if c != t_def]
            t_info = next((c for c in prof_up["columns"] if c["name"] == t_def), {})
            eta_u = estimate_stage_times(prof_up["n_rows"], max(1, prof_up["n_cols"] - 1 - len(d_def)), max(2, int(t_info.get("n_unique", 2))), execution_mode, bool(api_key.strip()))
            start_background_job(str(up_dest), st.session_state["selected_csv_source"], uploaded_file.stem, t_def, d_def, model_name, api_key, execution_mode, eta_u["toplam_metin"])

    st.caption("💡 **%100 Ücretsiz:** `langgraph` + `google-genai` açık kaynaklıdır; kredi kartsız AI Studio anahtarı ücret yazmaz.")

# -----------------------------------------------------------------------------
# ÜST BAŞLIK & 3 ADIMLI İLERLEME ŞERİDİ
# -----------------------------------------------------------------------------
st.title("🤖 Otonom Makine Öğrenmesi ve Akademik Rapor Ajanı")
st.caption(
    "LangGraph + Google Gemini API (`google-genai`) · Veri Seçimiyle Otomatik Başlatma · Anlık Durdurma · Aşama Süreleri & Token Takibi"
)

active_job = st.session_state.get("active_job")
is_running = bool(active_job and active_job.get("running"))
has_selected = bool(st.session_state.get("selected_csv_path"))
has_done = bool(st.session_state.get("last_run_state"))

s1, s2, s3 = st.columns(3)
s1.markdown(
    f'<div class="{"step-pill-active" if not has_selected else "step-pill"}">Adım 1 · 🔍 Veri Setini Ara & Seç</div>',
    unsafe_allow_html=True,
)
s2.markdown(
    f'<div class="{"step-pill-active" if (has_selected and is_running) else "step-pill"}">Adım 2 · 🎯 Hedef, Süre Planı & Canlı Çalışma</div>',
    unsafe_allow_html=True,
)
s3.markdown(
    f'<div class="{"step-pill-active" if (has_done and not is_running) else "step-pill"}">Adım 3 · 📥 Rapor, Grafikler & Tokenlar</div>',
    unsafe_allow_html=True,
)

st.write("")

# =============================================================================
# ADIM 1: VERİ SETİ ARAMA VE SEÇİM (Seçince Otomatik Başlatır!)
# =============================================================================
with st.container(border=True):
    st.subheader("Adım 1 · 🔍 Konuya Göre Veri Setlerini Ara ve Seç")

    PRESET_MAP = {
        "— Serbest Arama (Kendi Konunu Yaz) —": "",
        "Spor / Beyzbol / Futbol (sports)": "sports",
        "Uyku Bozukluğu Riski (sleep)": "sleep",
        "Diyabet Tahmini (diabetes)": "diabetes",
        "Kalp Hastalığı (heart)": "heart",
        "Kredi Riski (credit)": "credit",
        "Banka Pazarlama / Churn (bank)": "bank",
        "Meme Kanseri (breast cancer)": "breast cancer",
        "Hava Durumu / İklim (weather)": "weather",
        "Öğrenci Başarısı (student)": "student",
    }
    if "search_query_box" not in st.session_state:
        st.session_state["search_query_box"] = "sleep"

    def _apply_preset():
        sel_p = st.session_state.get("preset_topic_sel", "")
        mapped = PRESET_MAP.get(sel_p, "")
        if mapped:
            st.session_state["search_query_box"] = mapped

    col_p, col_hint = st.columns([1.4, 2.6])
    with col_p:
        st.selectbox(
            "Hızlı Konu Önerisi (İsteğe Bağlı)",
            options=list(PRESET_MAP.keys()),
            key="preset_topic_sel",
            on_change=_apply_preset,
            disabled=is_running,
        )
    with col_hint:
        st.info(
            "İstediğin konuyu Türkçe veya İngilizce yazıp **Enter** tuşuna bas (ör. `sports`, `football`, `churn`, `fraud`, `weather`, `sleep`). "
            "Ajan **OpenML + Kaggle (API anahtarsız)** + yerel depoda canlı arama yapar.",
            icon="💡",
        )

    with st.form("dataset_search_form", border=False):
        col_q2, col_q3 = st.columns([3.0, 1.1])
        with col_q2:
            user_query = st.text_input(
                "Aramak İstediğin Konu / Anahtar Kelime",
                key="search_query_box",
                placeholder="Örn: sports, football, diabetes, credit, weather, music...",
                disabled=is_running,
            )
        with col_q3:
            st.write("")
            st.write("")
            search_btn = st.form_submit_button(
                "🔍 Veri Setlerini Ara",
                type="primary",
                use_container_width=True,
                disabled=is_running,
            )

    if search_btn and user_query.strip():
        with st.spinner(f"'{user_query.strip()}' için OpenML, Kaggle (tablosal CSV) ve yerel depo canlı taranıyor..."):
            cands = search_candidate_datasets(user_query.strip())
            st.session_state["candidates"] = cands
            st.session_state["last_query"] = user_query.strip()

    if st.session_state.get("candidates"):
        cands = st.session_state["candidates"]
        last_q = st.session_state.get("last_query", "")
        if any(c.get("is_fallback") for c in cands):
            st.warning(
                f"'{last_q}' için doğrudan canlı eşleşme bulunamadı; genel öneriler listelendi. "
                "Daha kısa İngilizce tek bir anahtar kelime deneyebilirsiniz (ör. `sports`, `football`, `heart`, `credit`)."
            )
        else:
            st.markdown(
                f"**‘{last_q}’ için bulunan {len(cands)} aday veri seti** "
                "*(satır sayısı / boyut, öznitelik sayısı, yayınlanma tarihi ve varsayılan hedef)*:"
            )

        tbl_rows = []
        for idx_c, c in enumerate(cands, start=1):
            row_disp = (
                f"{c['n_rows']:,}".replace(",", ".")
                if c["n_rows"]
                else f"CSV ({c.get('size_label', 'İndirince')})"
            )
            feat_disp = str(c["n_features"]) if c["n_features"] else "Seçince okunur"
            tbl_rows.append({
                "#": idx_c,
                "Veri Seti": c["title"],
                "Kaynak": c["source"],
                "Veri Sayısı (n) / Boyut": row_disp,
                "Öznitelik (p)": feat_disp,
                "Yayın Tarihi": c["published_date"],
                "Varsayılan Target": c["default_target"],
            })
        st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)

        sel_col1, sel_col2 = st.columns([2.4, 1.4])
        with sel_col1:
            cand_labels = []
            for i, c in enumerate(cands):
                sz_info = (
                    f"{c['n_rows']:,} satır | {c['n_features']} özellik".replace(",", ".")
                    if c["n_rows"]
                    else f"Kaggle CSV {c.get('size_label', '')}"
                )
                cand_labels.append(f"{i+1}) {c['title']}  —  [{c['source']} | {sz_info} | {c['published_date']}]")
            chosen_idx = st.selectbox(
                "Kullanmak istediğin veri setini seç:",
                range(len(cands)),
                format_func=lambda i: cand_labels[i],
                disabled=is_running,
            )
        with sel_col2:
            st.write("")
            st.write("")
            load_and_start_btn = st.button(
                "🚀 Bu Veri Setini Seç ve Otomatik Başlat",
                type="primary",
                use_container_width=True,
                disabled=is_running,
            )

        if load_and_start_btn:
            chosen_c = cands[chosen_idx]
            stage_dir = BASE_DIR / "runs" / "_staged_dataset"
            try:
                with st.spinner(f"'{chosen_c['title']}' indiriliyor / hazırlanıyor ve ajan ekibi başlatılıyor..."):
                    csv_p = materialize_candidate(chosen_c, stage_dir)
                    prof = inspect_dataset(csv_p)
                    prev_df = pd.read_csv(csv_p, nrows=5)
                    src_str = f"{chosen_c['title']} ({chosen_c['source']}, {chosen_c['published_date']})"
                    st.session_state["selected_csv_path"] = str(csv_p.resolve())
                    st.session_state["selected_csv_source"] = src_str
                    st.session_state["selected_profile"] = prof
                    st.session_state["selected_preview"] = prev_df

                    all_c = [c["name"] for c in prof["columns"]]
                    cand_t = prof["candidate_targets"] or all_c
                    t_def = prof["heuristic_target"] if prof["heuristic_target"] in cand_t else cand_t[-1]
                    d_def = [c for c in prof["likely_id_cols"] if c != t_def]
                    if t_def == "sleep_disorder_risk":
                        for ext in ["felt_rested", "cognitive_performance_score"]:
                            if ext in all_c and ext not in d_def:
                                d_def.append(ext)
                    t_info = next((c for c in prof["columns"] if c["name"] == t_def), {})
                    eta_auto = estimate_stage_times(
                        n_rows_raw=prof["n_rows"],
                        n_features=max(1, len(all_c) - 1 - len(d_def)),
                        n_classes=max(2, int(t_info.get("n_unique", 2))),
                        execution_mode=execution_mode,
                        has_api_key=bool(api_key.strip()),
                    )
                    start_background_job(
                        csv_path=str(csv_p.resolve()),
                        csv_source=src_str,
                        query=st.session_state.get("last_query", user_query),
                        target_col=t_def,
                        drop_cols=d_def,
                        model_name=model_name,
                        api_key=api_key,
                        execution_mode=execution_mode,
                        eta_text=eta_auto["toplam_metin"],
                    )
                st.rerun()
            except Exception as dl_exc:
                st.error(f"Veri seti indirilirken veya okunurken hata oluştu: {dl_exc}")

# =============================================================================
# ADIM 2: VERİ ÖZETİ, TARGET/ÖZELLİK AYARI, TAHMİNİ SÜRE PLANI & DURDURMA BUTONU
# =============================================================================
if st.session_state.get("selected_csv_path") and st.session_state.get("selected_profile"):
    prof = st.session_state["selected_profile"]
    prev_df = st.session_state["selected_preview"]
    all_cols = [c["name"] for c in prof["columns"]]
    cand_targets = prof["candidate_targets"] or all_cols
    def_target = prof["heuristic_target"] if prof["heuristic_target"] in cand_targets else cand_targets[-1]

    with st.container(border=True):
        st.subheader("Adım 2 · 🎯 Seçilen Veri, Hedef (Target), Ölçüm Kapsamı ve Tahmini Süre")
        st.caption(f"Seçili Veri Seti: **{st.session_state.get('selected_csv_source')}**")

        # Aktif çalışan hedefin selectbox ile tutarlı olmasını sağla
        job_now = st.session_state.get("active_job") or {}
        if job_now.get("target_col") in cand_targets:
            def_target = job_now["target_col"]

        cfg1, cfg2 = st.columns(2)
        with cfg1:
            chosen_target = st.selectbox(
                "Hedef Sütun (Target — Tahmin Edilecek Değişken)",
                options=cand_targets,
                index=cand_targets.index(def_target),
                disabled=is_running,
                help="İsterseniz işlemi durdurup farklı bir hedef sütunla yeniden başlatabilirsiniz.",
            )
            t_info = next((c for c in prof["columns"] if c["name"] == chosen_target), {})
            n_cls_sel = max(2, int(t_info.get("n_unique", 2)))

        with cfg2:
            if job_now.get("target_col") == chosen_target and "drop_cols" in job_now:
                default_drops = [c for c in job_now["drop_cols"] if c in all_cols and c != chosen_target]
            else:
                default_drops = [c for c in prof["likely_id_cols"] if c != chosen_target]
                if chosen_target == "sleep_disorder_risk":
                    for ext in ["felt_rested", "cognitive_performance_score"]:
                        if ext in all_cols and ext not in default_drops:
                            default_drops.append(ext)
            chosen_drops = st.multiselect(
                "Çıkarılacak Sütunlar (Kimlik / Sızıntı)",
                options=[c for c in all_cols if c != chosen_target],
                default=default_drops,
                disabled=is_running,
            )

        # Aktif girdi öznitelikleri ve hedef sınıf özetini hesapla
        active_feats = [c for c in all_cols if c != chosen_target and c not in chosen_drops]
        n_feats_active = max(1, len(active_feats))
        cls_counts = t_info.get("class_counts", {})
        if cls_counts:
            tot_cls = max(1, sum(int(v) for v in cls_counts.values()))
            sorted_cls = sorted(cls_counts.items(), key=lambda kv: -int(kv[1]))
            maj_cnt = int(sorted_cls[0][1])
            min_cls, min_cnt = sorted_cls[-1][0], max(1, int(sorted_cls[-1][1]))
            imb_ratio = maj_cnt / min_cnt
            cls_summary = "  ·  ".join(
                f"`{k}`: **{int(v):,}** (%{100 * int(v) / tot_cls:.1f})".replace(",", ".")
                for k, v in sorted_cls
            )
            pos_cls_txt = f"`{min_cls}` (azınlık / birincil pozitif sınıf · dengesizlik oranı **{imb_ratio:.2f}:1**)".replace(".", ",")
        else:
            cls_summary = f"{n_cls_sel} benzersiz sınıf (sürekli/çoklu hedef otomatik sınıflandırılacak)"
            pos_cls_txt = "Otomatik (en düşük frekanslı azınlık sınıf)"

        feat_preview = ", ".join(f"`{c}`" for c in active_feats[:8])
        if len(active_feats) > 8:
            feat_preview += f" ... *(+{len(active_feats) - 8} özellik daha)*"
        drop_preview = ", ".join(f"`{c}`" for c in chosen_drops) if chosen_drops else "Yok"

        eta = estimate_stage_times(
            n_rows_raw=prof["n_rows"],
            n_features=n_feats_active,
            n_classes=n_cls_sel,
            execution_mode=execution_mode,
            has_api_key=bool(api_key.strip()),
        )

        # NE ÖLÇÜYORUZ? — Raporu beklemeden en başta net özet kartı
        st.info(
            f"### 🎯 Ne Ölçüyoruz? (Deney ve Rapor Kapsamı)\n"
            f"- **Tahmin Edilen Hedef (`Target / y`):** `{chosen_target}` ({n_cls_sel} sınıflı sınıflandırma)\n"
            f"- **Hedef Sınıf Dağılımı:** {cls_summary}\n"
            f"- **ROC / PR / PPV Odak Sınıfı:** {pos_cls_txt}\n"
            f"- **Girdi Öznitelikleri (`X`, {n_feats_active} adet):** {feat_preview}\n"
            f"- **Dışlanan Sütunlar:** {drop_preview}\n"
            f"- **Karşılaştırılacak Modeller:** `Lojistik Regresyon`, `KNN (k=5)`, `Karar Ağacı`, `SVM (RBF)`, `Naive Bayes`, `Random Forest`, `Gradient Boosting`, `Extra Trees` + `Dummy (Önsel)` referansı ({eta['katlama_sayisi']}-katlı tabakalı ÇD)\n"
            f"- **Ölçülecek 9 Başarım Metriği & Ek Analizler:** Birincil ölçüt **Makro F1** + `Doğruluk`, `Kesinlik (M)`, `Duyarlılık (M)`, `Özgüllük (M)`, `MCC`, `Cohen's Kappa`, `AUROC (M)`, `AUPR (M)` · Ek olarak **KÖAK (CFS) öznitelik seçimi**, **Ölçek / SMOTE veri sızıntısı testi**, **Aşırı öğrenme tanısı** ve **Prevalans–PPV analizi**."
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Toplam Satır (n)", f"{prof['n_rows']:,}".replace(",", "."))
        k2.metric("Aktif Özellik (p)", str(n_feats_active))
        k3.metric("Hedef Sınıf Sayısı", f"{n_cls_sel} ({chosen_target})")
        k4.metric("Eksik Değer", f"{prof['missing_total']:,}".replace(",", "."))

        with st.expander("👀 Veri Seti İlk 5 Satır Önizlemesi", expanded=False):
            st.dataframe(prev_df, use_container_width=True, hide_index=True)

        st.markdown(
            f"##### ⏱️ Veri Boyutuna Göre Aşama Bazlı Tahmini Süreler — **Toplam {eta['toplam_metin']}** "
            f"*(İşlenecek: {eta['analiz_edilecek_satir']:,} satır × {n_feats_active} özellik × {eta['katlama_sayisi']}-kat ÇD)*".replace(",", ".")
        )
        eta_df = pd.DataFrame([
            {"Aşama": s["asama"], "Tahmini Süre": f"~{s['tahmini_sn']:.1f} sn".replace(".", ",")}
            for s in eta["stages"]
        ])
        st.dataframe(eta_df, use_container_width=True, hide_index=True)

        # Canlı Çalışma Paneli + DURDURMA BUTONU (1 saniyede bir akıcı güncellenir!)
        @st.fragment(run_every="1s" if is_running else None)
        def live_job_monitor():
            job = st.session_state.get("active_job")
            if not job:
                return

            elapsed = (job["end_time"] or time.time()) - job["start_time"]
            if job["running"]:
                c_bar, c_stop = st.columns([3.2, 1.0])
                with c_bar:
                    st.progress(
                        job["pct"],
                        text=f"{job['stage_text']}  —  Geçen: {elapsed:.1f} sn / Tahmini: {job['eta_text']}",
                    )
                with c_stop:
                    if st.button("⏹️ İşlemi Durdur", type="primary", use_container_width=True, key="btn_stop_live"):
                        job["stop_event"].set()
                        st.warning("Durdurma sinyali gönderildi, alt süreç kapatılıyor...")
                if job["logs"]:
                    with st.expander("📡 Canlı Ajan Günlüğü", expanded=True):
                        for lg in job["logs"]:
                            st.write(lg)
            else:
                # İş bittiyse sonuçları kalıcı duruma aktar ve tam ekranı bir kez yenile
                if job.get("final_state") and not job.get("stopped") and not st.session_state.get("last_run_state"):
                    st.session_state["last_run_state"] = job["final_state"]
                    st.rerun()
                elif job.get("stopped"):
                    st.warning(f"⏹️ İşlem {elapsed:.1f} sn sonra kullanıcı tarafından durduruldu. Yukarıdan hedef/mod değiştirip yeniden başlatabilirsin.")
                elif job.get("error"):
                    st.error(f"❌ Çalıştırma hatası: {job['error']}")

        live_job_monitor()

        if not is_running:
            if st.button("🔄 Seçili Hedef ve Ayarlarla Yeniden Çalıştır", use_container_width=True):
                start_background_job(
                    csv_path=st.session_state["selected_csv_path"],
                    csv_source=st.session_state["selected_csv_source"],
                    query=st.session_state.get("last_query", user_query),
                    target_col=chosen_target,
                    drop_cols=chosen_drops,
                    model_name=model_name,
                    api_key=api_key,
                    execution_mode=execution_mode,
                    eta_text=eta["toplam_metin"],
                )
                st.rerun()

# =============================================================================
# ADIM 3: SONUÇ EKRANI (5 Sekme — Rapor, İşlem Adımları & Tokenlar, Grafikler, Tablolar, Kod)
# =============================================================================
if st.session_state.get("last_run_state") and not is_running:
    st_data = st.session_state["last_run_state"]
    run_dir = Path(st_data["run_dir"])
    res_file = run_dir / "sonuclar.json"

    if res_file.exists():
        res = json.loads(res_file.read_text(encoding="utf-8"))
        meta = res["meta"]
        champ = meta["sampiyon_model"]
        champ_r = next(r for r in res["cv_ortalama"] if r["Model"] == champ)

        st.divider()
        tok_list = st_data.get("token_usage", [])
        tot_tok = sum(int(t.get("Toplam_Token", 0)) for t in tok_list)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("🏆 Şampiyon Model", champ)
        m2.metric("Makro F1 (Birincil)", f"{champ_r['F1_M']:.4f}".replace(".", ","))
        m3.metric("Doğruluk / MCC", f"%{100*champ_r['Accuracy']:.2f} | {champ_r['MCC']:.3f}".replace(".", ","))
        m4.metric("Veri / Katlama", f"{meta['analiz_gozlem']:,} × {meta['oznitelik_sayisi']} ({meta['n_splits']}-Kat)".replace(",", "."))
        m5.metric("🪙 Toplam Token", f"{tot_tok:,}".replace(",", ".") if tot_tok else "0 (Şablon Modu)")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📥 Rapor & İndir",
            "⏱️ İşlem Adımları & Tokenlar",
            "📊 Bilimsel Grafikler (6 Şekil)",
            "📋 Model & KÖAK Tabloları",
            "🧠 Ajan Planı & Kod",
        ])

        with tab1:
            st.subheader("Üretilen Akademik Rapor ve Dosyalar")
            dl_cols = st.columns(4)
            docx_p = Path(st_data.get("docx_path", ""))
            pdf_p = Path(st_data.get("pdf_path", "")) if st_data.get("pdf_path") else None
            py_p = Path(st_data.get("script_path", ""))

            if docx_p.exists():
                dl_cols[0].download_button(
                    "📘 Rapor_Otonom.docx İndir",
                    data=docx_p.read_bytes(),
                    file_name=docx_p.name,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )
            if pdf_p and pdf_p.exists():
                dl_cols[1].download_button(
                    "📕 Rapor_Otonom.pdf İndir",
                    data=pdf_p.read_bytes(),
                    file_name=pdf_p.name,
                    mime="application/pdf",
                    use_container_width=True,
                )
            if py_p.exists():
                dl_cols[2].download_button(
                    "🐍 proje_otonom.py İndir",
                    data=py_p.read_bytes(),
                    file_name=py_p.name,
                    mime="text/x-python",
                    use_container_width=True,
                )
            dl_cols[3].download_button(
                "🗂️ sonuclar.json İndir",
                data=res_file.read_bytes(),
                file_name="sonuclar.json",
                mime="application/json",
                use_container_width=True,
            )

            st.markdown("#### Ajan Çalışma Günlüğü")
            for lg in st_data.get("logs", []):
                st.write(lg)

        with tab2:
            st.markdown("##### ⏱️ Aşama Bazlı İşlem Adımları ve Gerçekleşen Süreler")
            tl_rows = st_data.get("step_timeline", [])
            if tl_rows:
                st.dataframe(pd.DataFrame(tl_rows), use_container_width=True, hide_index=True)
                st.caption(f"Toplam gerçekleşen çalışma süresi: **{sum(r['Sure_sn'] for r in tl_rows):.2f} saniye**")

            st.divider()
            st.markdown("##### 🪙 Gemini API Token Kullanımı (Free Tier Maliyet: $0,00)")
            if tok_list:
                tot_in = sum(int(t["Girdi_Token"]) for t in tok_list)
                tot_out = sum(int(t["Cikti_Token"]) for t in tok_list)
                tk1, tk2, tk3, tk4 = st.columns(4)
                tk1.metric("Girdi Token (Input)", f"{tot_in:,}".replace(",", "."))
                tk2.metric("Çıktı Token (Output)", f"{tot_out:,}".replace(",", "."))
                tk3.metric("Toplam Token", f"{tot_tok:,}".replace(",", "."))
                tk4.metric("Tahmini Ücret", "$0,00 (Free Tier)")
                st.dataframe(pd.DataFrame(tok_list), use_container_width=True, hide_index=True)
            else:
                st.info(
                    "Bu çalıştırmada `GEMINI_API_KEY` girilmediği için **0 token** harcandı (Çevrimdışı Şablon Modu). "
                    "Sol menüye ücretsiz Google AI Studio anahtarını girdiğinde her ajanın harcadığı girdi/çıktı token "
                    "sayıları burada canlı tablo olarak görünür."
                )

        with tab3:
            if st_data.get("vision_review"):
                st.info(f"**Görsel Denetçi Ajan Notu:** {st_data['vision_review'].get('visual_notes_tr', '')}")
            fig_dir = run_dir / "sekiller"
            fig_files = sorted(fig_dir.glob("*.png"))
            for i in range(0, len(fig_files), 2):
                fcols = st.columns(2)
                fcols[0].image(str(fig_files[i]), use_container_width=True)
                if i + 1 < len(fig_files):
                    fcols[1].image(str(fig_files[i + 1]), use_container_width=True)

        with tab4:
            st.markdown("##### 1) 8 Sınıflandırıcı + Dummy Referansı Ana Karşılaştırma Tablosu")
            st.dataframe(pd.DataFrame(res["cv_ortalama"]), use_container_width=True, hide_index=True)
            st.markdown(f"##### 2) KÖAK (CFS) Öznitelik Seçimi Karşılaştırması (Seçilenler: `{', '.join(meta['koak_secilenler'][:6])}`)")
            st.dataframe(pd.DataFrame(res["koak_karsilastirma"]), use_container_width=True, hide_index=True)
            st.markdown("##### 3) Prevalans – PPV ve Yanlış Alarm Analizi")
            st.dataframe(pd.DataFrame(res["ppv_tablosu"]), use_container_width=True, hide_index=True)

        with tab5:
            st.markdown("##### Planlayıcı Ajan Çıktısı (`ExperimentPlan` JSON)")
            st.json(st_data.get("plan", {}))
            if py_p.exists():
                st.markdown("##### ML Mühendisi Ajanın Ürettiği Python Kodu")
                st.code(py_p.read_text(encoding="utf-8"), language="python")
    else:
        st.warning("Çalıştırma tamamlanmadan durduruldu veya çıktı oluşmadı.")
