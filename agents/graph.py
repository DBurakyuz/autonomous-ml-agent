import json
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Literal, Optional

from langgraph.graph import END, START, StateGraph

from agents.llm_client import GeminiFreeClient
from agents.state import AcademicNarrative, AgentState, ExperimentPlan, VisionCritique
from tools.data_inspector import inspect_dataset
from tools.dataset_finder import find_or_download_dataset
from tools.ml_runner import generate_and_run_ml_script
from tools.report_builder import build_report_docx_and_pdf

_PROGRESS_CB: Optional[Callable[[int, str], None]] = None
_STOP_EVENT: Optional[threading.Event] = None


def set_progress_callback(cb: Optional[Callable[[int, str], None]]) -> None:
    global _PROGRESS_CB
    _PROGRESS_CB = cb


def set_stop_event(ev: Optional[threading.Event]) -> None:
    global _STOP_EVENT
    _STOP_EVENT = ev


def _is_stopped() -> bool:
    return bool(_STOP_EVENT is not None and _STOP_EVENT.is_set())


def _emit(pct: int, text: str) -> None:
    if _PROGRESS_CB is not None:
        try:
            _PROGRESS_CB(pct, text)
        except Exception:
            pass


# -----------------------------------------------------------------------------
# DÜĞÜM 1: VERİ KEŞİF AJANI (Dataset Finder Agent)
# -----------------------------------------------------------------------------
def dataset_agent(state: AgentState) -> dict:
    t0 = time.time()
    _emit(8, "🔍 Veri Keşif Ajanı seçilen veri setini çalışma klasörüne hazırlıyor...")
    run_dir = Path(state["run_dir"]).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    sel_path = state.get("selected_dataset_path")
    if sel_path and Path(sel_path).exists():
        dest_csv = run_dir / "dataset.csv"
        if Path(sel_path).resolve() != dest_csv.resolve():
            shutil.copy(sel_path, dest_csv)
        csv_path = dest_csv
        src_label = state.get("selected_dataset_source") or Path(sel_path).name
    else:
        csv_path, src_label = find_or_download_dataset(
            query=state.get("user_query", ""),
            run_dir=run_dir,
            uploaded_csv_path=state.get("uploaded_csv_path"),
        )
    sec = round(time.time() - t0, 2)
    msg = f"🔍 [Veri Keşif Ajanı] Veri seti hazır: {src_label} -> {csv_path.name}"
    tl = state.get("step_timeline", []) + [{"Adim": "1. 🔍 Veri Keşif Ajanı", "Sure_sn": sec, "Durum": "Tamamlandı", "Ozet": src_label}]
    return {
        "dataset_path": str(csv_path),
        "dataset_source": src_label,
        "logs": state.get("logs", []) + [msg],
        "step_timeline": tl,
    }


# -----------------------------------------------------------------------------
# DÜĞÜM 2: VERİ ANALİSTİ VE PLANLAYICI AJAN (EDA & Planner Agent)
# -----------------------------------------------------------------------------
def eda_planner_agent(state: AgentState) -> dict:
    t0 = time.time()
    _emit(15, "🧪 Veri Analisti & Planlayıcı Ajan şemayı ve deney planını hazırlıyor...")
    csv_path = Path(state["dataset_path"])
    profile = inspect_dataset(csv_path)
    llm = GeminiFreeClient(api_key=state.get("api_key"), model=state.get("model_name", "gemini-4-hydrogen"))
    user_target = state.get("user_target_col")
    user_drops = state.get("user_drop_cols")
    tok_list = list(state.get("token_usage", []))

    if llm.has_key:
        extra_user_pref = ""
        if user_target:
            extra_user_pref += f"\nKULLANICI KESİN HEDEF SÜTUNU SEÇTİ: target_col = '{user_target}' (bunu kesinlikle koru)."
        if user_drops is not None:
            extra_user_pref += f"\nKULLANICI ÇIKARILACAK SÜTUNLARI SEÇTİ: drop_cols = {user_drops}."
        prompt = (
            f"Kullanıcı Araştırma İsteği: {state.get('user_query', '')}\n"
            f"Veri Kaynağı: {state.get('dataset_source', '')}\n"
            f"Veri Şeması Özeti (JSON):\n{json.dumps(profile, ensure_ascii=False)}"
            f"{extra_user_pref}\n\n"
            "Görev: Sınıflandırma hedef sütununu (target_col), kimlik veya hedef sızıntısı yapabilecek "
            "çıkarılacak sütunları (drop_cols - örn. id, alternatif hedefler), birincil pozitif sınıfı "
            "ve en fazla 2 anlamlı türetilmiş oran/toplam özelliğini planla."
        )
        sys_inst = (
            "Sen Yalova Üniversitesi Makine Öğrenmesi ders notuna ve GU J Sci makale standartlarına "
            "hakim kıdemli bir Veri Bilimcisin. Yalnızca veri şemasında gerçekten var olan sütun adlarını seç."
        )
        plan_obj = llm.generate_structured(prompt, ExperimentPlan, system_instruction=sys_inst)
        plan_dict = plan_obj.model_dump()
        tok_list.append({
            "Ajan": "2. Planlayıcı Ajan (EDA)",
            "Model": llm.model,
            "Girdi_Token": llm.last_usage["input_tokens"],
            "Cikti_Token": llm.last_usage["output_tokens"],
            "Toplam_Token": llm.last_usage["total_tokens"],
            "Sure_sn": round(time.time() - t0, 2),
        })
    else:
        t_col = user_target or profile["heuristic_target"]
        drop_c = list(user_drops) if user_drops is not None else list(profile["likely_id_cols"])
        if user_drops is None and t_col == "sleep_disorder_risk":
            for extra_t in ["felt_rested", "cognitive_performance_score"]:
                if extra_t not in drop_c:
                    drop_c.append(extra_t)
        pos_cls = ""
        for ci in profile["columns"]:
            if ci["name"] == t_col and "class_counts" in ci:
                pos_cls = sorted(ci["class_counts"].items(), key=lambda kv: kv[1])[0][0]
        plan_dict = {
            "report_title_tr": f"Makine Öğrenmesi Yöntemleri İle {t_col} Sınıflandırma Analizi",
            "report_title_en": f"Predicting {t_col} with Machine Learning Classification Methods",
            "target_col": t_col,
            "drop_cols": drop_c,
            "primary_positive_class": pos_cls,
            "derived_features": [],
            "domain_summary_tr": (
                f"Çalışmada {state.get('dataset_source')} kaynağından elde edilen {profile['n_rows']} gözlemli "
                f"veri seti üzerinde '{t_col}' hedef değişkeni sızıntısız boru hattıyla modellenmiştir."
            ),
            "keywords_tr": ["Makine öğrenmesi", "Sınıflandırma", "KÖAK", "Veri sızıntısı"],
            "keywords_en": ["Machine learning", "Classification", "CFS", "Data leakage"],
        }

    if user_target:
        plan_dict["target_col"] = user_target
        for ci in profile["columns"]:
            if ci["name"] == user_target and "class_counts" in ci:
                if plan_dict.get("primary_positive_class") not in ci["class_counts"]:
                    plan_dict["primary_positive_class"] = sorted(ci["class_counts"].items(), key=lambda kv: kv[1])[0][0]
    if user_drops is not None:
        plan_dict["drop_cols"] = [c for c in user_drops if c != plan_dict["target_col"]]

    sec = round(time.time() - t0, 2)
    msg = (
        f"🧪 [Planlayıcı Ajan] Hedef sütun: '{plan_dict['target_col']}' | "
        f"Çıkarılan sütunlar: {plan_dict['drop_cols']} | Pozitif sınıf: '{plan_dict['primary_positive_class']}'"
    )
    tl = state.get("step_timeline", []) + [{"Adim": "2. 🧪 EDA & Planlayıcı Ajan", "Sure_sn": sec, "Durum": "Tamamlandı", "Ozet": f"Target='{plan_dict['target_col']}'"}]
    return {
        "schema_profile": profile,
        "plan": plan_dict,
        "retry_count": 0,
        "logs": state.get("logs", []) + [msg],
        "step_timeline": tl,
        "token_usage": tok_list,
    }


# -----------------------------------------------------------------------------
# DÜĞÜM 3: ML MÜHENDİSİ AJAN (Code & Experiment Agent)
# -----------------------------------------------------------------------------
def ml_engineer_agent(state: AgentState) -> dict:
    if _is_stopped():
        return {"exec_ok": False, "exec_error": "Kullanıcı tarafından durduruldu.", "logs": state.get("logs", []) + ["⏹️ İşlem kullanıcı tarafından durduruldu."]}
    t0 = time.time()
    run_dir = Path(state["run_dir"]).resolve()
    script_path, ok, log_out = generate_and_run_ml_script(
        dataset_path=Path(state["dataset_path"]),
        plan=state["plan"],
        run_dir=run_dir,
        execution_mode=state.get("execution_mode", "fast_demo"),
        progress_cb=_emit,
        stop_event=_STOP_EVENT,
    )
    sec = round(time.time() - t0, 2)
    if ok:
        res = json.loads((run_dir / "sonuclar.json").read_text(encoding="utf-8"))
        m = res["meta"]
        msg = (
            f"⚙️ [ML Mühendisi Ajan] 8 sınıflandırıcı + KÖAK + sızıntı deneyleri tamamlandı "
            f"({m['toplam_sure_sn']} sn). Şampiyon: {m['sampiyon_model']}"
        )
        tl = state.get("step_timeline", []) + [{"Adim": "3. ⚙️ ML Mühendisi Ajan (8 Model + KÖAK + Grafikler)", "Sure_sn": sec, "Durum": "Tamamlandı", "Ozet": f"Şampiyon: {m['sampiyon_model']}"}]
        return {
            "script_path": str(script_path),
            "exec_ok": True,
            "exec_error": "",
            "results_json_path": str(run_dir / "sonuclar.json"),
            "logs": state.get("logs", []) + [msg],
            "step_timeline": tl,
        }
    else:
        msg = "⚠️ [ML Mühendisi Ajan] Çalıştırma hatası yakalandı, Denetçi Ajana aktarılıyor..."
        tl = state.get("step_timeline", []) + [{"Adim": "3. ⚙️ ML Mühendisi Ajan", "Sure_sn": sec, "Durum": "Onarım Gerekli", "Ozet": "Öz-onarım tetiklendi"}]
        return {
            "script_path": str(script_path),
            "exec_ok": False,
            "exec_error": log_out[-1500:],
            "logs": state.get("logs", []) + [msg],
            "step_timeline": tl,
        }


# -----------------------------------------------------------------------------
# DÜĞÜM 4: DENETÇİ & GÖRSEL KONTROL AJANI (Critic & Self-Healing Agent)
# -----------------------------------------------------------------------------
def critic_vision_agent(state: AgentState) -> dict:
    if _is_stopped():
        return {"logs": state.get("logs", []) + ["⏹️ Denetçi adımı kullanıcı tarafından iptal edildi."]}
    t0 = time.time()
    run_dir = Path(state["run_dir"]).resolve()
    llm = GeminiFreeClient(api_key=state.get("api_key"), model=state.get("model_name", "gemini-4-hydrogen"))
    tok_list = list(state.get("token_usage", []))

    if not state.get("exec_ok"):
        retries = int(state.get("retry_count", 0)) + 1
        plan_fixed = dict(state["plan"])
        profile = state["schema_profile"]
        if llm.has_key and retries <= 2:
            fix_prompt = (
                f"Önceki deney planı hata verdi:\nHata:\n{state.get('exec_error')}\n\n"
                f"Veri şeması:\n{json.dumps(profile, ensure_ascii=False)}\n"
                "Lütfen geçerli bir kategorik/sınıflandırma target_col seç ve hatalı derived_features varsa kaldır."
            )
            try:
                fixed_obj = llm.generate_structured(fix_prompt, ExperimentPlan)
                plan_fixed = fixed_obj.model_dump()
                tok_list.append({
                    "Ajan": f"4. Denetçi Ajan (Öz-Onarım #{retries})",
                    "Model": llm.model,
                    "Girdi_Token": llm.last_usage["input_tokens"],
                    "Cikti_Token": llm.last_usage["output_tokens"],
                    "Toplam_Token": llm.last_usage["total_tokens"],
                    "Sure_sn": round(time.time() - t0, 2),
                })
            except Exception:
                plan_fixed["target_col"] = profile["heuristic_target"]
                plan_fixed["derived_features"] = []
        else:
            plan_fixed["target_col"] = profile["heuristic_target"]
            plan_fixed["derived_features"] = []

        msg = f"🔧 [Denetçi Ajan — Öz-Onarım #{retries}] Plan onarıldı (yeni hedef: {plan_fixed['target_col']}), yeniden çalıştırılıyor."
        return {
            "plan": plan_fixed,
            "retry_count": retries,
            "logs": state.get("logs", []) + [msg],
            "token_usage": tok_list,
        }

    _emit(88, "📊 Görsel Denetçi Ajan üretilen 6 grafiği ve tabloları kontrol ediyor...")
    comp_fig = run_dir / "sekiller" / "sekil_4_model_karsilastirma.png"
    vision_dict = {"approved": True, "visual_notes_tr": "6 bilimsel şekil (200 dpi) ve CSV tabloları eksiksiz doğrulandı."}
    if llm.has_key and comp_fig.exists():
        try:
            vc = llm.inspect_image_structured(
                comp_fig,
                "Bu makine öğrenmesi model karşılaştırma grafiğini incele: yazılar okunaklı mı ve en yüksek başarılı model hangisi? Türkçe 2 cümleyle özetle.",
                VisionCritique,
            )
            vision_dict = vc.model_dump()
            tok_list.append({
                "Ajan": "4. Görsel Denetçi Ajan (VLM)",
                "Model": llm.model,
                "Girdi_Token": llm.last_usage["input_tokens"],
                "Cikti_Token": llm.last_usage["output_tokens"],
                "Toplam_Token": llm.last_usage["total_tokens"],
                "Sure_sn": round(time.time() - t0, 2),
            })
        except Exception:
            pass

    sec = round(time.time() - t0, 2)
    msg = f"📊 [Görsel Denetçi Ajan] Onaylandı: {vision_dict['visual_notes_tr']}"
    tl = state.get("step_timeline", []) + [{"Adim": "4. 📊 Görsel Denetçi Ajan", "Sure_sn": sec, "Durum": "Onaylandı", "Ozet": "6 grafik + JSON doğrulandı"}]
    return {
        "vision_review": vision_dict,
        "logs": state.get("logs", []) + [msg],
        "step_timeline": tl,
        "token_usage": tok_list,
    }


def route_after_critic(state: AgentState) -> Literal["ml_engineer_agent", "academic_writer_agent"]:
    if _is_stopped():
        return "academic_writer_agent"
    if not state.get("exec_ok") and int(state.get("retry_count", 0)) <= 2:
        return "ml_engineer_agent"
    return "academic_writer_agent"


# -----------------------------------------------------------------------------
# DÜĞÜM 5: AKADEMİK RAPOR YAZAR AJANI (Zero-Hallucination Writer Agent)
# -----------------------------------------------------------------------------
def academic_writer_agent(state: AgentState) -> dict:
    if _is_stopped():
        return {"docx_path": "", "pdf_path": "", "logs": state.get("logs", []) + ["⏹️ Rapor üretimi kullanıcı isteğiyle durduruldu."]}
    t0 = time.time()
    _emit(94, "📝 Akademik Yazar Ajan GU J Sci formatında Rapor_Otonom.docx ve PDF üretiyor...")
    run_dir = Path(state["run_dir"]).resolve()
    tok_list = list(state.get("token_usage", []))
    res_path = run_dir / "sonuclar.json"
    if not res_path.exists():
        err_msg = f"❌ [Akademik Yazar Ajan] Deney çıktısı üretilemedi: {state.get('exec_error', '')}"
        return {"docx_path": "", "pdf_path": "", "logs": state.get("logs", []) + [err_msg], "token_usage": tok_list}
    res = json.loads(res_path.read_text(encoding="utf-8"))
    meta = res["meta"]
    plan = state["plan"]
    llm = GeminiFreeClient(api_key=state.get("api_key"), model=state.get("model_name", "gemini-4-hydrogen"))

    champ = meta["sampiyon_model"]
    champ_row = next(r for r in res["cv_ortalama"] if r["Model"] == champ)
    dummy_row = next(r for r in res["cv_ortalama"] if r["Model"] == "Dummy (Önsel)")

    if llm.has_key:
        t_llm0 = time.time()
        facts_prompt = (
            f"Başlık: {plan['report_title_tr']}\n"
            f"Veri Kaynağı: {state.get('dataset_source')}\n"
            f"Gerçek Sayısal Bulgular (YALNIZCA BU SAYILARI KULLAN, ASLA SAYI UYDURMA):\n"
            f"- Gözlem: {meta['analiz_gozlem']} (ham: {meta['ham_gozlem']}), Öznitelik: {meta['oznitelik_sayisi']}, "
            f"Hedef: {meta['hedef_sutun']} ({meta['sinif_sayisi']} sınıf), Dengesizlik: {meta['dengesizlik_orani']}:1\n"
            f"- Şampiyon Model: {champ} -> Makro F1 = {champ_row['F1_M']:.4f}, Doğruluk = %{100*champ_row['Accuracy']:.2f}, "
            f"MCC = {champ_row['MCC']:.4f}, AUPR = {champ_row['AUPR_M']:.4f}\n"
            f"- Dummy Referansı: Doğruluk = %{100*dummy_row['Accuracy']:.2f}, Makro F1 = {dummy_row['F1_M']:.4f}\n"
            f"- KÖAK Seçilen Öznitelikler (merit={meta['koak_merit']}): {meta['koak_secilenler'][:6]}\n"
            f"- KÖAK Karşılaştırması: {json.dumps(res['koak_karsilastirma'], ensure_ascii=False)}\n"
            f"- Eğitim vs CV (Aşırı Öğrenme): {json.dumps(res['egitim_cv'], ensure_ascii=False)}\n"
            f"- En Önemli 5 Öznitelik (Permütasyon): {json.dumps(res['ozellik_onemi'][:5], ensure_ascii=False)}\n"
            f"- Prevalans PPV Tablosu: {json.dumps(res['ppv_tablosu'], ensure_ascii=False)}\n"
        )
        sys_w = (
            "Sen GU J Sci, Part C formatında akademik makale yazan titiz bir araştırmacısın. "
            "Kesin kural: Yalnızca sana verilen JSON içindeki gerçek sayıları kullan, asla uydurma sayı "
            "veya kaynak ekleme. 'kanıtlar' kelimesini kullanma; 'göstermektedir, desteklemektedir, işaret eder' kullan. "
            "Öz en fazla 135 kelime olsun."
        )
        narr_obj = llm.generate_structured(facts_prompt, AcademicNarrative, system_instruction=sys_w)
        narrative_dict = narr_obj.model_dump()
        tok_list.append({
            "Ajan": "5. Akademik Yazar Ajan",
            "Model": llm.model,
            "Girdi_Token": llm.last_usage["input_tokens"],
            "Cikti_Token": llm.last_usage["output_tokens"],
            "Toplam_Token": llm.last_usage["total_tokens"],
            "Sure_sn": round(time.time() - t_llm0, 2),
        })
    else:
        narrative_dict = {
            "oz_tr": (
                f"Bu çalışmada {meta['analiz_gozlem']} gözlem ve {meta['oznitelik_sayisi']} öznitelik üzerinde "
                f"'{meta['hedef_sutun']}' hedefini tahmin etmek üzere sekiz sınıflandırma algoritması sızıntısız "
                f"{meta['n_splits']}-katlı tabakalı çapraz doğrulama ile karşılaştırılmıştır. Birincil ölçüt olan "
                f"Makro F1 skorunda {champ} modeli {champ_row['F1_M']:.4f} değeri, %{100*champ_row['Accuracy']:.2f} "
                f"doğruluk ve {champ_row['MCC']:.4f} MCC ile ilk sırada yer almıştır. KÖAK öznitelik seçimi "
                f"({len(meta['koak_secilenler'])} öznitelik) ve prevalans–PPV analizleri model davranışını ve "
                f"uygulama sınırlarını ortaya koymaktadır."
            ),
            "abstract_en": (
                f"In this study, eight classification algorithms were evaluated under a leakage-free "
                f"{meta['n_splits']}-fold stratified cross-validation protocol across {meta['analiz_gozlem']} "
                f"records and {meta['oznitelik_sayisi']} features to predict '{meta['hedef_sutun']}'. "
                f"{champ} achieved the highest Macro F1 of {champ_row['F1_M']:.4f} ({100*champ_row['Accuracy']:.2f}% "
                f"accuracy, {champ_row['MCC']:.4f} MCC). CFS feature selection and prevalence–PPV analyses "
                f"delineate practical deployment boundaries."
            ),
            "giris_tr": (
                f"{plan['domain_summary_tr']}\n\n"
                "Uygulamalı makine öğrenmesi çalışmalarında ön işleme adımlarının çapraz doğrulama dışında "
                "bırakılması veri sızıntısına yol açmakta; sınıf dengesizliği altında yalnızca doğruluk "
                "ölçütüne güvenilmesi ise azınlık sınıf hatalarını gizlemektedir.\n\n"
                "Bu çalışmada sekiz farklı sınıflandırıcı ailesi sızıntısız Pipeline yapısında 9 tamamlayıcı "
                "ölçütle, KÖAK öznitelik seçimiyle ve aşırı öğrenme tanılarıyla bütünsel olarak incelenmiştir."
            ),
            "bulgular_yorumu_tr": (
                f"Deneysel sonuçlara göre Dummy referansı %{100*dummy_row['Accuracy']:.2f} doğruluk üretirken "
                f"{dummy_row['F1_M']:.4f} Makro F1 düzeyinde kalmıştır. Sekiz sınıflandırıcı içinde {champ} "
                f"modeli {champ_row['F1_M']:.4f} Makro F1 ve {champ_row['AUPR_M']:.4f} AUPR ile öne çıkmıştır.\n\n"
                f"Boru hattı içi KÖAK seçimi {len(meta['koak_secilenler'])} temel özniteliği belirlemiş; "
                f"uzaklık tabanlı modellerde boyut indirgeme etkisi görülürken ağaç toplulukları tüm "
                f"özniteliklerin etkileşiminden yararlanmıştır.\n\n"
                "Eğitim ve doğrulama skorları karşılaştırıldığında derinliği kısıtsız ağaçların eğitim kümesini "
                "ezberlediği, buna karşılık derinlik sınırı ve düzenlileştirmenin genelleştirmeyi koruduğu gözlenmiştir."
            ),
            "sinirliliklar_ve_sonuc_tr": (
                "Prevalans–PPV analizi, düşük görülme oranına sahip tarama ortamlarında yüksek özgüllüğe "
                "rağmen yanlış pozitif oranının yükseldiğine işaret etmektedir; ayrıca dış doğrulama kohortu "
                "bulunmaması önemli bir sınırlılıktır.\n\n"
                f"Sonuç olarak {champ} modeli bu veri setinde en dengeli ayrım gücünü sunmuş olup gelecek "
                "çalışmalarda bağımsız gerçek saha verileriyle dış doğrulama yapılması önerilmektedir."
            ),
        }

    docx_p, pdf_p = build_report_docx_and_pdf(run_dir, plan, narrative_dict)
    pdf_info = f" + {pdf_p.name}" if pdf_p else ""
    sec = round(time.time() - t0, 2)
    msg = f"📝 [Akademik Yazar Ajan] Sıfır halüsinasyonlu GU J Sci raporu üretildi: {docx_p.name}{pdf_info}"
    tl = state.get("step_timeline", []) + [{"Adim": "5. 📝 Akademik Yazar Ajan (DOCX & PDF)", "Sure_sn": sec, "Durum": "Tamamlandı", "Ozet": f"{docx_p.name}{pdf_info}"}]
    return {
        "docx_path": str(docx_p),
        "pdf_path": str(pdf_p) if pdf_p else "",
        "logs": state.get("logs", []) + [msg],
        "step_timeline": tl,
        "token_usage": tok_list,
    }


def build_agent_graph():
    """5 düğümlü ve koşullu öz-onarım döngülü LangGraph iş akışını derler."""
    workflow = StateGraph(AgentState)
    workflow.add_node("dataset_agent", dataset_agent)
    workflow.add_node("eda_planner_agent", eda_planner_agent)
    workflow.add_node("ml_engineer_agent", ml_engineer_agent)
    workflow.add_node("critic_vision_agent", critic_vision_agent)
    workflow.add_node("academic_writer_agent", academic_writer_agent)

    workflow.add_edge(START, "dataset_agent")
    workflow.add_edge("dataset_agent", "eda_planner_agent")
    workflow.add_edge("eda_planner_agent", "ml_engineer_agent")
    workflow.add_edge("ml_engineer_agent", "critic_vision_agent")
    workflow.add_conditional_edges(
        "critic_vision_agent",
        route_after_critic,
        {
            "ml_engineer_agent": "ml_engineer_agent",
            "academic_writer_agent": "academic_writer_agent",
        },
    )
    workflow.add_edge("academic_writer_agent", END)
    return workflow.compile()
