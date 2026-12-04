import json
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple


def generate_and_run_ml_script(
    dataset_path: Path,
    plan: Dict[str, Any],
    run_dir: Path,
    execution_mode: str = "fast_demo",
    progress_cb: Optional[Callable[[int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Path, bool, str]:
    """
    Planlanan hedef sütun, çıkarılacak sütunlar ve türetilmiş özelliklere göre
    %100 sızıntısız (Pipeline + ColumnTransformer) Python deney betiği üretir ve çalıştırır.
    Hem ikili (2 sınıf) hem çok sınıflı (3..10 sınıf) veri setlerinde otomatik çalışır.
    """
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    plan_file = run_dir / "experiment_plan.json"
    plan_payload = {
        **plan,
        "dataset_path": str(dataset_path.resolve()),
        "execution_mode": execution_mode,
    }
    plan_file.write_text(json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    script_path = run_dir / "proje_otonom.py"
    script_code = textwrap.dedent(
        '''\
        # =============================================================================
        # OTONOM ML MÜHENDİSİ AJAN TARAFINDAN ÜRETİLEN SIZINTISIZ DENEY BETİĞİ
        # 8 Sınıflandırıcı + Dummy Referansı | 9 Ölçüt | KÖAK (CFS) | Sızıntı & Overfitting
        # =============================================================================
        from collections import Counter
        import json
        import os
        from pathlib import Path
        import platform
        import sys
        import time
        import warnings

        warnings.filterwarnings("ignore")
        os.environ["PYTHONWARNINGS"] = "ignore"
        _mpl = Path(".mpl_cache").resolve()
        _mpl.mkdir(exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_mpl)

        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.colors import LinearSegmentedColormap
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from scipy import stats
        import sklearn
        from sklearn.base import BaseEstimator, TransformerMixin, clone
        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.inspection import permutation_importance
        from sklearn.kernel_approximation import Nystroem
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            cohen_kappa_score,
            confusion_matrix,
            f1_score,
            make_scorer,
            matthews_corrcoef,
            precision_recall_curve,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
        )
        from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
        from sklearn.tree import DecisionTreeClassifier

        T0 = time.time()
        WORK_DIR = Path(__file__).resolve().parent
        OUT_TAB = WORK_DIR / "tablolar"
        OUT_FIG = WORK_DIR / "sekiller"
        OUT_TAB.mkdir(exist_ok=True)
        OUT_FIG.mkdir(exist_ok=True)

        PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
        INK, INK2, RULE, GRID = "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9"
        SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#3987e5", "#0d366b"])
        plt.rcParams.update({
            "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
            "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
            "axes.edgecolor": RULE, "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        })

        def save_fig(fig, path: Path):
            with open(path, "wb") as fp:
                fig.savefig(fp, format="png", dpi=200, bbox_inches="tight")
            plt.close(fig)

        plan = json.loads((WORK_DIR / "experiment_plan.json").read_text(encoding="utf-8"))
        df_raw = pd.read_csv(plan["dataset_path"])
        n_raw_rows, n_raw_cols = df_raw.shape

        target_col = plan["target_col"]
        if target_col not in df_raw.columns:
            raise ValueError(f"Hedef sütun '{target_col}' veri setinde bulunamadı: {list(df_raw.columns)}")

        df = df_raw.dropna(subset=[target_col]).copy()
        drop_cols = [c for c in plan.get("drop_cols", []) if c in df.columns and c != target_col]
        # Kimlik benzeri tekil sütunları otomatik temizle
        for c in list(df.columns):
            if c == target_col or c in drop_cols:
                continue
            if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 60:
                drop_cols.append(c)
        df = df.drop(columns=drop_cols)

        # Hedef kodlama
        y_raw = df[target_col].astype(str)
        vc_all = y_raw.value_counts()
        valid_classes = vc_all[vc_all >= 10].index.tolist()
        df = df[y_raw.isin(valid_classes)].reset_index(drop=True)
        y_raw = df[target_col].astype(str)

        class_names = sorted(y_raw.unique().tolist(), key=lambda k: (-int((y_raw == k).sum()), k))
        class_to_idx = {c: i for i, c in enumerate(class_names)}
        y_full = y_raw.map(class_to_idx).to_numpy(dtype=int)
        X_full = df.drop(columns=[target_col]).copy()

        # Türetilmiş özellikler (satır içi, sızıntısız)
        derived_added = []
        for dspec in plan.get("derived_features", [])[:2]:
            ca, cb, nn, op = dspec.get("col_a"), dspec.get("col_b"), dspec.get("new_name"), dspec.get("op")
            if ca in X_full.columns and cb in X_full.columns and nn and nn not in X_full.columns:
                if pd.api.types.is_numeric_dtype(X_full[ca]) and pd.api.types.is_numeric_dtype(X_full[cb]):
                    a_s = X_full[ca].astype(float)
                    b_s = X_full[cb].astype(float)
                    if op == "ratio":
                        denom = b_s.replace(0, np.nan)
                        X_full[nn] = (a_s / denom).fillna(0.0).round(4)
                        derived_added.append(nn)
                    elif op == "sum":
                        X_full[nn] = (a_s + b_s).round(4)
                        derived_added.append(nn)

        mode = plan.get("execution_mode", "fast_demo")
        n_splits = 5 if mode == "fast_demo" else 10
        max_rows = 6000 if mode == "fast_demo" else len(X_full)
        sampled_note = "Tam Veri (%100)"
        if len(X_full) > max_rows:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=42)
            idx_sub, _ = next(sss.split(X_full, y_full))
            X = X_full.iloc[idx_sub].reset_index(drop=True)
            y = y_full[idx_sub]
            sampled_note = f"Hızlı Canlı Demo Tabakalı Örneklem ({max_rows:,} / {len(X_full):,} gözlem)"
        else:
            X, y = X_full.reset_index(drop=True), y_full

        n_classes = len(class_names)
        labels_idx = list(range(n_classes))

        # Birincil pozitif sınıf (en küçük azınlık veya planda belirtilen)
        pos_name = str(plan.get("primary_positive_class", ""))
        pos_idx = class_to_idx.get(pos_name, n_classes - 1)
        pos_name = class_names[pos_idx]

        cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
        num_cols = [c for c in X.columns if c not in cat_cols]

        def sel_num(df_in):
            return [c for c in df_in.columns if c in num_cols]

        def sel_cat(df_in):
            return [c for c in df_in.columns if c in cat_cols]

        def make_prep(scale: bool):
            steps_n = [("imp", SimpleImputer(strategy="median"))]
            if scale:
                steps_n.append(("sc", StandardScaler()))
            num_pipe = Pipeline(steps_n)
            cat_pipe = Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ])
            trs = []
            if num_cols:
                trs.append(("num", num_pipe, sel_num))
            if cat_cols:
                trs.append(("cat", cat_pipe, sel_cat))
            return ColumnTransformer(trs, remainder="drop")

        # Ölçek farkı ve korelasyon analizi
        scale_rows = []
        for c in num_cols:
            s = pd.to_numeric(X[c], errors="coerce").dropna()
            if len(s) == 0:
                continue
            q1, q3 = np.percentile(s, [25, 75])
            iqr = q3 - q1
            out_n = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            scale_rows.append({
                "Oznitelik": c,
                "En_Kucuk": round(float(s.min()), 4),
                "En_Buyuk": round(float(s.max()), 4),
                "Aralik": round(float(s.max() - s.min()), 4),
                "Ortalama": round(float(s.mean()), 4),
                "Std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
                "IQR_Uc_Deger": out_n,
            })
        df_scale = pd.DataFrame(scale_rows).sort_values("Aralik", ascending=False) if scale_rows else pd.DataFrame()
        if not df_scale.empty:
            df_scale.to_csv(OUT_TAB / "olcek_farki.csv", index=False)
            nz = df_scale[df_scale["Aralik"] > 0]
            scale_ratio = float(nz.iloc[0]["Aralik"] / nz.iloc[-1]["Aralik"]) if len(nz) >= 2 else 1.0
        else:
            scale_ratio = 1.0

        corr_rows = []
        for c in num_cols:
            s = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
            rho, _ = stats.spearmanr(s, y)
            corr_rows.append({"Oznitelik": c, "Spearman_rho": round(float(np.nan_to_num(rho, nan=0.0)), 4)})
        df_corr = pd.DataFrame(corr_rows).reindex(
            pd.DataFrame(corr_rows)["Spearman_rho"].abs().sort_values(ascending=False).index
        ) if corr_rows else pd.DataFrame(columns=["Oznitelik", "Spearman_rho"])
        df_corr.to_csv(OUT_TAB / "korelasyon_analizi.csv", index=False)

        # Şekil 1: Sınıf dağılımı ve korelasyon
        counts_c = [int((y == i).sum()) for i in labels_idx]
        imbalance_ratio = round(max(counts_c) / max(1, min(counts_c)), 2)
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))
        bars = axes[0].bar(class_names, counts_c, color=[PALETTE[i % len(PALETTE)] for i in labels_idx], width=0.56)
        axes[0].set_title(f"(a) Hedef Sınıf Dağılımı (n = {len(y):,})".replace(",", "."))
        axes[0].set_ylabel("Gözlem Sayısı")
        axes[0].set_ylim(0, max(counts_c) * 1.18)
        axes[0].grid(axis="x", visible=False)
        for b, cnt in zip(bars, counts_c):
            pct = 100.0 * cnt / len(y)
            axes[0].text(b.get_x() + b.get_width() / 2, cnt + max(counts_c) * 0.02,
                         f"{cnt:,}\\n(%{pct:.1f})".replace(",", "."), ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        if not df_corr.empty:
            tc = df_corr.head(10).iloc[::-1]
            axes[1].barh(tc["Oznitelik"], tc["Spearman_rho"],
                         color=[PALETTE[7] if v > 0 else PALETTE[0] for v in tc["Spearman_rho"]], height=0.62)
            axes[1].axvline(0, color=INK2, lw=0.9)
            axes[1].set_xlim(-1.05, 1.05)
            axes[1].set_title("(b) Hedefle En İlişkili Sayısal Öznitelikler (Spearman ρ)")
            axes[1].grid(axis="y", visible=False)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_1_sinif_dagilimi.png")

        # KÖAK (CFS - Hall 1998 / Gök 2017) Sızıntısız Seçici
        class KOAKSelector(BaseEstimator, TransformerMixin):
            def fit(self, X_in, y_in):
                X_df = X_in.copy()
                y_arr = np.asarray(y_in, dtype=float)
                codes = pd.DataFrame(index=X_df.index)
                y_ser = pd.Series(y_arr, index=X_df.index)
                for col in X_df.columns:
                    if col in cat_cols:
                        codes[col] = y_ser.groupby(X_df[col].astype(str)).transform("mean").fillna(y_arr.mean())
                    else:
                        codes[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)
                corr_ff = codes.corr().abs().fillna(0.0)
                r_cf = np.array([abs(np.corrcoef(codes[col], y_arr)[0, 1]) if codes[col].std() > 0 else 0.0 for col in X_df.columns])
                r_cf = np.nan_to_num(r_cf, nan=0.0)
                sel, best_m = [], -1.0
                for _ in range(min(10, len(X_df.columns))):
                    cand_i, cand_m = None, best_m
                    for idx in range(len(X_df.columns)):
                        if idx in sel:
                            continue
                        sub = sel + [idx]
                        k = len(sub)
                        rcf_m = float(r_cf[sub].mean())
                        if k == 1:
                            m = rcf_m
                        else:
                            sm = corr_ff.iloc[sub, sub].to_numpy()
                            rff_m = float((sm.sum() - k) / (k * (k - 1)))
                            m = float((k * rcf_m) / np.sqrt(k + k * (k - 1) * rff_m))
                        if m > cand_m + 1e-5:
                            cand_m, cand_i = m, idx
                    if cand_i is None:
                        break
                    sel.append(cand_i)
                    best_m = cand_m
                if not sel:
                    sel = [int(np.argmax(r_cf))]
                self.selected_features_ = [X_df.columns[i] for i in sel]
                self.merit_ = float(max(0.0, best_m))
                return self

            def transform(self, X_in):
                return X_in[self.selected_features_]

        def compute_metrics(y_t, y_p, y_pr):
            cm = confusion_matrix(y_t, y_p, labels=labels_idx)
            tot = cm.sum()
            specs = []
            for ci in labels_idx:
                tp = cm[ci, ci]
                fp = cm[:, ci].sum() - tp
                fn = cm[ci, :].sum() - tp
                tn = tot - tp - fp - fn
                specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            p_per = precision_score(y_t, y_p, labels=labels_idx, average=None, zero_division=0)
            r_per = recall_score(y_t, y_p, labels=labels_idx, average=None, zero_division=0)
            f_per = f1_score(y_t, y_p, labels=labels_idx, average=None, zero_division=0)

            if n_classes == 2:
                auroc_m = float(roc_auc_score(y_t, y_pr[:, 1]))
                aupr_m = float(average_precision_score((y_t == pos_idx).astype(int), y_pr[:, pos_idx]))
                pos_auroc = float(roc_auc_score((y_t == pos_idx).astype(int), y_pr[:, pos_idx]))
                pos_aupr = aupr_m
            else:
                y_bin = label_binarize(y_t, classes=labels_idx)
                auroc_m = float(roc_auc_score(y_bin, y_pr, average="macro", multi_class="ovr"))
                aupr_m = float(average_precision_score(y_bin, y_pr, average="macro"))
                pos_auroc = float(roc_auc_score(y_bin[:, pos_idx], y_pr[:, pos_idx]))
                pos_aupr = float(average_precision_score(y_bin[:, pos_idx], y_pr[:, pos_idx]))

            return {
                "Accuracy": float(accuracy_score(y_t, y_p)),
                "Precision_M": float(np.mean(p_per)),
                "Recall_M": float(np.mean(r_per)),
                "Specificity_M": float(np.mean(specs)),
                "F1_M": float(np.mean(f_per)),
                "MCC": float(matthews_corrcoef(y_t, y_p)),
                "Kappa": float(cohen_kappa_score(y_t, y_p)),
                "AUROC_M": auroc_m,
                "AUPR_M": aupr_m,
                "Pos_Precision": float(p_per[pos_idx]),
                "Pos_Recall": float(r_per[pos_idx]),
                "Pos_Specificity": float(specs[pos_idx]),
                "Pos_F1": float(f_per[pos_idx]),
                "Pos_AUROC": pos_auroc,
                "Pos_AUPR": pos_aupr,
            }

        n_trees = 150 if mode == "fast_demo" else 300
        nys_comp = min(300, max(30, int(len(X) * 0.5)))

        MODEL_NAMES_8 = [
            "Lojistik Regresyon",
            "KNN (k=5)",
            "Karar Ağacı",
            "SVM (RBF)",
            "Naive Bayes",
            "Random Forest",
            "Gradient Boosting",
            "Extra Trees",
        ]

        models_all = {
            "Dummy (Önsel)": Pipeline([("clf", DummyClassifier(strategy="prior"))]),
            "Lojistik Regresyon": Pipeline([("prep", make_prep(True)), ("clf", LogisticRegression(max_iter=1500, random_state=42))]),
            "KNN (k=5)": Pipeline([("prep", make_prep(True)), ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))]),
            "Karar Ağacı": Pipeline([("prep", make_prep(False)), ("clf", DecisionTreeClassifier(random_state=42))]),
            "SVM (RBF)": Pipeline([
                ("prep", make_prep(True)),
                ("nys", Nystroem(kernel="rbf", n_components=nys_comp, random_state=42)),
                ("clf", LogisticRegression(C=5.0, max_iter=800, random_state=42)),
            ]),
            "Naive Bayes": Pipeline([("prep", make_prep(False)), ("clf", GaussianNB())]),
            "Random Forest": Pipeline([("prep", make_prep(False)), ("clf", RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=-1))]),
            "Gradient Boosting": Pipeline([("prep", make_prep(False)), ("clf", GradientBoostingClassifier(random_state=42))]),
            "Extra Trees": Pipeline([("prep", make_prep(False)), ("clf", ExtraTreesClassifier(n_estimators=n_trees, random_state=42, n_jobs=-1))]),
        }

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        SPLITS = list(skf.split(X, y))

        # 1) Ana Çapraz Doğrulama + Eğitim-CV Farkı
        print("@@STAGE|22|8 Sınıflandırıcı çapraz doğrulama başlıyor...", flush=True)
        oof_preds, oof_probs = {}, {}
        mean_rows, std_rows, tr_cv_rows = [], [], []
        metric_keys = [
            "Accuracy", "Precision_M", "Recall_M", "Specificity_M", "F1_M",
            "MCC", "Kappa", "AUROC_M", "AUPR_M",
            "Pos_Precision", "Pos_Recall", "Pos_Specificity", "Pos_F1", "Pos_AUROC", "Pos_AUPR", "Sure_sn"
        ]

        total_models_cnt = len(models_all)
        for m_idx, (m_name, pipe) in enumerate(models_all.items(), start=1):
            pct_now = 22 + int(32 * (m_idx - 1) / max(1, total_models_cnt))
            print(f"@@STAGE|{pct_now}|Model eğitiliyor ({m_idx}/{total_models_cnt}): {m_name} ({n_splits}-kat ÇD)...", flush=True)
            op = np.zeros(len(y), dtype=int)
            opr = np.zeros((len(y), n_classes), dtype=float)
            f_dicts, tr_f1s = [], []
            for tr_i, va_i in SPLITS:
                mc = clone(pipe)
                ts = time.perf_counter()
                mc.fit(X.iloc[tr_i], y[tr_i])
                fit_s = time.perf_counter() - ts
                yp = mc.predict(X.iloc[va_i])
                ypr = mc.predict_proba(X.iloc[va_i])
                op[va_i], opr[va_i] = yp, ypr
                md = compute_metrics(y[va_i], yp, ypr)
                md["Sure_sn"] = fit_s
                f_dicts.append(md)
                if m_name in MODEL_NAMES_8:
                    tr_f1s.append(float(f1_score(y[tr_i], mc.predict(X.iloc[tr_i]), average="macro", zero_division=0)))

            oof_preds[m_name], oof_probs[m_name] = op, opr
            df_fd = pd.DataFrame(f_dicts)
            mr = {"Model": m_name}
            sr = {"Model": m_name}
            for mk in metric_keys:
                mr[mk] = round(float(df_fd[mk].mean()), 4)
                sr[mk] = round(float(df_fd[mk].std(ddof=1)), 4)
            mean_rows.append(mr)
            std_rows.append(sr)
            if m_name in MODEL_NAMES_8:
                tr_cv_rows.append({
                    "Model": m_name,
                    "Egitim_F1_M": round(float(np.mean(tr_f1s)), 4),
                    "CV_F1_M": mr["F1_M"],
                    "CV_F1_Std": sr["F1_M"],
                    "Fark": round(float(np.mean(tr_f1s) - mr["F1_M"]), 4),
                })

        df_mean = pd.DataFrame(mean_rows)
        df_std = pd.DataFrame(std_rows)
        df_tr_cv = pd.DataFrame(tr_cv_rows)
        df_mean.to_csv(OUT_TAB / "cv_ortalama.csv", index=False)
        df_std.to_csv(OUT_TAB / "cv_std.csv", index=False)
        df_tr_cv.to_csv(OUT_TAB / "egitim_cv_karsilastirma.csv", index=False)

        df_8 = df_mean[df_mean["Model"].isin(MODEL_NAMES_8)].copy().reset_index(drop=True)
        champ_model = str(df_8.sort_values("F1_M", ascending=False).iloc[0]["Model"])

        # 9 ölçüt bazında 1..8 sıra tablosu
        rank_metrics = ["Accuracy", "Precision_M", "Recall_M", "Specificity_M", "F1_M", "MCC", "Kappa", "AUROC_M", "AUPR_M"]
        rank_df = pd.DataFrame({"Model": df_8["Model"]})
        for rm_col in rank_metrics:
            rank_df[f"Sira_{rm_col}"] = df_8[rm_col].rank(ascending=False, method="min").astype(int)
        rank_df["Ortalama_Sira"] = rank_df[[f"Sira_{c}" for c in rank_metrics]].mean(axis=1).round(2)
        rank_df = rank_df.sort_values("Ortalama_Sira").reset_index(drop=True)
        rank_df.to_csv(OUT_TAB / "model_siralama.csv", index=False)

        # 2) KÖAK (CFS) Öznitelik Seçimi Deneyi
        print("@@STAGE|56|KÖAK (CFS) öznitelik seçimi 8 model üzerinde çalıştırılıyor...", flush=True)
        koak_counter = Counter()
        koak_merits = []
        koak_sels = []
        for tr_i, _ in SPLITS:
            ks = KOAKSelector().fit(X.iloc[tr_i], y[tr_i])
            koak_sels.append(ks.selected_features_)
            koak_merits.append(ks.merit_)
            for ft in ks.selected_features_:
                koak_counter[ft] += 1

        koak_rows = []
        for m_name in MODEL_NAMES_8:
            k_f1s, k_accs = [], []
            for fi, (tr_i, va_i) in enumerate(SPLITS):
                scols = koak_sels[fi]
                # Alt küme için dinamik ön işleyici
                sub_num = [c for c in scols if c in num_cols]
                sub_cat = [c for c in scols if c in cat_cols]
                need_sc = m_name in {"Lojistik Regresyon", "KNN (k=5)", "SVM (RBF)"}
                trs_sub = []
                if sub_num:
                    ns_p = [("imp", SimpleImputer(strategy="median"))]
                    if need_sc:
                        ns_p.append(("sc", StandardScaler()))
                    trs_sub.append(("num", Pipeline(ns_p), sub_num))
                if sub_cat:
                    trs_sub.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), sub_cat))
                prep_sub = ColumnTransformer(trs_sub, remainder="drop")
                base_clf = clone(models_all[m_name].steps[-1][1])
                if m_name == "SVM (RBF)":
                    mc = Pipeline([("prep", prep_sub), ("nys", Nystroem(kernel="rbf", n_components=min(150, max(15, len(tr_i)//2)), random_state=42)), ("clf", base_clf)])
                else:
                    mc = Pipeline([("prep", prep_sub), ("clf", base_clf)])
                mc.fit(X.iloc[tr_i][scols], y[tr_i])
                yp = mc.predict(X.iloc[va_i][scols])
                k_f1s.append(float(f1_score(y[va_i], yp, average="macro", zero_division=0)))
                k_accs.append(float(accuracy_score(y[va_i], yp)))
            full_r = df_mean[df_mean["Model"] == m_name].iloc[0]
            koak_rows.append({
                "Model": m_name,
                "Tum_Acc": float(full_r["Accuracy"]),
                "KOAK_Acc": round(float(np.mean(k_accs)), 4),
                "Tum_F1_M": float(full_r["F1_M"]),
                "KOAK_F1_M": round(float(np.mean(k_f1s)), 4),
                "Fark_F1": round(float(np.mean(k_f1s) - full_r["F1_M"]), 4),
            })
        df_koak = pd.DataFrame(koak_rows)
        df_koak.to_csv(OUT_TAB / "koak_karsilastirma.csv", index=False)

        # 3) Ölçekleme & SMOTE Veri Sızıntısı Deneyi
        print("@@STAGE|68|Ölçekleme, SMOTE sızıntısı ve aşırı öğrenme (max_depth) testleri...", flush=True)
        X_unsc = make_prep(False).fit_transform(X)
        X_sc_all = make_prep(True).fit_transform(X)
        leak_rows = []
        min_class_n = int(min(counts_c))
        k_smote = max(1, min(5, min_class_n - 1))
        if min_class_n >= 4 and imbalance_ratio > 1.15:
            X_sm_leak, y_sm_leak = SMOTE(k_neighbors=k_smote, random_state=42).fit_resample(X_sc_all, y)
            skf_l = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            l_f1, o_f1 = [], []
            for tr_l, va_l in skf_l.split(X_sm_leak, y_sm_leak):
                p_l = KNeighborsClassifier(n_neighbors=5, n_jobs=-1).fit(X_sm_leak[tr_l], y_sm_leak[tr_l]).predict(X_sm_leak[va_l])
                l_f1.append(float(f1_score(y_sm_leak[va_l], p_l, average="macro")))
            for tr_o, va_o in SPLITS:
                min_tr = int(min(Counter(y[tr_o]).values()))
                ip = ImbPipeline([("prep", make_prep(True)), ("sm", SMOTE(k_neighbors=max(1, min(5, min_tr - 1)), random_state=42)), ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))])
                p_o = ip.fit(X.iloc[tr_o], y[tr_o]).predict(X.iloc[va_o])
                o_f1.append(float(f1_score(y[va_o], p_o, average="macro")))
            smote_leak_knn = {"CV_Oncesi_Sizintili_F1": round(float(np.mean(l_f1)), 4), "Pipeline_Dogru_F1": round(float(np.mean(o_f1)), 4), "Sisme": round(float(np.mean(l_f1) - np.mean(o_f1)), 4)}
        else:
            smote_leak_knn = {"CV_Oncesi_Sizintili_F1": 0.0, "Pipeline_Dogru_F1": 0.0, "Sisme": 0.0}

        for sc_m, sc_clf in [("Lojistik Regresyon", LogisticRegression(max_iter=300, random_state=42)), ("KNN (k=5)", KNeighborsClassifier(5, n_jobs=-1)), ("Karar Ağacı", DecisionTreeClassifier(random_state=42))]:
            u_f1 = [float(f1_score(y[va_i], clone(sc_clf).fit(X_unsc[tr_i], y[tr_i]).predict(X_unsc[va_i]), average="macro", zero_division=0)) for tr_i, va_i in SPLITS]
            p_f1 = float(df_mean[df_mean["Model"] == sc_m]["F1_M"].iloc[0])
            leak_rows.append({"Model": sc_m, "Olceksiz_F1": round(float(np.mean(u_f1)), 4), "Pipeline_Olcekli_F1": p_f1, "Olcekleme_Farki": round(p_f1 - float(np.mean(u_f1)), 4)})
        df_scale_exp = pd.DataFrame(leak_rows)
        df_scale_exp.to_csv(OUT_TAB / "olcekleme_deneyi.csv", index=False)

        # 4) Karar Ağacı max_depth Taraması
        depth_rows = []
        for dv in [1, 2, 4, 6, 8, 12, None]:
            tf, vf = [], []
            for tr_i, va_i in SPLITS:
                dp = Pipeline([("prep", make_prep(False)), ("clf", DecisionTreeClassifier(max_depth=dv, random_state=42))]).fit(X.iloc[tr_i], y[tr_i])
                tf.append(float(f1_score(y[tr_i], dp.predict(X.iloc[tr_i]), average="macro", zero_division=0)))
                vf.append(float(f1_score(y[va_i], dp.predict(X.iloc[va_i]), average="macro", zero_division=0)))
            depth_rows.append({"max_depth": "Sınırsız" if dv is None else str(dv), "Egitim_F1": round(float(np.mean(tf)), 4), "CV_F1": round(float(np.mean(vf)), 4)})
        df_depth = pd.DataFrame(depth_rows)
        df_depth.to_csv(OUT_TAB / "derinlik_taramasi.csv", index=False)

        # 5) Doğrulama Permütasyon Özellik Önemi
        tr0, va0 = SPLITS[0]
        champ_fit = clone(models_all[champ_model]).fit(X.iloc[tr0], y[tr0])
        pi = permutation_importance(champ_fit, X.iloc[va0], y[va0], scoring=make_scorer(f1_score, average="macro", zero_division=0), n_repeats=4, random_state=42)
        koak_top = {k for k, v in koak_counter.items() if v >= max(1, n_splits // 2)}
        df_perm = pd.DataFrame([
            {"Oznitelik": c, "Delta_F1": round(float(pi.importances_mean[i]), 5), "Std": round(float(pi.importances_std[i]), 5), "KOAK": "Evet" if c in koak_top else "Hayır"}
            for i, c in enumerate(X.columns)
        ]).sort_values("Delta_F1", ascending=False)
        df_perm.to_csv(OUT_TAB / "ozellik_onemi.csv", index=False)

        # 6) Prevalans - PPV Tablosu
        ch_r = df_mean[df_mean["Model"] == champ_model].iloc[0]
        sens_c = max(0.01, float(ch_r["Pos_Recall"]))
        spec_c = min(0.9995, max(0.50, float(ch_r["Pos_Specificity"])))
        emp_prev = float((y == pos_idx).mean())
        ppv_rows = []
        for lbl_s, pv in [("Düşük Prevalans (%1,0)", 0.01), ("Orta Prevalans (%5,0)", 0.05), (f"Veri Seti Prevalansı (%{100*emp_prev:.1f})", emp_prev), ("Yüksek Risk Grubu (%20,0)", 0.20)]:
            ppv = (sens_c * pv) / (sens_c * pv + (1.0 - spec_c) * (1.0 - pv))
            ppv_rows.append({"Senaryo": lbl_s, "Prevalans_Yuzde": round(100 * pv, 2), "Duyarlilik": round(sens_c, 4), "Ozgulluk": round(spec_c, 4), "PPV": round(ppv, 4), "Yanlis_Alarm_100": round(100 * (1 - ppv), 1)})
        df_ppv = pd.DataFrame(ppv_rows)
        df_ppv.to_csv(OUT_TAB / "ppv_tablosu.csv", index=False)

        # --- GRAFİKLER (Şekil 2..6) ---
        print("@@STAGE|80|200 dpi Türkçe bilimsel grafikler ve sonuclar.json üretiliyor...", flush=True)
        # Şekil 2: 2x4 Karışıklık Matrisleri
        fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.4))
        short_cls = [c[:10] for c in class_names]
        for idx_m, m_n in enumerate(MODEL_NAMES_8):
            ax = axes[idx_m // 4, idx_m % 4]
            cm_m = confusion_matrix(y, oof_preds[m_n], labels=labels_idx)
            ax.imshow(cm_m, cmap=SEQ_BLUE, aspect="auto")
            r_m = df_mean[df_mean["Model"] == m_n].iloc[0]
            ax.set_title(f"{m_n}\\n(Acc={r_m['Accuracy']:.3f} | F1={r_m['F1_M']:.3f})".replace(".", ","), fontsize=8.8)
            ax.set_xticks(range(n_classes), short_cls, rotation=25, fontsize=7.5)
            ax.set_yticks(range(n_classes), short_cls if idx_m % 4 == 0 else [], fontsize=7.5)
            ax.grid(False)
            if n_classes <= 6:
                th = cm_m.max() * 0.52
                for ri in range(n_classes):
                    for ci in range(n_classes):
                        ax.text(ci, ri, f"{cm_m[ri, ci]}", ha="center", va="center", fontsize=7.5, color="white" if cm_m[ri, ci] > th else INK)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_2_confusion_matrisleri.png")

        # Şekil 3: ROC ve PR Eğrileri
        y_pos_b = (y == pos_idx).astype(int)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
        for i_m, m_n in enumerate(MODEL_NAMES_8):
            fpr, tpr, _ = roc_curve(y_pos_b, oof_probs[m_n][:, pos_idx])
            pr_p, pr_r, _ = precision_recall_curve(y_pos_b, oof_probs[m_n][:, pos_idx])
            rm = df_mean[df_mean["Model"] == m_n].iloc[0]
            axes[0].plot(fpr, tpr, color=PALETTE[i_m], lw=1.8, label=f"{m_n} ({rm['Pos_AUROC']:.3f})".replace(".", ","))
            axes[1].plot(pr_r, pr_p, color=PALETTE[i_m], lw=1.8, label=f"{m_n} ({rm['Pos_AUPR']:.3f})".replace(".", ","))
        axes[0].plot([0, 1], [0, 1], "--", color=RULE)
        axes[0].set(title=f"(a) ROC Eğrileri (Pozitif: {pos_name})", xlabel="Yanlış Pozitif Oranı (FPR)", ylabel="Duyarlılık (TPR)")
        axes[0].legend(loc="lower right", fontsize=7.6)
        axes[1].axhline(float(y_pos_b.mean()), ls="--", color=INK2, lw=1.0)
        axes[1].set(title=f"(b) Kesinlik–Duyarlılık (PR) Eğrileri ({pos_name})", xlabel="Duyarlılık (Recall)", ylabel="Kesinlik (Precision)")
        axes[1].legend(loc="lower left", fontsize=7.6)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_3_roc_pr.png")

        # Şekil 4: 2x2 Ana Model Karşılaştırması
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.2))
        m8_df = df_mean[df_mean["Model"].isin(MODEL_NAMES_8)].set_index("Model")
        s8_df = df_std[df_std["Model"].isin(MODEL_NAMES_8)].set_index("Model")
        for idx_p, (col_p, ttl_p) in enumerate([("Accuracy", "(a) Doğruluk"), ("F1_M", "(b) Makro F1 (Birincil)"), ("MCC", "(c) MCC"), ("AUPR_M", "(d) Makro AUPR")]):
            ax = axes[idx_p // 2, idx_p % 2]
            ord_m = m8_df[col_p].sort_values(ascending=True).index.tolist()
            vals = m8_df.loc[ord_m, col_p].to_numpy()
            stds = s8_df.loc[ord_m, col_p].to_numpy()
            yp = np.arange(len(ord_m))
            ax.barh(yp, vals, xerr=stds, height=0.6, color=[PALETTE[0] if m == champ_model else "#7aa6dc" for m in ord_m], capsize=3)
            ax.set_yticks(yp, ord_m)
            ax.set_xlim(max(0.0, float(vals.min()) - 0.10), min(1.05, float(vals.max()) + 0.08))
            ax.set_title(ttl_p)
            ax.grid(axis="y", visible=False)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_4_model_karsilastirma.png")

        # Şekil 5: Aşırı Öğrenme (Derinlik Taraması + Eğitim vs CV)
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
        xd = np.arange(len(df_depth))
        axes[0].plot(xd, df_depth["Egitim_F1"], "o--", color=PALETTE[1], lw=1.9, label="Eğitim Makro F1")
        axes[0].plot(xd, df_depth["CV_F1"], "s-", color=PALETTE[0], lw=2.0, label=f"{n_splits}-Kat ÇD Makro F1")
        axes[0].set_xticks(xd, df_depth["max_depth"])
        axes[0].set(title="(a) Karar Ağacı max_depth Taraması", xlabel="max_depth", ylabel="Makro F1")
        axes[0].legend(loc="lower right", fontsize=8.2)

        tcs = df_tr_cv.sort_values("CV_F1_M", ascending=True)
        ytc = np.arange(len(tcs))
        axes[1].barh(ytc - 0.17, tcs["Egitim_F1_M"], height=0.34, color=PALETTE[1], label="Eğitim Makro F1")
        axes[1].barh(ytc + 0.17, tcs["CV_F1_M"], height=0.34, color=PALETTE[0], label=f"{n_splits}-Kat ÇD Makro F1")
        axes[1].set_yticks(ytc, tcs["Model"])
        axes[1].set_xlim(max(0.0, float(tcs["CV_F1_M"].min()) - 0.1), 1.06)
        axes[1].set(title="(b) Eğitim ve Doğrulama Makro F1 Farkı", xlabel="Makro F1")
        axes[1].legend(loc="lower right", fontsize=8.2)
        axes[1].grid(axis="y", visible=False)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_5_asiri_ogrenme.png")

        # Şekil 6: KÖAK Etkisi ve Permütasyon Önemi
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
        ks_df = df_koak.sort_values("Tum_F1_M", ascending=True)
        yk = np.arange(len(ks_df))
        axes[0].barh(yk - 0.17, ks_df["Tum_F1_M"], height=0.34, color=PALETTE[0], label=f"Tüm Öznitelikler ({X.shape[1]})")
        axes[0].barh(yk + 0.17, ks_df["KOAK_F1_M"], height=0.34, color=PALETTE[2], label=f"KÖAK Alt Kümesi ({len(koak_top)})")
        axes[0].set_yticks(yk, ks_df["Model"])
        axes[0].set_ylim(-0.6, len(ks_df) + 0.65)
        axes[0].set(title="(a) KÖAK (CFS) Öznitelik Seçimi Etkisi", xlabel="Makro F1")
        axes[0].legend(loc="upper left", ncol=2, fontsize=7.8)
        axes[0].grid(axis="y", visible=False)

        tp_df = df_perm.head(10).iloc[::-1]
        ypi = np.arange(len(tp_df))
        lbls_pi = [f"★ {r['Oznitelik']}" if r["KOAK"] == "Evet" else r["Oznitelik"] for _, r in tp_df.iterrows()]
        axes[1].barh(ypi, tp_df["Delta_F1"], xerr=tp_df["Std"], height=0.58, color=PALETTE[0], capsize=2)
        axes[1].set_yticks(ypi, lbls_pi, fontsize=8.2)
        axes[1].set(title=f"(b) {champ_model} Permütasyon Önemi (★ = KÖAK)", xlabel="ΔMakro F1")
        axes[1].grid(axis="y", visible=False)
        plt.tight_layout()
        save_fig(fig, OUT_FIG / "sekil_6_koak_ve_onem.png")

        out_json = {
            "meta": {
                "ham_gozlem": int(n_raw_rows),
                "analiz_gozlem": int(len(X)),
                "ornekleme_notu": sampled_note,
                "oznitelik_sayisi": int(X.shape[1]),
                "sayisal_sayisi": int(len(num_cols)),
                "kategorik_sayisi": int(len(cat_cols)),
                "turetilmis_sutunlar": derived_added,
                "hedef_sutun": target_col,
                "sinif_sayisi": int(n_classes),
                "sinif_dagilimi": {class_names[i]: int(counts_c[i]) for i in labels_idx},
                "birincil_pozitif_sinif": pos_name,
                "dengesizlik_orani": imbalance_ratio,
                "olcek_orani": round(scale_ratio, 2),
                "n_splits": int(n_splits),
                "sampiyon_model": champ_model,
                "koak_merit": round(float(np.mean(koak_merits)), 4),
                "koak_secilenler": [k for k, _ in koak_counter.most_common()],
                "smote_sizinti_knn": smote_leak_knn,
                "toplam_sure_sn": round(time.time() - T0, 2),
                "surumler": {"Python": sys.version.split()[0], "scikit-learn": sklearn.__version__},
            },
            "cv_ortalama": df_mean.to_dict(orient="records"),
            "cv_std": df_std.to_dict(orient="records"),
            "model_siralama": rank_df.to_dict(orient="records"),
            "olcek_farki": (pd.concat([df_scale.head(6), df_scale.tail(4)]).drop_duplicates(subset=["Oznitelik"]).to_dict(orient="records") if not df_scale.empty else []),
            "koak_siklik": [{"Oznitelik": k, "Secilme": int(v), "Toplam_Kat": int(n_splits)} for k, v in koak_counter.most_common()],
            "egitim_cv": df_tr_cv.to_dict(orient="records"),
            "koak_karsilastirma": df_koak.to_dict(orient="records"),
            "olcekleme_deneyi": df_scale_exp.to_dict(orient="records"),
            "derinlik_taramasi": df_depth.to_dict(orient="records"),
            "ozellik_onemi": df_perm.head(10).to_dict(orient="records"),
            "ppv_tablosu": df_ppv.to_dict(orient="records"),
        }
        (WORK_DIR / "sonuclar.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"BASARILI: Sampiyon={champ_model} | Sure={out_json['meta']['toplam_sure_sn']}s")
        '''
    )
    script_path.write_text(script_code, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-X", "utf8", "-u", str(script_path.resolve())],
        cwd=str(run_dir.resolve()),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )

    def _watch_stop():
        if stop_event is None:
            return
        while proc.poll() is None:
            if stop_event.wait(0.25):
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                break

    watcher = threading.Thread(target=_watch_stop, daemon=True)
    watcher.start()

    lines_out = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line_s = raw_line.rstrip("\r\n")
        if line_s.startswith("@@STAGE|"):
            parts = line_s.split("|", 2)
            if len(parts) == 3 and progress_cb is not None:
                try:
                    progress_cb(int(parts[1]), parts[2])
                except Exception:
                    pass
        else:
            lines_out.append(line_s)
    ret_code = proc.wait()
    if stop_event is not None and stop_event.is_set():
        lines_out.append("⏹️ Kullanıcı tarafından durduruldu.")
    log_text = "\n".join(lines_out)
    (run_dir / "cikti_log.txt").write_text(log_text, encoding="utf-8")

    ok = (ret_code == 0) and (not (stop_event and stop_event.is_set())) and (run_dir / "sonuclar.json").exists()
    return script_path, ok, log_text.strip()
