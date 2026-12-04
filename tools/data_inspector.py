from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


def inspect_dataset(csv_path: Path) -> Dict[str, Any]:
    """
    Veri setini okuyarak LLM Planlayıcı Ajan için özlü, gerçek istatistiksel profil üretir.
    Ham veriyi LLM'e göndermediği için token harcaması çok düşüktür (~600 token).
    """
    df = pd.read_csv(csv_path)
    n_rows, n_cols = df.shape

    columns_info = []
    candidate_targets = []
    likely_id_cols = []

    for col in df.columns:
        s = df[col]
        n_uniq = int(s.nunique(dropna=True))
        n_miss = int(s.isna().sum())
        dtype_str = str(s.dtype)
        is_num = bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))

        col_low = col.lower()
        if (
            col_low == "id"
            or col_low.endswith("_id")
            or col_low.startswith("id_")
            or (n_uniq == n_rows and n_rows > 50)
        ):
            likely_id_cols.append(col)

        info: Dict[str, Any] = {
            "name": col,
            "dtype": dtype_str,
            "is_numeric": is_num,
            "n_unique": n_uniq,
            "missing": n_miss,
        }
        if is_num:
            s_clean = s.dropna().astype(float)
            if len(s_clean) > 0:
                info["min"] = round(float(s_clean.min()), 4)
                info["max"] = round(float(s_clean.max()), 4)
                info["mean"] = round(float(s_clean.mean()), 4)
        if 2 <= n_uniq <= 10 and col not in likely_id_cols:
            vc = s.value_counts(dropna=True).head(10).to_dict()
            info["class_counts"] = {str(k): int(v) for k, v in vc.items()}
            candidate_targets.append(col)

        columns_info.append(info)

    # Varsayılan hedef tahmini: son sütun 2..10 sınıflıysa o, değilse bilinen anahtar kelimeler
    heuristic_target = df.columns[-1]
    target_keywords = ["risk", "target", "class", "diagnosis", "label", "outcome", "churn", "survived", "status"]
    for c_cand in reversed(candidate_targets):
        if any(tk in c_cand.lower() for tk in target_keywords):
            heuristic_target = c_cand
            break
    else:
        if candidate_targets:
            heuristic_target = candidate_targets[-1]

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "missing_total": int(df.isna().sum().sum()),
        "likely_id_cols": likely_id_cols,
        "candidate_targets": candidate_targets,
        "heuristic_target": heuristic_target,
        "columns": columns_info,
    }
