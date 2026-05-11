import io
import re
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection

from node_editor.models import NodeItem


def _persist_parquet(node_item: NodeItem, df: pd.DataFrame) -> Document:
    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name="Parquet")
    parquet_filename = f"{node_item.html_id}.parquet"

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection,
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        return existing_doc

    return Document.objects.create(
        title=node_item.html_id,
        file=parquet_file,
        collection=collection,
    )


def init_cleaning_from_parent(node_item: NodeItem) -> dict:
    """On connection: copy parent's parquet to this node and set preview (same pattern as filter)."""
    if not node_item.parent:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "No parent connected.",
        }

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")

    if parquet_file_id is None:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "Run the parent node first.",
        }

    try:
        parquet_doc = Document.objects.get(id=parquet_file_id)
    except Document.DoesNotExist:
        return {
            "html_table": "",
            "stats": {"rows": 0, "columns": 0, "column_names": []},
            "message": "Parent parquet document not found.",
        }

    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    parquet_buffer = io.BytesIO()
    df.to_parquet(parquet_buffer, index=False, engine="pyarrow")
    parquet_buffer.seek(0)

    collection, _ = Collection.objects.get_or_create(name="Parquet")
    parquet_filename = f"{node_item.html_id}.parquet"

    existing_doc = Document.objects.filter(
        title=node_item.html_id,
        collection=collection,
    ).first()

    parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

    if existing_doc:
        existing_doc.file.save(parquet_filename, parquet_file, save=True)
        parquet_doc = existing_doc
    else:
        parquet_doc = Document.objects.create(
            title=node_item.html_id,
            file=parquet_file,
            collection=collection,
        )

    return {
        "html_table": df.head().to_html(index=False),
        "stats": {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
        },
        "parquet_file_id": parquet_doc.id,
        "parquet_file_url": parquet_doc.file.url,
        "parquet_file_title": parquet_doc.title,
    }


def _string_like_columns(df: pd.DataFrame) -> List[str]:
    out = []
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
            out.append(c)
    return out


def _numeric_columns(df: pd.DataFrame, subset: Optional[List[str]] = None) -> List[str]:
    cols = subset if subset else list(df.columns)
    return [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]


def _to_snake_case(name: str) -> str:
    s = re.sub(r"[^\w\s-]", "", str(name), flags=re.UNICODE)
    s = re.sub(r"[-\s]+", "_", s.strip())
    s = re.sub(r"_+", "_", s)
    return s.lower().strip("_")


def _step_duplicates(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    mode = (config or {}).get("mode", "all")
    subset = (config or {}).get("subset_columns") or []
    if mode == "subset":
        if not subset:
            raise ValueError(
                "Duplicate removal by column requires at least one column in subset_columns."
            )
        missing = [c for c in subset if c not in df.columns]
        if missing:
            raise ValueError(f"Unknown columns for duplicate subset: {missing}")
        return df.drop_duplicates(subset=list(subset), keep="first").reset_index(drop=True)
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def _step_missing_values(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg = config or {}
    strategy = str(cfg.get("strategy", "fill_mean")).strip().lower()
    max_frac = float(cfg.get("drop_columns_max_null_fraction", 0.5))
    const_raw = cfg.get("fill_constant_value", "0")

    if strategy == "drop_rows":
        return df.dropna(how="any").reset_index(drop=True)

    if strategy == "drop_columns":
        if len(df) == 0:
            return df
        null_frac = df.isna().mean()
        drop_cols = null_frac[null_frac > max_frac].index.tolist()
        return df.drop(columns=drop_cols, errors="ignore")

    if strategy == "fill_mean":
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                m = out[c].mean()
                out[c] = out[c].fillna(m)
        return out

    if strategy == "fill_median":
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                med = out[c].median()
                out[c] = out[c].fillna(med)
        return out

    if strategy == "fill_mode":
        out = df.copy()
        for c in out.columns:
            modes = out[c].mode(dropna=True)
            if len(modes) > 0:
                out[c] = out[c].fillna(modes.iloc[0])
        return out

    if strategy == "fill_constant":
        out = df.copy()
        for c in out.columns:
            if pd.api.types.is_numeric_dtype(out[c]):
                v = pd.to_numeric(const_raw, errors="coerce")
                if pd.isna(v):
                    v = const_raw
                out[c] = out[c].fillna(v)
            else:
                out[c] = out[c].fillna(const_raw)
        return out

    if strategy in ("ffill", "forward_fill"):
        return df.ffill()

    if strategy in ("bfill", "backward_fill"):
        return df.bfill()

    raise ValueError(f"Unsupported missing-values strategy: {strategy}")


def _clean_text_series(
    s: pd.Series,
    trim: bool,
    case: str,
    remove_special: bool,
    standardize_spacing: bool,
) -> pd.Series:
    out = s.astype("string")
    if trim:
        out = out.str.strip()
    case = (case or "none").strip().lower()
    if case == "lower":
        out = out.str.lower()
    elif case == "upper":
        out = out.str.upper()
    if remove_special:
        out = out.str.replace(r"[^0-9a-zA-Z\s]", "", regex=True)
    if standardize_spacing:
        out = out.str.replace(r"\s+", " ", regex=True)
    return out


def _step_text_clean(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg = config or {}
    trim = bool(cfg.get("trim_whitespace", True))
    case = cfg.get("case_normalization", "none")
    remove_special = bool(cfg.get("remove_special_characters", False))
    standardize_spacing = bool(cfg.get("standardize_spacing", True))
    columns = cfg.get("columns") or []

    out = df.copy()
    target_cols = [c for c in columns if c in out.columns] if columns else _string_like_columns(out)
    for c in target_cols:
        out[c] = _clean_text_series(
            out[c], trim, case, remove_special, standardize_spacing
        )
    return out


def _step_column_names(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    style = (config or {}).get("style", "snake_case")
    style = str(style).strip().lower()
    if style in ("snake_case", "lower_underscore"):
        new_names = []
        used = set()
        for c in df.columns:
            base = _to_snake_case(str(c)) or "column"
            name = base
            i = 1
            while name in used:
                i += 1
                name = f"{base}_{i}"
            used.add(name)
            new_names.append(name)
        out = df.copy()
        out.columns = new_names
        return out
    raise ValueError(f"Unsupported column name style: {style}")


def _parse_bool_series(s: pd.Series) -> Optional[pd.Series]:
    lowered = s.astype("string").str.strip().str.lower()
    uniques = set(lowered.dropna().unique().tolist())
    allowed = {"true", "false", "1", "0", "yes", "no", "y", "n", "t", "f"}
    if not uniques or not uniques.issubset(allowed):
        return None
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
        "t": True,
        "f": False,
    }
    return lowered.map(mapping)


def _auto_convert_column(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s
    as_str = s.astype("string")
    nn = as_str.notna() & (as_str.str.strip() != "")
    if not nn.any():
        return s
    b = _parse_bool_series(s)
    if b is not None and b.notna().sum() == nn.sum():
        return b

    num = pd.to_numeric(as_str.str.strip(), errors="coerce")
    if num.notna().sum() / nn.sum() >= 0.8:
        if (num.dropna() == num.dropna().astype(np.int64)).all():
            return num.astype("Int64")
        return num.astype(float)

    # Skip datetime inference for very short tokens (avoids noisy per-element parsing).
    if int(as_str[nn].astype("string").str.len().max()) < 8:
        return s.astype("string")

    dt = pd.to_datetime(as_str, errors="coerce", utc=False)
    if dt.notna().sum() / nn.sum() >= 0.8:
        return dt
    return s.astype("string")


def _apply_dtype_override(s: pd.Series, dtype: str) -> pd.Series:
    d = str(dtype).strip().lower()
    if d in ("int", "integer"):
        return pd.to_numeric(s, errors="coerce").astype("Int64")
    if d in ("float", "double"):
        return pd.to_numeric(s, errors="coerce").astype(float)
    if d in ("datetime", "date", "timestamp"):
        return pd.to_datetime(s, errors="coerce")
    if d in ("bool", "boolean"):
        b = _parse_bool_series(s.astype("string"))
        if b is None:
            return s
        return b
    if d in ("str", "string", "text"):
        return s.astype("string")
    raise ValueError(f"Unsupported dtype override: {dtype}")


def _step_dtypes(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg = config or {}
    auto = bool(cfg.get("auto_detect", True))
    overrides = cfg.get("overrides") or []

    out = df.copy()
    if auto:
        for c in list(out.columns):
            out[c] = _auto_convert_column(out[c])

    for item in overrides:
        if not isinstance(item, dict):
            continue
        col = item.get("column")
        dtype = item.get("dtype")
        if not col or not dtype or col not in out.columns:
            continue
        out[col] = _apply_dtype_override(out[col], dtype)
    return out


def _iqr_mask(s: pd.Series, mult: float) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    low = q1 - mult * iqr
    high = q3 + mult * iqr
    return (s >= low) & (s <= high) | s.isna()


def _step_outliers(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    cfg = config or {}
    mode = str(cfg.get("mode", "remove_iqr")).strip().lower()
    cols = cfg.get("columns") or []
    mult = float(cfg.get("iqr_multiplier", 1.5))
    z_thr = float(cfg.get("z_threshold", 3))

    num_cols = _numeric_columns(df, cols if cols else None)
    if not num_cols:
        return df

    out = df.copy()

    if mode == "remove_iqr":
        mask = pd.Series(True, index=out.index)
        for c in num_cols:
            mask &= _iqr_mask(out[c], mult)
        return out.loc[mask].reset_index(drop=True)

    if mode in ("winsorize_iqr", "cap_iqr", "iqr_winsorize"):
        for c in num_cols:
            s = pd.to_numeric(out[c], errors="coerce")
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            low = q1 - mult * iqr
            high = q3 + mult * iqr
            out[c] = s.clip(lower=low, upper=high)
        return out

    if mode in ("z_flag", "flag_z", "zscore_flag"):
        flags = pd.Series(False, index=out.index)
        for c in num_cols:
            s = pd.to_numeric(out[c], errors="coerce")
            m = s.mean()
            st = s.std(ddof=0)
            if st == 0 or pd.isna(st):
                continue
            z = (s - m).abs() / st
            flags |= z > z_thr
        out = out.copy()
        out["_cleaning_outlier_zscore"] = flags
        return out

    raise ValueError(f"Unsupported outlier mode: {mode}")


def _split_mapping_from(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip() != ""]
    s = str(raw).strip()
    if not s:
        return []
    return [p.strip() for p in s.split(",") if p.strip() != ""]


def _coerce_mapped_to(to_val: Any, example: Any) -> Any:
    if isinstance(to_val, (bool, int, float)) or to_val is None:
        return to_val
    if isinstance(to_val, str):
        low = to_val.strip().lower()
        if low in ("true", "false"):
            return low == "true"
        n = pd.to_numeric(to_val, errors="coerce")
        if not pd.isna(n):
            return int(n) if float(n).is_integer() else float(n)
    return to_val


def _step_value_mapping(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    mappings = (config or {}).get("mappings") or []
    out = df.copy()

    for m in mappings:
        if not isinstance(m, dict):
            continue
        col = m.get("column")
        from_vals = _split_mapping_from(m.get("from") if "from" in m else m.get("from_values"))
        to_val = m.get("to")
        if not from_vals:
            continue

        targets = [col] if col and col in out.columns else _string_like_columns(out)
        from_set = {f.lower() for f in from_vals}

        for c in targets:
            ex = out[c].dropna().iloc[0] if out[c].notna().any() else None
            to_coerced = _coerce_mapped_to(to_val, ex)
            s = out[c].astype("string")
            mask = s.str.strip().str.lower().isin(from_set)
            out.loc[mask, c] = to_coerced
    return out


def _rule_mask_invalid(df: pd.DataFrame, rule: dict) -> pd.Series:
    col = rule.get("column")
    r = str(rule.get("rule", "")).strip().lower()
    if not col or col not in df.columns:
        raise ValueError(f"Validation rule references unknown column: {col}")

    s = df[col]

    if r == "between":
        lo = rule.get("min")
        hi = rule.get("max")
        num = pd.to_numeric(s, errors="coerce")
        bad = num.isna()
        if lo is not None:
            bad |= num < float(lo)
        if hi is not None:
            bad |= num > float(hi)
        return bad

    if r == "contains":
        needle = str(rule.get("value", ""))
        str_s = s.astype("string").fillna("")
        if needle == "":
            return pd.Series(False, index=df.index)
        return ~str_s.str.contains(re.escape(needle), na=False)

    if r == "gt":
        if rule.get("value") is None:
            raise ValueError('Validation rule "gt" requires a numeric "value".')
        v = float(rule["value"])
        num = pd.to_numeric(s, errors="coerce")
        return ~(num > v) | num.isna()

    if r == "gte":
        if rule.get("value") is None:
            raise ValueError('Validation rule "gte" requires a numeric "value".')
        v = float(rule["value"])
        num = pd.to_numeric(s, errors="coerce")
        return ~(num >= v) | num.isna()

    raise ValueError(f"Unsupported validation rule: {r}")


def _step_validation(
    df: pd.DataFrame, config: dict
) -> Tuple[pd.DataFrame, dict]:
    cfg = config or {}
    action = str(cfg.get("invalid_action", "drop")).strip().lower()
    rules = cfg.get("rules") or []

    if not rules:
        return df, {}

    invalid = pd.Series(False, index=df.index)
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        invalid |= _rule_mask_invalid(df, rule)

    meta: dict = {"validation_invalid_count": int(invalid.sum())}

    if action == "drop":
        return df.loc[~invalid].reset_index(drop=True), meta

    if action == "flag":
        out = df.copy()
        out["_validation_invalid"] = invalid
        return out, meta

    if action in ("error_output", "error"):
        valid = df.loc[~invalid].reset_index(drop=True)
        invalid_df = df.loc[invalid].reset_index(drop=True)
        meta["validation_error_rows"] = len(invalid_df)
        if len(invalid_df):
            meta["validation_error_html_table"] = invalid_df.head(50).to_html(
                index=False
            )
        return valid, meta

    raise ValueError(f"Unsupported validation invalid_action: {action}")


def _run_pipeline(df: pd.DataFrame, pipeline: List[dict]) -> Tuple[pd.DataFrame, dict]:
    extra: dict = {}
    out = df.copy()

    for step in pipeline:
        if not isinstance(step, dict) or not step.get("enabled", False):
            continue
        name = step.get("step")
        cfg = step.get("config") or {}

        if name == "duplicates":
            out = _step_duplicates(out, cfg)
        elif name == "missing_values":
            out = _step_missing_values(out, cfg)
        elif name == "text_clean":
            out = _step_text_clean(out, cfg)
        elif name == "column_names":
            out = _step_column_names(out, cfg)
        elif name == "dtypes":
            out = _step_dtypes(out, cfg)
        elif name == "outliers":
            out = _step_outliers(out, cfg)
        elif name == "value_mapping":
            out = _step_value_mapping(out, cfg)
        elif name == "validation":
            out, vmeta = _step_validation(out, cfg)
            extra.update(vmeta)
        else:
            raise ValueError(f"Unknown cleaning pipeline step: {name}")

    return out, extra


def clean_dataframe(form_data: dict) -> dict:
    """
    Read parent's parquet, apply cleaning_pipeline steps in order, persist parquet for this node.

    form_data expects:
      - node_item_id
      - cleaning_pipeline: list of { step, enabled, config }
    """
    node_item_id = form_data.get("node_item_id")
    node_item = NodeItem.objects.get(id=node_item_id)

    if not node_item.parent:
        raise ValueError("No input data. Connect this node to a data source first.")

    parent_response = node_item.parent.response_data or {}
    parquet_file_id = parent_response.get("parquet_file_id")
    if parquet_file_id is None:
        raise ValueError("No input data. Run the parent node first.")

    pipeline = form_data.get("cleaning_pipeline")
    if pipeline is None:
        pipeline = []
    if not isinstance(pipeline, list):
        raise ValueError("cleaning_pipeline must be a list of step objects.")

    parquet_doc = Document.objects.get(id=parquet_file_id)
    with parquet_doc.file.open(mode="rb") as f:
        df = pd.read_parquet(f)

    df_out, extra = _run_pipeline(df, pipeline)
    out_doc = _persist_parquet(node_item, df_out)

    result = {
        "html_table": df_out.head().to_html(index=False),
        "stats": {
            "rows": len(df_out),
            "columns": len(df_out.columns),
            "column_names": list(df_out.columns),
        },
        "parquet_file_id": out_doc.id,
        "parquet_file_url": out_doc.file.url,
        "parquet_file_title": out_doc.title,
    }
    result.update(extra)
    return result


def cleaning(form_data: dict) -> dict:
    """Dispatcher entry (original_id: cleaning)."""
    try:
        return clean_dataframe(form_data)
    except Document.DoesNotExist:
        raise ValueError("Parquet document for input data does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {form_data.get('node_item_id')} does not exist.")
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"An error occurred: {e}") from e
