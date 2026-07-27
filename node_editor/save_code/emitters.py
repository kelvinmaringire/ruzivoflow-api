"""
Per-node emitters that produce plain, readable Python (not a mini runtime).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from node_editor.save_code.constants import SKIP_TYPES, normalize_type
from node_editor.save_code.form_utils import pick
from node_editor.utils.data.filter import parse_filter_conditions
from node_editor.utils.data.read_sql import _parse_host


def _py(value: Any) -> str:
    """Emit a Python literal; strings use double quotes for readable exports."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return repr(value)


def _safe_name(node_id: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_]+", "_", str(node_id)).strip("_")
    if not name or name[0].isdigit():
        name = f"n_{name}"
    return name


def _filepath(params: dict, *, default: str = "data.json") -> str:
    path = pick(params, "filepath", "path", "file_path", "filePath", default=default)
    return str(path or default)


def _pairs_to_dict(pairs: Any) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not isinstance(pairs, list):
        return result
    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        key = str(pair.get("key") or "").strip()
        value = pair.get("value")
        if key and value is not None and str(value) != "":
            result[key] = str(value)
    return result


def _apply_auth_for_export(auth: Any, headers: Dict[str, str], query_params: Dict[str, str]) -> List[str]:
    """
    Mirror rest_api._apply_auth for the export, using whatever auth config
    survived redact() (secret leaf values become "${ENV:key}" placeholders,
    same convention as the read_sql password field). Returns extra comment
    lines when the config couldn't be reconstructed (e.g. an apikey object
    collapsed to a single placeholder string because its field name matched
    SECRET_KEYS wholesale).
    """
    if not isinstance(auth, dict):
        return []
    auth_type = auth.get("type") or "none"
    notes: List[str] = []

    if auth_type in ("bearer", "oauth"):
        token = (
            auth.get("bearerToken") or auth.get("bearer_token")
            or auth.get("oauthToken") or auth.get("oauth_token") or ""
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
    elif auth_type == "basic":
        username = auth.get("username") or ""
        password = auth.get("password") or ""
        token = auth.get("bearerToken") or auth.get("bearer_token") or ""
        if token:
            headers["Authorization"] = f"JWT {token}"
        elif username and password:
            notes.append("# Basic auth: fill in username/password below, then uncomment.")
            notes.append(f"# import base64")
            notes.append(
                f"# headers['Authorization'] = 'Basic ' + base64.b64encode(f'{{username}}:{{password}}'.encode()).decode()"
            )
    elif auth_type == "apikey":
        api_key = auth.get("apiKey") or auth.get("api_key")
        if isinstance(api_key, dict):
            key_name = api_key.get("key") or ""
            key_value = api_key.get("value") or ""
            location = api_key.get("location") or "header"
            if key_name and key_value:
                if location == "query":
                    query_params[key_name] = key_value
                else:
                    headers[key_name] = key_value
        else:
            notes.append(
                "# API key auth was configured but its details were redacted for export -- "
                "set the header (or query param) manually, e.g. headers['X-API-Key'] = '<your-key>'"
            )
    return notes


def _http_request_lines(params: dict, *, force_method: Optional[str] = None) -> List[str]:
    url = pick(params, "url", default="")
    method = force_method or str(pick(params, "method", default="GET") or "GET").upper()
    headers = _pairs_to_dict(pick(params, "headers", default=[]))
    query_params = _pairs_to_dict(pick(params, "queryParams", "query_params", default=[]))
    auth_notes = _apply_auth_for_export(pick(params, "auth", default={}), headers, query_params)

    lines = [
        f"url = {_py(url)}",
        f"headers = {_py(headers)}",
        f"params = {_py(query_params)}",
    ]
    lines.extend(auth_notes)
    lines += [
        f"response = requests.request({_py(method)}, url, headers=headers, params=params, timeout=30)",
        "response.raise_for_status()",
        "data = response.json()",
        "df = pd.json_normalize(data) if isinstance(data, (list, dict)) else pd.DataFrame({'value': [data]})",
    ]
    return lines


def emit_step(
    node: dict,
    *,
    params: Optional[dict] = None,
    incoming: Optional[List[str]] = None,
) -> List[str]:
    """Emit readable lines for one step."""
    params = params or {}
    incoming = incoming or []
    ntype = normalize_type(node.get("type", ""))
    label = node.get("name") or node.get("id") or ntype
    lines: List[str] = [f"# {label}"]

    if ntype == "read_csv":
        path = _filepath(params, default="data.csv")
        lines += [
            f"filepath = {_py(path)}",
            "df = pd.read_csv(filepath)",
        ]
    elif ntype == "read_excel":
        path = _filepath(params, default="data.xlsx")
        requested_sheet = pick(params, "sheet_name", default=None)
        lines += [f"filepath = {_py(path)}", "excel_file = pd.ExcelFile(filepath)"]
        # read_excel.py falls back to the first sheet when the configured
        # sheet_name isn't present in the file — mirror that instead of
        # letting pandas default (which silently reads the first sheet only
        # when sheet_name is left unset, not when it's set but wrong).
        if requested_sheet:
            lines.append(
                f"sheet_name = {_py(requested_sheet)} if {_py(requested_sheet)} in excel_file.sheet_names else excel_file.sheet_names[0]"
            )
        else:
            lines.append("sheet_name = excel_file.sheet_names[0]")
        lines += [
            "df = pd.read_excel(excel_file, sheet_name=sheet_name)",
            "df = df.astype(str)  # read_excel node casts every column to string",
        ]
    elif ntype == "read_json":
        path = _filepath(params, default="data.json")
        # read_json.py builds the DataFrame from json.load(...) directly, not
        # pd.read_json() — the latter auto-converts date-like columns and
        # numeric-looking strings, which can silently change dtypes/values
        # compared to what the real node produced.
        lines += [
            f"filepath = {_py(path)}",
            "with open(filepath) as f:",
            "    json_data = json.load(f)",
            "df = pd.DataFrame(json_data)",
        ]
    elif ntype == "read_sql":
        db_type = pick(params, "db_type", default="postgresql")
        drivername = {"postgresql": "postgresql+psycopg2", "mysql": "mysql+pymysql"}.get(
            db_type, "postgresql+psycopg2"
        )
        default_port = {"postgresql": 5432, "mysql": 3306}.get(db_type, 5432)
        # The Host field may hold a bare host, "host:port", or a full URL
        # (e.g. "https://ruzivoflow.com/") — mirror _build_engine's parsing
        # so the emitted code connects the same way the live workflow does.
        # (No loopback rewrite here: that only applies to the server's own
        # Docker network, not to the user's machine running this script.)
        raw_host = pick(params, "host", default="localhost")
        host, embedded_port = _parse_host(raw_host)
        host = host or "localhost"
        port = embedded_port or pick(params, "port", default=default_port)
        database = pick(params, "database", default="")
        username = pick(params, "username", default="")
        query = pick(params, "query", default="")
        table = pick(params, "table", default="")
        # password is already redacted to "${ENV:password}" by ir.py's redact()
        # before params reach this emitter, same as every other secret-like field.
        password = pick(params, "password", default="")
        lines += [
            f"host = {_py(host)}",
            f"port = {_py(port)}",
            f"database = {_py(database)}",
            f"username = {_py(username)}",
            f"password = {_py(password)}  # fill in your password",
            "engine = create_engine(",
            "    URL.create(",
            f"        drivername={_py(drivername)},",
            "        username=username,",
            "        password=password,",
            "        host=host,",
            "        port=port,",
            "        database=database,",
            "    )",
            ")",
        ]
        if query:
            lines.append(f"df = pd.read_sql({_py(query)}, con=engine)")
        else:
            lines.append(f"df = pd.read_sql_table({_py(table or 'table_name')}, con=engine)")
    elif ntype == "get_api":
        # get_api is GET-only (see get_api._build_get_request_kwargs) — replay
        # the live request instead of dumping the last cached response, so
        # the exported script re-fetches fresh data every time it's run.
        lines += _http_request_lines(params, force_method="GET")
    elif ntype == "filter":
        # Mirrors filter.py's apply_filter_pipeline exactly (see the embedded
        # helper block) instead of a hand-rolled df.loc[...] expression, which
        # missed the real node's dtype-aware equals/compare and its greater
        # gte/lte-only operator set (no strict > / <).
        conditions = parse_filter_conditions(params)
        if conditions:
            lines.append(f"filter_conditions = {_py(conditions)}")
            lines.append("df = apply_filter_pipeline(df, filter_conditions)")
        else:
            lines.append("# No filter conditions configured — df unchanged")
    elif ntype == "cleaning":
        # _run_pipeline (embedded helper block) is the exact function cleaning.py
        # runs — duplicates/missing-values/text-clean/column-names/outliers/
        # value-mapping/validation steps, in the configured order.
        pipeline = pick(params, "cleaning_pipeline", "cleaningPipeline", default=[]) or []
        if not isinstance(pipeline, list):
            pipeline = []
        if pipeline:
            lines.append(f"cleaning_pipeline = {_py(pipeline)}")
            lines.append("df, _cleaning_extra = _run_pipeline(df, cleaning_pipeline)")
        else:
            lines.append("# No cleaning_pipeline configured — df unchanged")
    elif ntype == "aggregation":
        # run_aggregation (embedded helper block) mirrors aggregate_dataframe:
        # custom_expressions, then pivot or groupby (with correct op-name
        # canonicalization and time bucketing), then post-processing
        # (filter/sort/limit) — the prior emitter only handled a bare groupby.
        agg_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines.append(f"aggregation_params = {_py(agg_params)}")
        lines.append("df = run_aggregation(df, aggregation_params)")
    elif ntype == "flatten":
        cols = pick(params, "nested_columns", "nestedColumns", default=[]) or []
        if isinstance(cols, str):
            cols = [c.strip() for c in cols.split(",") if c.strip()]
        if cols:
            # explode() alone only spreads the list into rows and leaves each
            # element as a single dict-valued cell — mirror flatten.py's
            # flatten_dataframe(), which also spreads each dict's keys into
            # their own columns merged with the parent row.
            lines.append(f"for col in {_py(list(cols))}:")
            lines.append("    if col in df.columns:")
            lines.append("        df = df.explode(col, ignore_index=True)")
            lines.append("        expanded = pd.json_normalize(df.pop(col).apply(lambda v: v if isinstance(v, dict) else {}))")
            lines.append("        df = pd.concat([df.reset_index(drop=True), expanded.reset_index(drop=True)], axis=1)")
        else:
            lines.append("# No nested_columns configured — df unchanged")
    elif ntype == "inspect":
        lines += [
            "print('shape:', df.shape)",
            "print(df.dtypes)",
            "print(df.head())",
        ]
    elif ntype == "schema_editor":
        # execute_schema_editor (embedded helper block) is the exact real
        # function — rename/drop/duplicate/cast/reorder/sort/rank/calculate —
        # applied in EXECUTION_ORDER, not the previous no-op placeholder.
        schema_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines.append(f"schema_form_data = {_py(schema_params)}")
        lines.append("df = execute_schema_editor(df, schema_form_data)")
    elif ntype == "merge":
        # merge_pair (embedded helper block) is merge.py's exact join
        # function: honors conflict_resolution (suffix/drop_left/drop_right/
        # manual renames), explicit suffixes, and keep_all_columns/
        # output_columns — the prior emitter only ever did a bare pd.merge
        # with how + join_keys, silently dropping every other setting.
        left_id = pick(params, "_left_html_id") or (incoming[0] if incoming else None)
        right_id = pick(params, "_right_html_id") or (incoming[1] if len(incoming) > 1 else None)
        left_var = f"df_{_safe_name(left_id)}" if left_id else "df_left"
        right_var = f"df_{_safe_name(right_id)}" if right_id else "df_right"
        merge_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        extra_ids = pick(params, "additional_node_item_ids", "additionalNodeItemIds", default=[]) or []
        lines.append(f"# Merge uses upstream frames ({left_var}, {right_var})")
        if extra_ids or pick(params, "_additional_html_ids", default=[]):
            lines.append(
                "# NOTE: this merge has additional inputs beyond the first pair "
                "(multi-input merge_steps); the export only reproduces the left+right join."
            )
        lines.append(f"merge_params = {_py(merge_params)}")
        lines.append(f"df = merge_pair({left_var}, {right_var}, merge_params)")
    elif ntype == "fuzzy_join":
        # run_fuzzy_join (embedded helper block) reproduces the real
        # preprocessing/blocking/RapidFuzz-scoring/conflict-resolution
        # pipeline for the default "enriched" output mode — the prior
        # emitter didn't perform any matching at all.
        primary_id = pick(params, "_left_html_id") or (incoming[0] if incoming else None)
        lookup_id = pick(params, "_right_html_id") or (incoming[1] if len(incoming) > 1 else None)
        primary_var = f"df_{_safe_name(primary_id)}" if primary_id else "df_primary"
        lookup_var = f"df_{_safe_name(lookup_id)}" if lookup_id else "df_lookup"
        fuzzy_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines += [
            f"# Fuzzy join uses upstream frames ({primary_var}, {lookup_var})",
            "# NOTE: only the default 'enriched' output mode is reproduced here,",
            "# not the 'match_table' debug mode.",
            f"fuzzy_join_params = {_py(fuzzy_params)}",
            f"df = run_fuzzy_join({primary_var}, {lookup_var}, fuzzy_join_params)",
        ]
    elif ntype == "save_file":
        fmt = str(pick(params, "format", default="") or "").lower().strip()
        if fmt not in {"json", "csv", "excel"}:
            # save_file.py raises rather than silently defaulting to csv.
            lines.append(
                f"raise ValueError({_py(f'Invalid format {fmt!r}. Choose json, csv, or excel.')})"
            )
        else:
            stem = pick(params, "file_name", "filename", "filepath", default="workflow_output") or "workflow_output"
            stem = str(stem)
            for ext in (".csv", ".json", ".xlsx", ".xls"):
                if stem.lower().endswith(ext):
                    stem = stem[: -len(ext)]
                    break
            if fmt == "excel":
                lines.append(f"df.to_excel({_py(stem + '.xlsx')}, index=False)")
            elif fmt == "json":
                lines.append(f"df.to_json({_py(stem + '.json')}, orient='records')")
            else:
                lines.append(f"df.to_csv({_py(stem + '.csv')}, index=False)")
    elif ntype == "python_code":
        user_code = pick(params, "code", default="") or ""
        lines.append("input_df = df")
        if str(user_code).strip():
            lines.append("# --- user code ---")
            lines.extend(str(user_code).splitlines())
            lines.append("# --- end user code ---")
            lines.append("df = output_df if 'output_df' in dir() else input_df")
        else:
            lines.append("# No user code configured")
    elif ntype == "rest_api":
        lines += _http_request_lines(params)
    elif ntype == "condition_router":
        # resolve_column_value + evaluate_condition (embedded helper block)
        # are the exact functions condition_router.py uses to compute its
        # true/false route. A flat, linear script export can't skip either
        # branch's downstream code the way the live workflow runner does, so
        # this only reports which branch would have been taken; both
        # branches' node code below still runs unconditionally.
        column = pick(params, "column", "filter_column", "filterColumn")
        aggregate = pick(params, "aggregate", "agg", default="first")
        operator = pick(params, "operator", "filter_operator", "filterOperator", default=">=")
        threshold = pick(
            params, "threshold", "value", "filter_value", "filterValue", "right_value", "rightValue"
        )
        router_form_data = {"column": column, "aggregate": aggregate}
        lines += [
            "# NOTE: branching can't be reproduced in a linear script export —",
            "# both downstream paths run unconditionally below; this only reports",
            "# which branch the live workflow would take.",
            f"_router_form_data = {_py(router_form_data)}",
            "_router_value, _router_source = resolve_column_value(_router_form_data, df=df)",
            f"_router_condition_met = evaluate_condition(_router_value, {_py(operator)}, {_py(threshold)})",
            "print('condition_router ->', 'true' if _router_condition_met else 'false', "
            "'branch (value =', _router_value, ')')",
        ]
    elif ntype in {
        "bar_chart", "line_chart", "scatter_plot", "pie_chart",
        "heatmap", "time_series", "box_plot", "treemap",
    }:
        # Chart nodes don't transform df — they only render a figure — so the
        # main fidelity gap versus the live node is visual: theme, dropna,
        # and chart-specific styling knobs the previous export ignored.
        valid_themes = {
            "plotly_dark", "plotly", "plotly_white", "simple_white",
            "ggplot2", "seaborn", "presentation", "none",
        }
        theme = pick(params, "theme", "plotly_theme", "plotlyTheme", default="plotly_dark")
        if not isinstance(theme, str) or theme not in valid_themes:
            theme = "plotly_dark"
        layout_common = (
            "autosize=True, paper_bgcolor='rgba(0,0,0,0)', "
            "plot_bgcolor='rgba(0,0,0,0)'"
        )

        def _apply_layout(title_literal: str) -> List[str]:
            kwargs = f"title={title_literal}, {layout_common}"
            if theme == "none":
                return [f"fig.update_layout({kwargs})"]
            return [f"fig.update_layout(template={_py(theme)}, {kwargs})"]

        if ntype == "bar_chart":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            lines += [
                "import plotly.express as px",
                f"plot_df = df[[{_py(x)}, {_py(y)}]].dropna()",
                f"fig = px.bar(plot_df, x={_py(x)}, y={_py(y)})",
            ]
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append("fig.show()")
        elif ntype == "line_chart":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            mode = pick(params, "mode", "line_mode", "lineMode", default="lines") or "lines"
            line_shape = pick(params, "line_shape", "lineShape", default="linear") or "linear"
            line_dash = pick(params, "line_dash", "lineDash", default="solid") or "solid"
            connect_gaps = bool(pick(params, "connect_gaps", "connectGaps", default=False))
            lines += [
                "import plotly.express as px",
                f"plot_df = df[[{_py(x)}, {_py(y)}]].loc[df[{_py(x)}].notna()].copy()",
                f"plot_df = plot_df.sort_values(by={_py(x)}, kind='mergesort')",
                f"fig = px.line(plot_df, x={_py(x)}, y={_py(y)})",
                f"fig.update_traces(mode={_py(mode)}, line_shape={_py(line_shape)}, "
                f"connectgaps={_py(connect_gaps)}, line={{'dash': {_py(line_dash)}}})",
            ]
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append("fig.show()")
        elif ntype == "scatter_plot":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            color_col = pick(params, "color_column", "colorColumn")
            group_col = pick(params, "group_column", "groupColumn")
            text_col = pick(params, "text_column", "textColumn")
            marker_size = pick(params, "marker_size", "markerSize", default=12) or 12
            mode = pick(params, "mode", "scatter_mode", "scatterMode", default="markers") or "markers"
            cols = [x, y] + [c for c in (color_col, text_col, group_col) if c]
            lines.append("import plotly.express as px")
            lines.append(f"plot_df = df[{_py(cols)}].dropna(subset=[{_py(x)}, {_py(y)}])")
            kwargs = f"x={_py(x)}, y={_py(y)}"
            if group_col:
                kwargs += f", color={_py(group_col)}"
            elif color_col:
                kwargs += f", color={_py(color_col)}"
            if text_col:
                kwargs += f", text={_py(text_col)}"
            lines.append(f"fig = px.scatter(plot_df, {kwargs})")
            lines.append(f"fig.update_traces(mode={_py(mode)}, marker={{'size': {_py(marker_size)}}})")
            lines += _apply_layout(_py(f"{y} × {x}"))
            lines.append("fig.show()")
        elif ntype == "pie_chart":
            labels_col = pick(
                params, "labels_column", "labelsColumn", "x_column", "xColumn", default=None
            )
            values_col = pick(
                params, "values_column", "valuesColumn", "y_column", "yColumn", default=None
            )
            hole = pick(params, "hole", "donut_hole", "donutHole", default=0) or 0
            textinfo = pick(params, "textinfo", "text_info", "textInfo", default="label+percent")
            lines += [
                "import plotly.express as px",
                f"plot_df = df[[{_py(labels_col)}, {_py(values_col)}]].dropna()",
                f"plot_df[{_py(values_col)}] = pd.to_numeric(plot_df[{_py(values_col)}], errors='coerce')",
                f"plot_df = plot_df.loc[plot_df[{_py(values_col)}].notna()]",
                f"fig = px.pie(plot_df, names={_py(labels_col)}, values={_py(values_col)}, "
                f"title={_py(f'{values_col} by {labels_col}')})",
                f"fig.update_traces(hole={_py(float(hole))}, textinfo={_py(textinfo)})",
            ]
            if theme != "none":
                lines.append(f"fig.update_layout(template={_py(theme)}, {layout_common})")
            else:
                lines.append(f"fig.update_layout({layout_common})")
            lines.append("fig.show()")
        elif ntype == "heatmap":
            x = pick(params, "x_column", "xColumn")
            y = pick(params, "y_column", "yColumn")
            z = pick(params, "z_column", "zColumn", "values_column", "valuesColumn")
            colorscale = pick(params, "colorscale", "color_scale", "colorScale", default="Viridis") or "Viridis"
            aggfunc = pick(params, "aggfunc", "agg_func", "aggFunc", "aggregation", default="mean") or "mean"
            lines += [
                "import plotly.graph_objects as go",
                f"work = df[[{_py(x)}, {_py(y)}, {_py(z)}]].dropna(subset=[{_py(x)}, {_py(y)}])",
                f"work[{_py(z)}] = pd.to_numeric(work[{_py(z)}], errors='coerce')",
                f"pivot = pd.pivot_table(work, index={_py(y)}, columns={_py(x)}, values={_py(z)}, "
                f"aggfunc={_py(aggfunc)}, dropna=False)",
                "fig = go.Figure(data=go.Heatmap("
                "z=pivot.to_numpy(dtype=float), "
                "x=[str(c) for c in pivot.columns.tolist()], "
                "y=[str(i) for i in pivot.index.tolist()], "
                f"colorscale={_py(colorscale)}))",
            ]
            lines += _apply_layout(_py(f"{z} by {y} × {x}"))
            lines.append("fig.update_xaxes(side='top')")
            lines.append("fig.show()")
        elif ntype == "time_series":
            date_col = pick(params, "date_column", "dateColumn", "x_column", "xColumn")
            y_cols = pick(params, "y_columns", "yColumns")
            if not y_cols:
                single = pick(params, "y_column", "yColumn")
                y_cols = [single] if single else []
            if isinstance(y_cols, str):
                y_cols = [c.strip() for c in y_cols.split(",") if c.strip()]
            mode = pick(params, "mode", "line_mode", "lineMode", default="lines") or "lines"
            connect_gaps = bool(pick(params, "connect_gaps", "connectGaps", default=False))
            line_y = y_cols[0] if len(y_cols) == 1 else list(y_cols)
            lines += [
                "import plotly.express as px",
                f"plot_df = df[[{_py(date_col)}, *{_py(list(y_cols))}]].copy()",
                f"plot_df[{_py(date_col)}] = pd.to_datetime(plot_df[{_py(date_col)}], errors='coerce')",
                f"plot_df = plot_df.loc[plot_df[{_py(date_col)}].notna()].sort_values(by={_py(date_col)}, kind='mergesort')",
                f"fig = px.line(plot_df, x={_py(date_col)}, y={_py(line_y)})",
                f"fig.update_traces(mode={_py(mode)}, connectgaps={_py(connect_gaps)})",
            ]
            title = f"{y_cols[0]} over {date_col}" if len(y_cols) == 1 else f"{len(y_cols)} series over {date_col}"
            lines += _apply_layout(_py(title))
            lines.append("fig.show()")
        elif ntype == "box_plot":
            y_cols = pick(params, "y_columns", "yColumns", "values_columns", "valuesColumns")
            if not y_cols:
                single = pick(params, "y_column", "yColumn", "values_column", "valuesColumn")
                y_cols = [single] if single else []
            if isinstance(y_cols, str):
                y_cols = [c.strip() for c in y_cols.split(",") if c.strip()]
            category_col = pick(params, "x_column", "xColumn", "category_column", "categoryColumn")
            group_col = pick(params, "group_column", "groupColumn")
            id_cols = [c for c in (category_col, group_col) if c]
            lines.append("import plotly.express as px")
            lines.append(f"plot_df = df[[*{_py(id_cols)}, *{_py(list(y_cols))}]].copy()")
            if len(y_cols) == 1:
                if category_col and group_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py(y_cols[0])}, color={_py(group_col)}"
                elif category_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py(y_cols[0])}"
                elif group_col:
                    box_kwargs = f"x={_py(group_col)}, y={_py(y_cols[0])}"
                else:
                    box_kwargs = f"y={_py(y_cols[0])}"
                lines.append(f"fig = px.box(plot_df, {box_kwargs})")
            else:
                lines.append(
                    f"melted = plot_df.melt(id_vars={_py(id_cols)}, value_vars={_py(list(y_cols))}, "
                    "var_name='_series', value_name='_value')"
                )
                if category_col and group_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py('_value')}, color={_py(group_col)}, facet_col={_py('_series')}"
                elif category_col:
                    box_kwargs = f"x={_py(category_col)}, y={_py('_value')}, color={_py('_series')}"
                elif group_col:
                    box_kwargs = f"x={_py('_series')}, y={_py('_value')}, color={_py(group_col)}"
                else:
                    box_kwargs = f"x={_py('_series')}, y={_py('_value')}"
                lines.append(f"fig = px.box(melted, {box_kwargs})")
            series_label = y_cols[0] if len(y_cols) == 1 else f"{len(y_cols)} series"
            title = f"Distribution of {series_label}"
            lines += _apply_layout(_py(title))
            lines.append("fig.show()")
        else:  # treemap
            labels_col = pick(params, "labels_column", "labelsColumn")
            parents_col = pick(params, "parents_column", "parentsColumn")
            values_col = pick(params, "values_column", "valuesColumn")
            textinfo = pick(params, "textinfo", "text_info", "textInfo", default="label+value")
            lines.append("import plotly.graph_objects as go")
            lines.append(f"plot_df = df.copy()")
            treemap_kwargs = (
                f"labels=plot_df[{_py(labels_col)}].astype(str).tolist(), "
                f"parents=plot_df[{_py(parents_col)}].astype(str).tolist(), "
                f"textinfo={_py(textinfo)}"
            )
            if values_col:
                treemap_kwargs += f", values=pd.to_numeric(plot_df[{_py(values_col)}], errors='coerce').tolist()"
            lines.append(f"fig = go.Figure(go.Treemap({treemap_kwargs}))")
            title = f"{labels_col} → {parents_col} · {values_col}" if values_col else f"{labels_col} → {parents_col}"
            lines += _apply_layout(_py(title))
            lines.append("fig.show()")
    elif ntype == "feature_select":
        target = pick(params, "target_column", "targetColumn")
        features = pick(params, "feature_columns", "featureColumns", default=[]) or []
        lines += [
            f"target_column = {_py(target)}",
            f"feature_columns = {_py(list(features) if not isinstance(features, str) else features)}",
            "df = df.copy()  # schema only — no row transform",
        ]
    elif ntype == "split_data":
        # run_split_data (embedded helper block) mirrors execute_split_data:
        # accepts test_size as a fraction, percent, or integer sample count,
        # supports train_size as an alternative, and applies stratification —
        # the prior emitter only handled a bare fraction/percent test_size.
        split_params = {k: v for k, v in params.items() if not str(k).startswith("_")}
        lines += [
            f"split_form_data = {_py(split_params)}",
            "train_df, test_df = run_split_data(df, split_form_data)",
            "df = train_df",
        ]
    elif ntype in {"preprocess", "train", "predict", "evaluation", "feature_rank", "clustering"}:
        lines += [
            f"# {ntype}: exported as a placeholder — refine using your local sklearn/lightgbm setup",
            "df = df.copy()",
        ]
    elif ntype in SKIP_TYPES:
        return []
    else:
        lines.append(f"# Unsupported node type in readable export: {ntype}")
        lines.append("df = df.copy()")

    return lines


def emit_plan(ir: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Walk execution order once; shared by .py and notebook builders."""
    graph = ir["graph"]
    incoming = ir["incoming"]
    parameters = ir.get("parameters") or {}
    node_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    plan: List[Dict[str, Any]] = []
    for nid in ir["order"]:
        node = node_by_id.get(nid)
        if not node:
            continue
        ntype = normalize_type(node.get("type", ""))
        if ntype in SKIP_TYPES:
            continue
        lines = emit_step(
            node,
            params=parameters.get(nid, {}),
            incoming=incoming.get(nid, []),
        )
        if not lines:
            continue
        plan.append({
            "id": nid,
            "type": ntype,
            "name": node.get("name") or nid,
            "lines": lines,
        })
    return plan
