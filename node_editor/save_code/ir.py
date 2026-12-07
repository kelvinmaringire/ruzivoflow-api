"""
Export IR: workflow graph, parameters, execution order, incoming edges.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from node_editor.save_code.constants import SECRET_KEYS, SKIP_TYPES, normalize_type
from node_editor.save_code.form_utils import pick


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = str(k)
            if key in SECRET_KEYS or any(s in key.lower() for s in ("password", "secret", "token", "apikey")):
                out[key] = "${ENV:" + key + "}"
            else:
                out[key] = redact(v)
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def resolve_document_export_path(file_id: Any) -> Optional[str]:
    """
    Resolve an offline-friendly relative filename for reader nodes.

    Prefer the Document's title — the original, human-given filename the
    user uploaded (e.g. "orders.json") — over the physical storage path,
    which Django/Wagtail renames on a collision (e.g. "orders_i7milRD.json").
    That storage suffix is meaningless once the file is re-placed next to
    the exported .py/.ipynb, so it would only make the script harder to read
    and immediately need editing anyway.

    Wagtail's title field doesn't always keep the extension (a document
    titled just "orders" is common), so the stored file's extension is
    reattached when the title is missing one — pd.read_json()/read_csv()
    open by path, and an extensionless "orders" would 404 against a real
    "orders.json" sitting next to the script.
    """
    if file_id is None:
        return None
    try:
        from wagtail.documents.models import Document
        doc = Document.objects.get(id=int(file_id))
    except Exception:
        return None

    from pathlib import Path

    stored_name = ""
    try:
        stored_name = Path(getattr(doc.file, "name", "") or "").name
    except Exception:
        stored_name = ""
    stored_ext = Path(stored_name).suffix

    title = (getattr(doc, "title", None) or "").strip()
    if title:
        if stored_ext and not title.lower().endswith(stored_ext.lower()):
            title = f"{title}{stored_ext}"
        return title
    return stored_name or None


def incoming_map(edges: Sequence[dict]) -> Dict[str, List[str]]:
    incoming: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        source, target = e.get("source"), e.get("target")
        if source and target:
            incoming[target].append(source)
    return dict(incoming)


def html_id_by_node_pk(nodes: Sequence[dict]) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for n in nodes:
        try:
            mapping[int(n["node_id"])] = n["id"]
        except Exception:
            continue
    return mapping


def enrich_params_for_node(
    params: dict,
    *,
    node_type: str,
    node_id: str,
    incoming: List[str],
    html_by_pk: Dict[int, str],
    upstream_features: Optional[Sequence[str]] = None,
    upstream_ml_config: Optional[Dict[str, Any]] = None,
    upstream_ml_config_html_id: Optional[str] = None,
    valid_html_id: Optional[str] = None,
    eval_sources: Optional[tuple] = None,
    predict_sources: Optional[tuple] = None,
) -> dict:
    cleaned = dict(params)
    ntype = normalize_type(node_type)

    if ntype in {"read_csv", "read_excel", "read_json", "text_loader"}:
        # Always prefer Document basename for offline exports (overwrite container paths).
        path = resolve_document_export_path(cleaned.get("file_id"))
        if path:
            cleaned["filepath"] = path
        elif not pick(cleaned, "filepath", "path"):
            pass

    if ntype in {"merge", "fuzzy_join"}:
        left_pk = pick(cleaned, "left_node_item_id", "leftNodeItemId")
        right_pk = pick(cleaned, "right_node_item_id", "rightNodeItemId")
        left_html = html_by_pk.get(int(left_pk)) if left_pk is not None else None
        right_html = html_by_pk.get(int(right_pk)) if right_pk is not None else None
        if not left_html and len(incoming) >= 1:
            left_html = incoming[0]
        if not right_html and len(incoming) >= 2:
            right_html = incoming[1]
        if left_html:
            cleaned["_left_html_id"] = left_html
        if right_html:
            cleaned["_right_html_id"] = right_html
        extra_pks = pick(cleaned, "additional_node_item_ids", "additionalNodeItemIds", default=[]) or []
        extras = []
        if isinstance(extra_pks, list):
            for pk in extra_pks:
                try:
                    hid = html_by_pk.get(int(pk))
                except Exception:
                    hid = None
                if hid:
                    extras.append(hid)
        if not extras and len(incoming) > 2:
            extras = [i for i in incoming if i not in {left_html, right_html}]
        cleaned["_additional_html_ids"] = extras

    if ntype == "fuzzy_join":
        primary = cleaned.get("primary") if isinstance(cleaned.get("primary"), dict) else {}
        lookup = cleaned.get("lookup") if isinstance(cleaned.get("lookup"), dict) else {}
        for block, key in ((primary, "_left_html_id"), (lookup, "_right_html_id")):
            hid = block.get("source_html_id") or block.get("html_id")
            pk = block.get("node_item_id")
            if not hid and pk is not None:
                try:
                    hid = html_by_pk.get(int(pk))
                except Exception:
                    hid = None
            if hid:
                cleaned[key] = hid

    if ntype in {"predict", "feature_rank", "evaluation", "train"}:
        model_html = pick(cleaned, "model_source_html_id", "modelSourceHtmlId")
        if not model_html:
            model_pk = pick(cleaned, "model_node_item_id", "modelNodeItemId")
            if model_pk is not None:
                try:
                    model_html = html_by_pk.get(int(model_pk))
                except Exception:
                    model_html = None
        if model_html:
            cleaned["_model_html_id"] = model_html
        data_html = pick(cleaned, "data_source_html_id", "dataSourceHtmlId")
        if not data_html:
            data_pk = pick(cleaned, "data_node_item_id", "dataNodeItemId")
            if data_pk is not None:
                try:
                    data_html = html_by_pk.get(int(data_pk))
                except Exception:
                    data_html = None
        if data_html:
            cleaned["_data_html_id"] = data_html
        elif incoming:
            cleaned["_data_html_id"] = incoming[0]

    if ntype in {"preprocess", "train"}:
        # Both read target / task_type / selected_features from the nearest
        # ancestor ml_config. Record which node that was so the emitter can
        # reference the variable that node assigns — ml_config is
        # data-dependent (preprocess rewrites selected_features to the ENCODED
        # column names), so a live reference beats a frozen copy — and keep the
        # resolved value as a fallback for when that ancestor isn't part of
        # this export.
        if upstream_ml_config_html_id:
            cleaned["_ml_config_html_id"] = upstream_ml_config_html_id
        if upstream_ml_config:
            cleaned["_upstream_ml_config"] = upstream_ml_config

    if ntype == "predict" and predict_sources:
        model_html, data_html, prep_html = predict_sources
        # These override the generic model_/data_html_id block above: they come
        # from predict.py's own two-input resolution, which knows that the model
        # source is whichever connection isn't the data source.
        if model_html:
            cleaned["_model_html_id"] = model_html
        if data_html:
            cleaned["_data_html_id"] = data_html
        if prep_html:
            cleaned["_preprocessor_html_id"] = prep_html

    if ntype == "evaluation":
        prep_html, split_html = eval_sources or (None, None)
        if prep_html:
            cleaned["_preprocessor_html_id"] = prep_html
        if split_html:
            cleaned["_split_html_id"] = split_html

    if ntype == "train" and valid_html_id:
        # The node reaches its early-stopping holdout through the immediate
        # split_data parent's test parquet. In a script that frame is already a
        # variable, so record whose it is.
        cleaned["_valid_html_id"] = valid_html_id

    if ntype == "feature_select" and upstream_ml_config:
        # feature_select.py resolves an unset target (and an "auto" task type)
        # by walking parents for an ml_config. That walk needs live NodeItem
        # rows, so it's resolved once here; without it a node relying on an
        # upstream target would raise "target_column is required." in the
        # exported script even though the live node runs fine.
        target = upstream_ml_config.get("target_column")
        if target:
            cleaned["_upstream_target"] = str(target)
        task_type = upstream_ml_config.get("task_type")
        if task_type:
            cleaned["_upstream_task_type"] = str(task_type)

    if ntype == "clustering" and upstream_features:
        # clustering.py picks its feature columns by walking this node's
        # parents for an ml_config carrying selected_features (set by a
        # Preprocess / Feature-select node upstream). That walk needs live
        # NodeItem rows, so it's resolved once here and baked into the export;
        # without it the generated script would silently fall back to "every
        # numeric column" and cluster on a different feature set than the node.
        cleaned["_upstream_features"] = list(upstream_features)

    cleaned["_node_id"] = node_id
    cleaned["_incoming"] = list(incoming)
    return cleaned


def _predict_sources(node_item) -> tuple:
    """
    (model html_id, data html_id, preprocessor html_id) for a predict node.

    predict has two unordered inputs, so which is the model and which holds the
    inference rows is resolved with predict.py's own _resolve_upstream_node_ids
    rather than re-derived here. The preprocessor is found the way
    _resolve_preprocessor_file_id looks for it — a Preprocess node with a
    completed artifact, searching the model source's ancestry first, then this
    node's — but reports the node instead of the Document id.
    """
    from node_editor.models import NodeItem
    from node_editor.utils.machine_learning.predict import (
        _PREPROCESS_ORIGINAL_IDS,
        _node_original_id,
        _preprocessor_id_from_node_response,
        _resolve_upstream_node_ids,
    )

    form_data = node_item.formData if isinstance(node_item.formData, dict) else {}
    model_html = data_html = prep_html = None
    model_node = None
    try:
        model_pk, data_pk = _resolve_upstream_node_ids(form_data, node_item)
    except Exception:
        model_pk = data_pk = None
    for pk, attr in ((model_pk, "model"), (data_pk, "data")):
        if pk is None:
            continue
        node = NodeItem.objects.filter(id=int(pk)).first()
        if node is None:
            continue
        if attr == "model":
            model_html, model_node = node.html_id, node
        else:
            data_html = node.html_id

    search: list = []
    if model_node is not None:
        try:
            search = [model_node, *model_node.get_ancestors()]
        except Exception:
            search = [model_node]
    try:
        search += list(node_item.get_ancestors())
    except Exception:
        pass
    for node in search:
        if _node_original_id(node) not in {s.lower() for s in _PREPROCESS_ORIGINAL_IDS}:
            continue
        if _preprocessor_id_from_node_response(node.response_data or {}) is not None:
            prep_html = node.html_id
            break
    return model_html, data_html, prep_html


def _evaluation_sources(node_item) -> tuple:
    """
    (preprocessor html_id, split-data html_id) for an evaluation node.

    Mirrors which ancestors evaluation.py picks — _resolve_preprocessor_file_id
    walks for a Preprocess node that published a completed preprocessor, and
    _split_test_parquet_from_ancestors walks for a Split Data node whose
    split_config completed and that published a test parquet — but reports the
    nodes rather than their Document ids, so the emitter can reference the
    variables those steps assign. The row-count cross-checks
    _split_test_parquet_from_ancestors performs are runtime data validation and
    are deliberately not repeated at export time.
    """
    from node_editor.utils.machine_learning.evaluation import (
        _PREPROCESS_ORIGINAL_IDS,
        _preprocessor_id_from_node_response,
    )

    prep_html = None
    split_html = None
    try:
        ancestors = list(node_item.get_ancestors())
    except Exception:
        ancestors = []
    for node in ancestors:
        response = node.response_data or {}
        if prep_html is None and node.original_id in _PREPROCESS_ORIGINAL_IDS:
            if _preprocessor_id_from_node_response(response) is not None:
                prep_html = node.html_id
        if split_html is None and node.original_id == "split_data":
            split_cfg = response.get("split_config") or response.get("splitConfig") or {}
            test_id = response.get("test_parquet_file_id") or response.get("testParquetFileId")
            if split_cfg.get("status") == "complete" and test_id is not None:
                split_html = node.html_id
    return prep_html, split_html


def _upstream_ml_config_source(node_item) -> tuple:
    """
    (ml_config, html_id) of the nearest ancestor that published one.

    Same walk preprocess.py's and train.py's _find_upstream_ml_config do —
    nearest parent whose response_data carries an ml_config with a
    target_column — but it also reports WHICH node that was, so the emitter can
    reference the variable that node assigns in the generated script rather
    than a value frozen at export time. The camelCase alias is train.py's; both
    of this project's ml_config writers (feature_select, preprocess) use
    snake_case, so accepting it costs nothing.
    """
    node = getattr(node_item, "parent", None)
    while node is not None:
        response = node.response_data or {}
        ml_config = response.get("ml_config") or response.get("mlConfig")
        if isinstance(ml_config, dict) and ml_config.get("target_column"):
            return ml_config, node.html_id
        node = getattr(node, "parent", None)
    return None, None


def extract_parameters(workflow, graph: Dict[str, Any]) -> Dict[str, Any]:
    from node_editor.models import NodeItem

    incoming = incoming_map(graph.get("edges", []))
    html_by_pk = html_id_by_node_pk(graph.get("nodes", []))
    params: Dict[str, Any] = {}
    for n in NodeItem.objects.filter(workflow=workflow):
        form_data = n.formData if isinstance(n.formData, dict) else {}
        ntype = normalize_type(n.original_id)
        skip_keys = {"input_data", "node_item_id", "nodeItemId"}
        if ntype not in {"get_api", "rest_api"}:
            skip_keys.add("response")
        # formData is already JSON-serializable (JSONField).
        cleaned = {k: v for k, v in form_data.items() if k not in skip_keys}
        upstream_features = None
        upstream_ml_config = None
        upstream_ml_config_html_id = None
        valid_html_id = None
        eval_sources = None
        predict_sources = None
        if ntype == "evaluation":
            eval_sources = _evaluation_sources(n)
        if ntype == "predict":
            predict_sources = _predict_sources(n)
        if ntype in {"preprocess", "train"}:
            upstream_ml_config, upstream_ml_config_html_id = _upstream_ml_config_source(n)
        if ntype == "train":
            # Use train.py's own predicate so the export gets a holdout exactly
            # when the node would: an immediate split_data parent whose
            # split_config completed and published a test parquet.
            from node_editor.utils.machine_learning.train import (
                _resolve_validation_parquet_id,
            )
            if _resolve_validation_parquet_id(n) is not None and n.parent:
                valid_html_id = n.parent.html_id
        if ntype == "clustering":
            from node_editor.utils.machine_learning.clustering import (
                _find_upstream_ml_config,
            )
            upstream_features = _find_upstream_ml_config(n).get("selected_features")
        elif ntype == "feature_select":
            # feature_select's own walk looks for an ancestor ml_config with a
            # target_column — use its function, not clustering's, so the
            # resolution matches what that node would do.
            from node_editor.utils.machine_learning.feature_select import (
                _find_upstream_ml_config as _fs_find_upstream_ml_config,
            )
            upstream_ml_config = _fs_find_upstream_ml_config(n)
        cleaned = enrich_params_for_node(
            cleaned,
            node_type=n.original_id,
            node_id=n.html_id,
            incoming=incoming.get(n.html_id, []),
            html_by_pk=html_by_pk,
            upstream_features=upstream_features,
            upstream_ml_config=upstream_ml_config,
            upstream_ml_config_html_id=upstream_ml_config_html_id,
            valid_html_id=valid_html_id,
            eval_sources=eval_sources,
            predict_sources=predict_sources,
        )
        params[n.html_id] = redact(cleaned)
    return params


def build_export_ir(workflow, *, exclude_save_code: bool = True) -> Dict[str, Any]:
    from node_editor.run_workflow import build_graph_payload, topological_order

    graph = build_graph_payload(workflow)
    skip_ids: set[str] = set()
    if exclude_save_code:
        skip_ids = {
            n["id"] for n in graph.get("nodes", [])
            if normalize_type(n.get("type", "")) in SKIP_TYPES
        }
        graph = {
            "nodes": [n for n in graph.get("nodes", []) if n["id"] not in skip_ids],
            "edges": [
                e for e in graph.get("edges", [])
                if e.get("source") not in skip_ids and e.get("target") not in skip_ids
            ],
        }

    order = [
        nid for nid in topological_order(graph)
        if nid not in skip_ids
    ]
    parameters = {
        nid: params
        for nid, params in extract_parameters(workflow, graph).items()
        if nid not in skip_ids
    }
    incoming = {
        nid: parents
        for nid, parents in incoming_map(graph.get("edges", [])).items()
        if nid not in skip_ids
    }

    return {
        "workflow_id": workflow.id,
        "workflow_name": workflow.name,
        "graph": graph,
        "order": order,
        "parameters": parameters,
        "incoming": incoming,
    }
