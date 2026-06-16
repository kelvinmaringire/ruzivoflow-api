"""
Rest API node — build response_data from saved HTTP snapshots or optional server-side replay.

Mirrors RestAPI.vue request assembly (auth, headers, query, body) and Get API output contract.
"""

import base64
import json
import time
from typing import Any
from urllib.parse import urlencode, urlparse

import pandas as pd
import requests

from node_editor.models import NodeItem
from node_editor.utils.data.api import _persist_parquet, _response_data_to_dataframe
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

REQUEST_TIMEOUT_MS = 30_000
METHODS_WITH_OPTIONAL_BODY = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})
VALID_METHODS = frozenset({'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'})


def _normalize_method(method: str | None) -> str:
    if not method or method == 'GET' or method not in VALID_METHODS:
        return 'POST'
    return method.upper()


def _validate_url(url: str) -> str:
    url = (url or '').strip()
    if not url:
        raise ValueError('URL is required.')
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https'):
        raise ValueError('URL must use http or https.')
    if not parsed.netloc:
        raise ValueError('URL must include a valid host.')
    return url


def _header_key_lower(key: str) -> str:
    return (key or '').strip().lower()


def _pairs_to_dict(pairs: list[dict] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for pair in pairs or []:
        key = (pair.get('key') or '').strip()
        value = pair.get('value')
        if key and value is not None and str(value) != '':
            result[key] = str(value)
    return result


def _set_header_if_absent(headers: dict[str, str], key: str, value: str) -> None:
    if any(_header_key_lower(h) == _header_key_lower(key) for h in headers):
        return
    headers[key] = value


def _has_body_content(form_data: dict) -> bool:
    body = form_data.get('body') or {}
    body_type = body.get('type') or 'json'

    if body_type == 'json':
        return bool((body.get('content') or '').strip())
    if body_type == 'raw':
        return bool((body.get('content') or '').strip())
    if body_type == 'urlencoded':
        fields = form_data.get('urlEncodedFields') or form_data.get('url_encoded_fields') or []
        return any(f.get('key') and f.get('value') for f in fields)
    if body_type == 'form-data':
        fields = form_data.get('formDataFields') or form_data.get('form_data_fields') or []
        for field in fields:
            if not field.get('key'):
                continue
            if field.get('isFile'):
                continue
            if (field.get('value') or '').strip():
                return True
    return False


def _should_attach_body(form_data: dict) -> bool:
    method = _normalize_method(form_data.get('method'))
    if method not in METHODS_WITH_OPTIONAL_BODY:
        return False
    has_content = _has_body_content(form_data)
    if method == 'DELETE':
        return has_content
    if method in ('POST', 'PUT', 'PATCH'):
        return has_content or True
    return has_content


def _apply_auth(form_data: dict, headers: dict[str, str], params: dict[str, str]) -> None:
    auth = form_data.get('auth') or {}
    auth_type = auth.get('type') or 'none'

    if auth_type == 'bearer':
        token = auth.get('bearerToken') or auth.get('bearer_token') or ''
        if token:
            headers['Authorization'] = f'Bearer {token}'
    elif auth_type == 'oauth':
        token = auth.get('oauthToken') or auth.get('oauth_token') or ''
        if token:
            headers['Authorization'] = f'Bearer {token}'
    elif auth_type == 'basic':
        username = auth.get('username') or ''
        password = auth.get('password') or ''
        if username and password:
            encoded = base64.b64encode(f'{username}:{password}'.encode()).decode()
            headers['Authorization'] = f'Basic {encoded}'
    elif auth_type == 'apikey':
        api_key = auth.get('apiKey') or auth.get('api_key') or {}
        key_name = api_key.get('key') or ''
        key_value = api_key.get('value') or ''
        location = api_key.get('location') or 'header'
        if key_name and key_value:
            if location == 'query':
                params[key_name] = key_value
            else:
                headers[key_name] = key_value


def _build_request_kwargs(form_data: dict) -> dict[str, Any]:
    method = _normalize_method(form_data.get('method'))
    url = _validate_url(form_data.get('url'))

    headers = _pairs_to_dict(form_data.get('headers'))
    params = _pairs_to_dict(form_data.get('queryParams') or form_data.get('query_params'))
    _apply_auth(form_data, headers, params)

    kwargs: dict[str, Any] = {
        'method': method,
        'url': url,
        'headers': headers,
        'params': params or None,
        'timeout': REQUEST_TIMEOUT_MS / 1000,
        'allow_redirects': True,
    }

    if not _should_attach_body(form_data):
        return kwargs

    body = form_data.get('body') or {}
    body_type = body.get('type') or 'json'

    if body_type == 'json':
        _set_header_if_absent(headers, 'Content-Type', 'application/json')
        content = (body.get('content') or '').strip()
        if content:
            try:
                kwargs['json'] = json.loads(content)
            except json.JSONDecodeError:
                kwargs['data'] = content
        elif method != 'DELETE':
            kwargs['json'] = {}
    elif body_type == 'urlencoded':
        _set_header_if_absent(headers, 'Content-Type', 'application/x-www-form-urlencoded')
        fields = form_data.get('urlEncodedFields') or form_data.get('url_encoded_fields') or []
        encoded = urlencode(
            [(f['key'], f['value']) for f in fields if f.get('key') and f.get('value') is not None],
        )
        kwargs['data'] = encoded
    elif body_type == 'form-data':
        fields = form_data.get('formDataFields') or form_data.get('form_data_fields') or []
        multipart = []
        for field in fields:
            key = field.get('key')
            if not key or field.get('isFile'):
                continue
            value = field.get('value')
            if value is not None and str(value) != '':
                multipart.append((key, (None, str(value))))
        if multipart:
            kwargs['files'] = multipart
        for key in list(headers):
            if _header_key_lower(key) == 'content-type':
                del headers[key]
    elif body_type == 'raw':
        _set_header_if_absent(headers, 'Content-Type', 'text/plain')
        kwargs['data'] = body.get('content') or ''

    kwargs['headers'] = headers
    return kwargs


def _parse_response_body(response: requests.Response) -> Any:
    content_type = (response.headers.get('Content-Type') or '').lower()
    if 'application/json' in content_type:
        try:
            return response.json()
        except ValueError:
            return response.text
    if content_type.startswith('image/'):
        return response.content
    try:
        return response.json()
    except ValueError:
        return response.text


def execute_http_request(form_data: dict) -> dict[str, Any]:
    """Execute HTTP from form_data (server-side replay). Raises on invalid URL/config."""
    kwargs = _build_request_kwargs(form_data)
    method = kwargs.pop('method')
    url = kwargs.pop('url')

    start = time.perf_counter()
    response = requests.request(method, url, **kwargs)
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    return {
        'status': response.status_code,
        'statusText': response.reason,
        'headers': dict(response.headers),
        'data': _parse_response_body(response),
        'time': elapsed_ms,
    }


def _response_body_to_dataframe(data: Any) -> pd.DataFrame:
    if data is None:
        raise ValueError('No API response data found. Run the API request first.')

    if isinstance(data, (bytes, bytearray)):
        return pd.DataFrame({'size_bytes': [len(data)]})

    if isinstance(data, list):
        if not data:
            return pd.DataFrame()
        if all(isinstance(item, dict) for item in data):
            return pd.json_normalize(data)
        return pd.DataFrame({'value': data})

    if isinstance(data, dict):
        best_key = None
        best_len = -1
        for key, value in data.items():
            if isinstance(value, list) and len(value) > best_len:
                if value and all(isinstance(item, dict) for item in value):
                    best_key = key
                    best_len = len(value)
        if best_key is not None and best_len > 0:
            return pd.json_normalize(data[best_key])
        return _response_data_to_dataframe(data)

    if isinstance(data, str):
        stripped = data.strip()
        if not stripped:
            return pd.DataFrame()
        try:
            return _response_body_to_dataframe(json.loads(stripped))
        except json.JSONDecodeError:
            return pd.DataFrame({'response': [data]})

    return pd.DataFrame({'value': [data]})


def _build_response_payload(node_item: NodeItem, df: pd.DataFrame, http_response: dict) -> dict:
    parquet_doc = _persist_parquet(node_item, df)
    status = http_response.get('status')

    preview_max_rows = resolve_preview_max_rows(node_item.formData)
    plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

    payload = {
        'plotly_figure': plotly_figure,
        'figure': plotly_figure,
        'preview_max_rows': preview_max_rows,
        'max_rows': preview_max_rows,
        'stats': {
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': list(df.columns),
        },
        'parquet_file_id': parquet_doc.id,
        'parquet_file_url': parquet_doc.file.url,
        'parquet_file_title': parquet_doc.title,
        'status': status,
        'statusText': http_response.get('statusText', ''),
        'headers': http_response.get('headers', {}),
        'time': http_response.get('time'),
        'source_url': (node_item.formData or {}).get('url'),
    }

    if status is not None and (status == 0 or status >= 400):
        payload['pipeline_status'] = 'error'

    return payload


def rest_api(form_data: dict) -> dict:
    """
    Build response_data for the Rest API node on form_data PUT.

    Uses saved form_data.response (browser snapshot) when present. Set
    execute_request=True to run the HTTP call server-side instead.
    Config-only saves without response return {} so existing response_data is cleared
    by the view — same contract as python_code save-only.
    """
    try:
        node_item_id = form_data.get('node_item_id')
        if node_item_id is None:
            raise ValueError('node_item_id is required.')

        node_item = NodeItem.objects.get(id=node_item_id)

        http_response = form_data.get('response')
        run_server_side = form_data.get('execute_request') or form_data.get('run_server_side')

        if run_server_side:
            http_response = execute_http_request(form_data)
        elif not http_response or 'data' not in http_response:
            return {}

        status = http_response.get('status')
        if status == 0:
            message = http_response.get('data') or http_response.get('statusText', 'Network error')
            return {
                'pipeline_status': 'error',
                'status': status,
                'statusText': http_response.get('statusText', ''),
                'message': str(message),
                'time': http_response.get('time'),
            }

        df = _response_body_to_dataframe(http_response.get('data'))
        return _build_response_payload(node_item, df, http_response)

    except NodeItem.DoesNotExist:
        raise ValueError(f'NodeItem with id {form_data.get("node_item_id")} does not exist.')
    except requests.RequestException as exc:
        raise RuntimeError(f'HTTP request failed: {exc}') from exc
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f'An error occurred: {exc}') from exc
