"""
Rest API node — POST upstream table rows as JSON to a configured HTTP endpoint.

Connect a tabular upstream node, run it, then Send (browser or server-side workflow).
Request body is the upstream DataFrame as JSON. Default shape is a single object
``{ ... }`` (one row) or ``{ "records": [...] }`` (multiple rows); set
``upstream_body_format`` to ``array`` for a JSON list. Auth, headers, and query
params are configurable; the response is saved as this node's parquet output.
"""

import base64
import json
import time
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from node_editor.models import NodeItem
from node_editor.utils.data.get_api import _persist_parquet, _response_data_to_dataframe
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)

REQUEST_TIMEOUT_MS = 30_000
METHODS_WITH_BODY = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})
VALID_METHODS = METHODS_WITH_BODY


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


def _first_form_value(form_data: dict, *keys: str) -> Any:
    for key in keys:
        value = form_data.get(key)
        if value:
            return value
    return None


def _coerce_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _coerce_list(value: Any) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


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


def _upstream_dataframe(form_data: dict) -> pd.DataFrame:
    from node_editor.utils.miscellaneous.python_code.node import _load_input_dataframe

    df, err = _load_input_dataframe(form_data)
    if err is not None:
        message = err.get('error') or err.get('message') or 'Failed to load upstream data'
        raise ValueError(message)
    if df is None or df.empty:
        raise ValueError(
            'Upstream table is empty. Connect an upstream node and run it before sending.'
        )
    return df


def _upstream_json_records(form_data: dict) -> list[dict]:
    df = _upstream_dataframe(form_data)
    return json.loads(df.to_json(orient='records', date_format='iso'))


def _normalize_upstream_body_format(form_data: dict) -> str:
    fmt = form_data.get('upstream_body_format') or form_data.get('upstreamBodyFormat') or 'object'
    return 'array' if fmt == 'array' else 'object'


def _format_upstream_json_body(records: list[dict], form_data: dict) -> Any:
    fmt = _normalize_upstream_body_format(form_data)
    if fmt == 'array':
        return records
    if len(records) == 1:
        return records[0]
    if len(records) > 1:
        return {'records': records}
    return {}


def _upstream_json_body(form_data: dict) -> Any:
    records = _upstream_json_records(form_data)
    return _format_upstream_json_body(records, form_data)


def _extract_access_token(data: Any) -> str:
    if not isinstance(data, dict):
        return ''
    return str(data.get('access') or data.get('access_token') or '')


def _auth_obtain_url(auth: dict) -> str:
    auth_type = auth.get('type') or 'none'
    if auth_type == 'basic':
        return auth.get('authUrl') or auth.get('auth_url') or ''
    return auth.get('tokenUrl') or auth.get('token_url') or ''


def _basic_auth_header(username: str, password: str) -> str:
    encoded = base64.b64encode(f'{username}:{password}'.encode()).decode()
    return f'Basic {encoded}'


def _build_auth_request_body(auth: dict) -> dict[str, Any] | None:
    auth_type = auth.get('type') or 'none'
    if auth_type == 'basic':
        username = auth.get('username') or ''
        password = auth.get('password') or ''
        if not username or not password:
            raise ValueError('Basic auth URL requires username and password.')
        return {'username': username, 'password': password}
    if auth_type == 'oauth':
        client_id = auth.get('clientId') or auth.get('client_id') or ''
        client_secret = auth.get('clientSecret') or auth.get('client_secret') or ''
        if client_id and client_secret:
            return {
                'grant_type': 'client_credentials',
                'client_id': client_id,
                'client_secret': client_secret,
            }
        username = auth.get('username') or ''
        password = auth.get('password') or ''
        if username and password:
            return {
                'grant_type': 'password',
                'username': username,
                'password': password,
            }
        raise ValueError('OAuth token URL requires client ID/secret or username/password.')
    username = auth.get('username') or ''
    password = auth.get('password') or ''
    if not username or not password:
        raise ValueError('Token URL requires username and password.')
    return {'username': username, 'password': password}


def _execute_auth_request(form_data: dict) -> dict[str, Any]:
    auth = _coerce_dict(form_data.get('auth'))
    auth_type = auth.get('type') or 'none'
    if auth_type not in ('basic', 'bearer', 'oauth'):
        raise ValueError('Unsupported auth type for obtain request.')

    url = _validate_url(_auth_obtain_url(auth))
    start = time.perf_counter()
    body = _build_auth_request_body(auth)
    response = requests.post(
        url,
        json=body,
        headers={'Content-Type': 'application/json'},
        timeout=REQUEST_TIMEOUT_MS / 1000,
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    data = _parse_response_body(response)
    if response.status_code >= 400:
        message = data
        if isinstance(data, dict):
            message = (
                data.get('detail')
                or data.get('message')
                or data.get('non_field_errors')
                or data
            )
        raise ValueError(f'Auth request failed ({response.status_code}): {message}')

    access_token = _extract_access_token(data)
    refresh_token = ''
    if isinstance(data, dict):
        refresh_token = str(data.get('refresh') or data.get('refresh_token') or '')

    auth_tokens: dict[str, str] = {}
    if access_token:
        auth_tokens = {'access': access_token, 'refresh': refresh_token}
    elif auth_type == 'bearer':
        raise ValueError('No access token in auth response')

    return {
        'preserve_previous_output': True,
        'pipeline_status': 'auth_ok',
        'auth_status': response.status_code,
        'auth_time': elapsed_ms,
        'auth_verified': True,
        'auth_tokens': auth_tokens,
        'auth_response': data,
    }


def _apply_auth(form_data: dict, headers: dict[str, str], params: dict[str, str]) -> None:
    auth = _coerce_dict(form_data.get('auth'))
    auth_type = auth.get('type') or 'none'

    if auth_type in ('bearer', 'oauth'):
        token = (
            auth.get('bearerToken') or auth.get('bearer_token')
            or auth.get('oauthToken') or auth.get('oauth_token') or ''
        )
        if token:
            headers['Authorization'] = f'Bearer {token}'
    elif auth_type == 'basic':
        username = auth.get('username') or ''
        password = auth.get('password') or ''
        token = auth.get('bearerToken') or auth.get('bearer_token') or ''
        if token:
            headers['Authorization'] = f'JWT {token}'
        elif username and password:
            headers['Authorization'] = _basic_auth_header(username, password)
    elif auth_type == 'apikey':
        api_key = _first_form_value(auth, 'apiKey', 'api_key') or {}
        key_name = api_key.get('key') or ''
        key_value = api_key.get('value') or ''
        location = api_key.get('location') or 'header'
        if key_name and key_value:
            if location == 'query':
                params[key_name] = key_value
            else:
                headers[key_name] = key_value


def _build_request_kwargs(form_data: dict) -> dict[str, Any]:
    from node_editor.utils.http_loopback import rewrite_loopback_url

    method = _normalize_method(form_data.get('method'))
    url = rewrite_loopback_url(_validate_url(form_data.get('url')))

    headers = _pairs_to_dict(_coerce_list(form_data.get('headers')))
    params = _pairs_to_dict(_first_form_value(form_data, 'queryParams', 'query_params'))
    _apply_auth(form_data, headers, params)

    kwargs: dict[str, Any] = {
        'method': method,
        'url': url,
        'headers': headers,
        'params': params or None,
        'timeout': REQUEST_TIMEOUT_MS / 1000,
        'allow_redirects': True,
    }

    if method in METHODS_WITH_BODY:
        _set_header_if_absent(headers, 'Content-Type', 'application/json')
        kwargs['json'] = _upstream_json_body(form_data)
        kwargs['headers'] = headers

    return kwargs


def _parse_response_body(response: requests.Response) -> Any:
    content_type = (response.headers.get('Content-Type') or '').lower()
    if content_type.startswith('image/'):
        return response.content
    try:
        return response.json()
    except ValueError:
        return response.text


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
        'response_body': http_response.get('data'),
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

        if form_data.get('persist_config_only') and not form_data.get('execute_request'):
            return {'preserve_previous_output': True}

        if form_data.get('execute_auth_request'):
            return _execute_auth_request(form_data)

        node_item = NodeItem.objects.get(id=node_item_id)

        http_response = form_data.get('response')
        if isinstance(http_response, str):
            try:
                http_response = json.loads(http_response)
            except json.JSONDecodeError:
                http_response = None

        if form_data.get('execute_request'):
            kwargs = _build_request_kwargs(form_data)
            method = kwargs.pop('method')
            url = kwargs.pop('url')
            start = time.perf_counter()
            response = requests.request(method, url, **kwargs)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            http_response = {
                'status': response.status_code,
                'statusText': response.reason,
                'headers': dict(response.headers),
                'data': _parse_response_body(response),
                'time': elapsed_ms,
            }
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
