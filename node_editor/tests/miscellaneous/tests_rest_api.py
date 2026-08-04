from django.test import SimpleTestCase
from unittest.mock import patch

import pandas as pd

from node_editor.utils.miscellaneous.rest_api import (
    _build_auth_request_body,
    _build_request_kwargs,
    _execute_auth_request,
    _format_upstream_json_body,
    _normalize_method,
    _upstream_json_records,
    rest_api,
)


class RestApiMethodTestCase(SimpleTestCase):
    def test_normalize_method_drops_head_and_options(self):
        self.assertEqual(_normalize_method('HEAD'), 'POST')
        self.assertEqual(_normalize_method('OPTIONS'), 'POST')
        self.assertEqual(_normalize_method('PATCH'), 'PATCH')


class RestApiUpstreamBodyTestCase(SimpleTestCase):
    @patch('node_editor.utils.miscellaneous.python_code.node._load_input_dataframe')
    def test_build_request_kwargs_sends_upstream_json(self, load_df):
        load_df.return_value = (
            pd.DataFrame([{'id': 1, 'name': 'alpha'}, {'id': 2, 'name': 'beta'}]),
            None,
        )
        kwargs = _build_request_kwargs({
            'method': 'POST',
            'url': 'https://example.com/items/',
            'input_data': {'parquet_file_id': 42},
        })
        self.assertEqual(
            kwargs['json'],
            {
                'records': [
                    {'id': 1, 'name': 'alpha'},
                    {'id': 2, 'name': 'beta'},
                ],
            },
        )
        self.assertEqual(kwargs['headers'].get('Content-Type'), 'application/json')
        self.assertNotIn('data', kwargs)

    @patch('node_editor.utils.miscellaneous.python_code.node._load_input_dataframe')
    def test_build_request_kwargs_single_row_object_default(self, load_df):
        load_df.return_value = (
            pd.DataFrame([{
                'username': 'new_user',
                'email': 'john.doe@example.com',
            }]),
            None,
        )
        kwargs = _build_request_kwargs({
            'method': 'POST',
            'url': 'https://example.com/users/',
            'input_data': {'parquet_file_id': 42},
        })
        self.assertEqual(
            kwargs['json'],
            {'username': 'new_user', 'email': 'john.doe@example.com'},
        )

    @patch('node_editor.utils.miscellaneous.python_code.node._load_input_dataframe')
    def test_build_request_kwargs_array_format(self, load_df):
        load_df.return_value = (
            pd.DataFrame([{'username': 'new_user'}]),
            None,
        )
        kwargs = _build_request_kwargs({
            'method': 'POST',
            'url': 'https://example.com/users/',
            'input_data': {'parquet_file_id': 42},
            'upstream_body_format': 'array',
        })
        self.assertEqual(kwargs['json'], [{'username': 'new_user'}])

    @patch('node_editor.utils.miscellaneous.python_code.node._load_input_dataframe')
    def test_upstream_json_records(self, load_df):
        load_df.return_value = (pd.DataFrame([{'x': 1}]), None)
        self.assertEqual(_upstream_json_records({'node_item_id': 1}), [{'x': 1}])

    @patch('node_editor.utils.miscellaneous.python_code.node._load_input_dataframe')
    def test_build_request_kwargs_delete_uses_upstream(self, load_df):
        load_df.return_value = (pd.DataFrame([{'id': 9}]), None)
        kwargs = _build_request_kwargs({
            'method': 'DELETE',
            'url': 'https://example.com/items/9/',
            'input_data': {'parquet_file_id': 1},
        })
        self.assertEqual(kwargs['json'], {'id': 9})

    def test_format_upstream_json_body_helpers(self):
        records = [{'a': 1}, {'a': 2}]
        self.assertEqual(
            _format_upstream_json_body(records, {'upstream_body_format': 'object'}),
            {'records': records},
        )
        self.assertEqual(
            _format_upstream_json_body([{'a': 1}], {'upstream_body_format': 'object'}),
            {'a': 1},
        )
        self.assertEqual(
            _format_upstream_json_body(records, {'upstream_body_format': 'array'}),
            records,
        )


class RestApiAuthTestCase(SimpleTestCase):
    def test_build_auth_request_body_basic(self):
        body = _build_auth_request_body({
            'type': 'basic',
            'username': 'user',
            'password': 'secret',
        })
        self.assertEqual(body, {'username': 'user', 'password': 'secret'})

    def test_build_auth_request_body_bearer(self):
        body = _build_auth_request_body({
            'type': 'bearer',
            'username': 'user',
            'password': 'secret',
        })
        self.assertEqual(body, {'username': 'user', 'password': 'secret'})

    def test_build_auth_request_body_oauth_client(self):
        body = _build_auth_request_body({
            'type': 'oauth',
            'clientId': 'cid',
            'clientSecret': 'csec',
        })
        self.assertEqual(body['grant_type'], 'client_credentials')

    @patch('node_editor.utils.miscellaneous.rest_api.requests.post')
    def test_execute_auth_request_basic(self, mock_post):
        mock_response = mock_post.return_value
        mock_response.status_code = 200
        mock_response.headers = {}
        mock_response.json.return_value = {'ok': True}
        result = _execute_auth_request({
            'auth': {
                'type': 'basic',
                'authUrl': 'https://example.com/auth/login/',
                'username': 'user',
                'password': 'secret',
            },
        })
        self.assertTrue(result['auth_verified'])
        self.assertTrue(result['preserve_previous_output'])
        call_kwargs = mock_post.call_args.kwargs
        self.assertEqual(call_kwargs['json'], {'username': 'user', 'password': 'secret'})
        self.assertEqual(call_kwargs['headers'].get('Content-Type'), 'application/json')
        self.assertNotIn('Authorization', call_kwargs['headers'])

    @patch('node_editor.utils.miscellaneous.rest_api.requests.post')
    def test_execute_auth_request_returns_tokens(self, mock_post):
        mock_response = mock_post.return_value
        mock_response.status_code = 200
        # Real headers, not a MagicMock: _parse_response_body reads
        # Content-Type and would otherwise treat the reply as an image and
        # return response.content instead of the parsed JSON.
        mock_response.headers = {'Content-Type': 'application/json'}
        mock_response.json.return_value = {'access': 'tok123', 'refresh': 'ref456'}
        result = _execute_auth_request({
            'auth': {
                'type': 'bearer',
                'tokenUrl': 'https://example.com/api/token/',
                'username': 'user',
                'password': 'secret',
            },
        })
        self.assertTrue(result['preserve_previous_output'])
        self.assertEqual(result['auth_tokens']['access'], 'tok123')

    @patch('node_editor.utils.miscellaneous.rest_api._execute_auth_request')
    def test_rest_api_persist_config_only(self, mock_auth):
        result = rest_api({'persist_config_only': True, 'node_item_id': 1})
        self.assertEqual(result, {'preserve_previous_output': True})
        mock_auth.assert_not_called()
