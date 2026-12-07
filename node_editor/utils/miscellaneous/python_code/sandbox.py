"""
Sandbox for user Python in the Python Code node.

Validates code with AST checks, restricts builtins/imports, and blocks file/network IO
from pandas and numpy before exec runs in an isolated subprocess.
"""
from __future__ import annotations

import ast
import builtins
import importlib
import types
from typing import Any

import numpy as np
import pandas as pd

ALLOWED_IMPORT_ROOTS = frozenset({
    'collections',
    'copy',
    'datetime',
    'decimal',
    'fractions',
    'functools',
    'itertools',
    'json',
    'math',
    'numbers',
    'numpy',
    'operator',
    'pandas',
    're',
    'statistics',
    'string',
    'textwrap',
    'warnings',
})

SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        'abs', 'all', 'any', 'ArithmeticError', 'AssertionError', 'AttributeError',
        'bool', 'bytearray', 'bytes', 'classmethod', 'dict', 'enumerate', 'Exception',
        'filter', 'float', 'frozenset', 'IndexError', 'int', 'isinstance', 'issubclass',
        'iter', 'KeyError', 'len', 'list', 'LookupError', 'map', 'max', 'min', 'NameError',
        'next', 'NotImplementedError', 'OverflowError', 'pow', 'print', 'property',
        'range', 'repr', 'reversed', 'round', 'RuntimeError', 'set', 'slice', 'sorted',
        'staticmethod', 'StopIteration', 'str', 'sum', 'tuple', 'type', 'ValueError',
        'ZeroDivisionError', 'zip', 'True', 'False', 'None',
    )
}

FORBIDDEN_NAMES = frozenset({
    '__builtins__', '__import__', '__loader__', '__spec__', '__class__', '__bases__',
    '__subclasses__', '__mro__', '__globals__', '__code__', '__closure__', '__func__',
    '__self__', '__dict__', '__getattribute__', '__reduce__', '__reduce_ex__',
    '__setstate__', 'gi_frame', 'gi_code',
})

FORBIDDEN_CALLS = frozenset({
    'eval', 'exec', 'compile', 'open', 'input', '__import__', 'getattr', 'setattr',
    'delattr', 'globals', 'locals', 'vars', 'dir', 'help', 'breakpoint', 'exit', 'quit',
    'memoryview',
})

_BLOCKED_PANDAS_IO = frozenset({
    'read_clipboard', 'read_csv', 'read_excel', 'read_feather', 'read_fwf', 'read_gbq',
    'read_hdf', 'read_html', 'read_json', 'read_orc', 'read_parquet', 'read_pickle',
    'read_sas', 'read_spss', 'read_sql', 'read_sql_query', 'read_sql_table', 'read_stata',
    'read_table', 'read_xml', 'to_clipboard', 'to_csv', 'to_excel', 'to_feather',
    'to_gbq', 'to_hdf', 'to_html', 'to_json', 'to_latex', 'to_markdown', 'to_orc',
    'to_parquet', 'to_pickle', 'to_records', 'to_sql', 'to_stata', 'to_string', 'to_xml',
})

_BLOCKED_NUMPY_IO = frozenset({
    'load', 'loadtxt', 'genfromtxt', 'fromfile', 'fromregex', 'memmap', 'save',
    'savez', 'savez_compressed', 'savetxt',
})


class SecurityError(ValueError):
    """Raised when user code violates sandbox policy."""


class _SecurityVisitor(ast.NodeVisitor):
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_import_root(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0:
            raise SecurityError('Relative imports are not allowed.')
        module = node.module or ''
        self._check_import_root(module)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES:
            raise SecurityError(f'Use of "{node.id}" is not allowed.')
        if node.id in FORBIDDEN_CALLS and isinstance(node.ctx, ast.Load):
            raise SecurityError(f'Use of "{node.id}" is not allowed.')
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_NAMES:
            raise SecurityError(f'Access to "{node.attr}" is not allowed.')
        if node.attr.startswith('__') and node.attr.endswith('__'):
            raise SecurityError(f'Access to dunder attribute "{node.attr}" is not allowed.')
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            raise SecurityError(f'Calling "{node.func.id}" is not allowed.')
        if isinstance(node.func, ast.Attribute):
            if node.func.attr in _BLOCKED_PANDAS_IO or node.func.attr in _BLOCKED_NUMPY_IO:
                raise SecurityError(f'Calling "{node.func.attr}" is not allowed.')
        self.generic_visit(node)

    @staticmethod
    def _check_import_root(module_name: str) -> None:
        root = module_name.split('.')[0] if module_name else ''
        if not root or root not in ALLOWED_IMPORT_ROOTS:
            raise SecurityError(f'Import of "{module_name or "<empty>"}" is not allowed.')


def _blocked_io(name: str, owner: str):
    def _raise(*_args, **_kwargs):
        raise SecurityError(f'{owner}.{name} is not allowed in Python Code node.')

    _raise.__name__ = name
    return _raise


def _patch_blocked_io(module: types.ModuleType, blocked: frozenset[str], owner: str) -> None:
    for name in blocked:
        if hasattr(module, name):
            setattr(module, name, _blocked_io(name, owner))


def _safe_import(
    name: str,
    globals_: dict[str, Any] | None = None,
    locals_: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
):
    root = name.split('.')[0]
    if root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"Import of '{name}' is not allowed in Python Code node.")
    module = importlib.import_module(name)
    if root == 'pandas':
        _patch_blocked_io(module, _BLOCKED_PANDAS_IO, 'pandas')
    elif root == 'numpy':
        _patch_blocked_io(module, _BLOCKED_NUMPY_IO, 'numpy')
    return module


def _safe_pandas() -> types.ModuleType:
    module = importlib.import_module('pandas')
    _patch_blocked_io(module, _BLOCKED_PANDAS_IO, 'pandas')
    return module


def _safe_numpy() -> types.ModuleType:
    module = importlib.import_module('numpy')
    _patch_blocked_io(module, _BLOCKED_NUMPY_IO, 'numpy')
    return module


def validate_user_code(code: str) -> None:
    """Parse and statically validate user code. Raises SecurityError on violation."""
    if not code or not code.strip():
        raise SecurityError('No code provided.')
    try:
        tree = ast.parse(code, mode='exec')
    except SyntaxError as exc:
        raise SecurityError(f'Invalid Python syntax: {exc.msg}') from exc
    _SecurityVisitor().visit(tree)


def build_safe_globals(input_df: pd.DataFrame) -> dict[str, Any]:
    safe_builtins = dict(SAFE_BUILTINS)
    safe_builtins['__import__'] = _safe_import
    return {
        '__builtins__': safe_builtins,
        'input_df': input_df,
        'pd': _safe_pandas(),
        'pandas': _safe_pandas(),
        'np': _safe_numpy(),
        'numpy': _safe_numpy(),
    }


def execute_user_code(code: str, input_df: pd.DataFrame) -> pd.DataFrame:
    """Validate and execute user code; return output_df."""
    validate_user_code(code)
    globs = build_safe_globals(input_df)
    exec(compile(code, '<user_code>', 'exec'), globs, globs)  # noqa: S102

    output_df = globs.get('output_df')
    if output_df is None:
        raise NameError('output_df must be defined by your code')
    if not isinstance(output_df, pd.DataFrame):
        raise TypeError('output_df must be a pandas DataFrame')
    return output_df
