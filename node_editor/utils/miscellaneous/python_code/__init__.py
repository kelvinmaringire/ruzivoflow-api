"""
Python Code node — execution, sandbox, and AI code generation.

Imports are lazy so `python -m node_editor.utils.miscellaneous.python_code.runner`
can start without loading Django (node.py uses Wagtail models).
"""

__all__ = ['python_code', '_load_input_dataframe']


def __getattr__(name: str):
    if name == 'python_code':
        from node_editor.utils.miscellaneous.python_code.node import python_code

        return python_code
    if name == '_load_input_dataframe':
        from node_editor.utils.miscellaneous.python_code.node import _load_input_dataframe

        return _load_input_dataframe
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
