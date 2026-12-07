"""
Subprocess entry point for the Python Code node.

Invoked as:
  python -m node_editor.utils.miscellaneous.python_code.runner <input.parquet> <output.parquet> <code.py>
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from node_editor.utils.miscellaneous.python_code.limits import apply_child_limits
from node_editor.utils.miscellaneous.python_code.sandbox import SecurityError, execute_user_code


def main(argv: list[str] | None = None) -> int:
    # Before anything reads or runs what the user wrote. Set here rather than
    # in a preexec_fn because that hook is unsafe from the threaded parent —
    # see limits.py. Deliberately after the imports above, so the CPU spent
    # loading pandas is not billed to the user's budget.
    apply_child_limits()

    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 3:
        print(
            'Usage: python -m node_editor.utils.miscellaneous.python_code.runner '
            '<input.parquet> <output.parquet> <code.py>',
            file=sys.stderr,
        )
        return 2

    input_path, output_path, code_path = (Path(arg) for arg in argv)

    code = code_path.read_text(encoding='utf-8')
    input_df = pd.read_parquet(input_path)

    try:
        output_df = execute_user_code(code, input_df)
    except SecurityError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    output_df.to_parquet(output_path, index=False, engine='pyarrow')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
