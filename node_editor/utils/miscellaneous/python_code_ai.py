"""
Server-side Gemini helper for the Python Code node's AI Code Assistant.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional

from node_editor.models import NodeItem

logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
_PROMPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "python_code_prompt.txt")


class PythonCodeAiError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class PythonCodeGeminiError(Exception):
    pass


def _load_system_prompt() -> str:
    try:
        with open(_PROMPT_FILE, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError as exc:
        raise PythonCodeAiError("Python code assistant prompt is not configured.") from exc


def extract_python_code(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    fenced = re.search(r"```(?:python)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    return (fenced.group(1) if fenced else text).strip()


def expand_prompt_references(user_prompt: str, column_names: Optional[List[str]] = None) -> str:
    expanded = user_prompt
    for col in column_names or []:
        name = str(col)
        if not name:
            continue
        expanded = expanded.replace(f"@{name}", f'column "{name}" in input_df')
    return expanded.replace("@input_df", "input_df").replace("@output_df", "output_df")


def build_user_message(user_prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
    context = context or {}
    rows = context.get("rows")
    columns = context.get("columns")
    column_names = context.get("column_names") or context.get("columnNames") or []

    context_lines = [
        "## Upstream data context",
        f"- rows: {rows}" if rows is not None else None,
        f"- columns: {columns}" if columns is not None else None,
        (
            f"- column_names: {', '.join(str(c) for c in column_names)}"
            if column_names
            else "- column_names: (not available — infer carefully from the request)"
        ),
        "",
        "## User request",
        expand_prompt_references(user_prompt.strip(), column_names),
        "",
        "Write Python that reads from input_df and assigns the result to output_df.",
    ]
    return "\n".join(line for line in context_lines if line is not None)


def ensure_input_output_contract(code: str) -> str:
    trimmed = code.strip()
    if not trimmed:
        raise PythonCodeAiError("The model returned empty code.")
    if not re.search(r"\binput_df\b", trimmed):
        raise PythonCodeAiError("Generated code must use input_df (upstream dataframe).")
    if not re.search(r"\boutput_df\s*=", trimmed):
        raise PythonCodeAiError("Generated code must assign output_df = ...")
    return trimmed


def _call_gemini(system_prompt: str, user_message: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise PythonCodeGeminiError("GEMINI_API_KEY is not configured on the server.")

    try:
        from google import genai
    except ImportError as exc:
        raise PythonCodeGeminiError("google-genai package is not installed.") from exc

    client = genai.Client(api_key=api_key)
    contents = f"{system_prompt}\n\n---\n\n{user_message}"

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
        )
    except Exception as exc:
        logger.exception("Gemini API call failed for Python code assistant")
        raise PythonCodeGeminiError(f"Gemini API error: {exc}") from exc

    text = getattr(response, "text", None) or ""
    if not text and getattr(response, "candidates", None):
        parts = response.candidates[0].content.parts
        text = "".join(getattr(part, "text", "") or "" for part in parts)
    return text


def generate_python_code(
    *,
    user_prompt: str,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    prompt = (user_prompt or "").strip()
    if not prompt:
        raise PythonCodeAiError("Describe what you want the Python code to do.")

    system_prompt = _load_system_prompt()
    user_message = build_user_message(prompt, context)
    raw = _call_gemini(system_prompt, user_message)
    return ensure_input_output_contract(extract_python_code(raw))


def run_python_code_generate(
    node_item: NodeItem,
    *,
    user_prompt: str,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    if node_item.original_id != "python_code":
        raise PythonCodeAiError("AI code generation is only available for Python Code nodes.")

    code = generate_python_code(user_prompt=user_prompt, context=context)
    return {"code": code}
