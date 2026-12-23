"""Turn a ``file_id`` into what the model needs to know about the file. No AI.

    describe_file(12, request.user)
    -> {"file_id": 12, "title": "students.csv", "read_with": "read_csv", "node_id": None,
        "columns": [{"name": "age", "dtype": "int64"}, ...]}

Covers every source node (node type ``sourceAnchor``) that reads a file:
read_csv, read_excel, read_json and text_loader. ``read_with`` names that node,
so the model adds the right one. Each file is read the way its node reads it,
so the columns are the ones the node will output.

Source nodes with no file (read_sql, get_api) are described from the table they
loaded, by ``describe_loaded_node``.
"""
import json
from zipfile import BadZipFile

import pandas as pd
from pyarrow.parquet import ParquetFile
from openpyxl.utils.exceptions import InvalidFileException
from wagtail.documents.models import Document

from node_editor.utils.data.read_json import json_to_dataframe
from node_editor.utils.text_ai import text_loader

# Enough rows for pandas to guess each column's type.
SAMPLE_ROWS = 100


def _csv(doc):
    with doc.file.open("rb") as f:
        return pd.read_csv(f, nrows=SAMPLE_ROWS), {}


def _excel(doc):
    with doc.file.open("rb") as f:
        workbook = pd.ExcelFile(f)
        # Like read_excel: the first sheet unless sheet_name picks another.
        df = pd.read_excel(workbook, sheet_name=workbook.sheet_names[0], nrows=SAMPLE_ROWS)
        extra = {"sheets": workbook.sheet_names} if len(workbook.sheet_names) > 1 else {}
    return df, extra


def _json(doc):
    with doc.file.open("rb") as f:
        return json_to_dataframe(json.load(f)).head(SAMPLE_ROWS), {}


def _text(doc):
    # Text Loader's columns do not depend on the content, so the file is not opened.
    return text_loader.build_dataframe([], doc.filename, {}), {}


# extension -> (source node that reads it, how to get its columns)
READERS = {
    ".csv": ("read_csv", _csv),
    ".xlsx": ("read_excel", _excel),
    ".xlsm": ("read_excel", _excel),
    ".json": ("read_json", _json),
    **{extension: ("text_loader", _text) for extension in text_loader.SUPPORTED_EXTENSIONS},
}

# The errors a broken file raises in pandas, openpyxl or json. The pandas and json
# parse errors are ValueErrors.
_UNREADABLE = (ValueError, KeyError, OSError, BadZipFile, InvalidFileException)


def _columns(df):
    return [{"name": str(name), "dtype": str(dtype)} for name, dtype in df.dtypes.items()]


def describe_loaded_node(node):
    """Columns of the table a source node (a ``NodeItem``) has already loaded.

    Raises ``Document.DoesNotExist`` when the node has no table of its own,
    ``ValueError`` or ``OSError`` when it cannot be read.
    """
    # A node's table is titled after it, so response_data cannot point at another file.
    doc = Document.objects.get(id=node.response_data["parquet_file_id"], title=node.html_id)
    with doc.file.open("rb") as f:
        table = ParquetFile(f)
        sample = next(table.iter_batches(batch_size=SAMPLE_ROWS), None)
        df = (table.schema_arrow.empty_table() if sample is None else sample).to_pandas()
    return {
        "title": node.name,
        "read_with": node.original_id,
        "node_id": node.html_id,
        "columns": _columns(df),
    }


def describe_file(file_id, user):
    """Columns of one of the user's files, and the node that reads it.

    Raises ``Document.DoesNotExist`` for someone else's file, ``ValueError`` for
    one no source node can read.
    """
    doc = Document.objects.get(id=file_id, uploaded_by_user=user)
    extension = text_loader.document_extension(doc)
    if extension not in READERS:
        supported = ", ".join(sorted(READERS))
        raise ValueError(f"{doc.filename}: this file type is not supported. Use one of: {supported}.")

    node_type, read = READERS[extension]
    try:
        df, extra = read(doc)
    except _UNREADABLE as exc:
        raise ValueError(f"{doc.filename} could not be read as a {extension} file.") from exc
    return {
        "file_id": doc.id,
        "title": doc.filename,
        "read_with": node_type,
        "node_id": None,  # no node on the canvas reads this file yet
        "columns": _columns(df),
        **extra,
    }
