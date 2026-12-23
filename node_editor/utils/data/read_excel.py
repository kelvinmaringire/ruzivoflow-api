import pandas as pd
from django.core.files.base import ContentFile
from wagtail.documents.models import Document
from wagtail.models import Collection
from node_editor.models import NodeItem
from node_editor.utils.plotly_table import (
    dataframe_to_plotly_table,
    resolve_preview_max_rows,
)
from node_editor.utils.parquet_io import dataframe_to_parquet_buffer, get_parquet_collection


def read_excel(form_data):
    try:
        # 1. Get the original Wagtail document
        document_id = form_data.get("file_id")
        original_doc = Document.objects.get(id=document_id)

        # 2. Load Excel content into DataFrame, honoring a requested sheet if valid
        requested_sheet = form_data.get("sheet_name") or None
        with original_doc.file.open(mode='rb') as f:
            excel_file = pd.ExcelFile(f)
            sheet_names = excel_file.sheet_names

            if requested_sheet and requested_sheet in sheet_names:
                resolved_sheet = requested_sheet
            else:
                # Default way: same sheet pandas picks with no sheet_name argument.
                resolved_sheet = sheet_names[0]

            # Columns keep their real types.
            df = pd.read_excel(excel_file, sheet_name=resolved_sheet)

        # 3. Convert DataFrame to in-memory Parquet. A column mixing kinds of
        # value (numbers with words like "pending") becomes text here, as in read_csv.
        parquet_buffer = dataframe_to_parquet_buffer(df)

        # 4. Get or create "Parquet" collection
        collection = get_parquet_collection()

        # 5. Get NodeItem
        node_item_id = form_data.get("node_item_id")
        node_item = NodeItem.objects.get(id=node_item_id)
        parquet_filename = f"{node_item.html_id}.parquet"

        # 6. Check if a Document with this node already exists
        existing_doc = Document.objects.filter(
            title=node_item.html_id,
            collection=collection
        ).first()

        # 7. Create a Django file from the Parquet buffer
        parquet_file = ContentFile(parquet_buffer.read(), name=parquet_filename)

        if existing_doc:
            # Update existing document (replace file)
            existing_doc.file.save(parquet_filename, parquet_file, save=True)
            parquet_doc = existing_doc
        else:
            # Create new document
            parquet_doc = Document.objects.create(
                title=node_item.html_id,
                file=parquet_file,
                collection=collection
            )

        # 8. Return DataFrame preview and document info
        preview_max_rows = resolve_preview_max_rows(form_data)
        plotly_figure = dataframe_to_plotly_table(df, max_rows=preview_max_rows)

        return {
            'plotly_figure': plotly_figure,
            'figure': plotly_figure,
            'preview_max_rows': preview_max_rows,
            'max_rows': preview_max_rows,
            'stats': {
                'rows': int(len(df)),
                'columns': int(len(df.columns)),
                'column_names': list(df.columns)
            },
            'parquet_file_id': parquet_doc.id,
            'parquet_file_url': parquet_doc.file.url,
            'parquet_file_title': parquet_doc.title,
            'sheet_names': sheet_names,
            'sheet_name': resolved_sheet
        }

    except Document.DoesNotExist:
        raise ValueError(f"Document with id {document_id} does not exist.")
    except NodeItem.DoesNotExist:
        raise ValueError(f"NodeItem with id {node_item_id} does not exist.")
    except pd.errors.ParserError:
        raise ValueError("The file is not a valid CSV.")
    except Exception as e:
        raise RuntimeError(f"An error occurred: {e}")
