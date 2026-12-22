"""Decide what the user wants and which node types it needs.

Runs on the ``fast`` model with ``RouteDecision`` as structured output. Picking
the node types here means generate.py only receives those nodes' settings.

Inputs: ``files`` and ``workflow`` (JSON), ``likely_nodes`` (from the node search),
``message``.
"""
from langchain_core.prompts import ChatPromptTemplate

NAME = "router"
VERSION = "1"

# One short hint per node type. A test checks this against NODE_SCHEMAS.
NODE_CATALOG = """\
Load: read_csv, read_excel, read_json (a file); read_sql; get_api; text_loader (txt, pdf, docx)
Tables:
- inspect: profile of types, missing values and quality
- cleaning: duplicates, missing values, text tidy-up, remove / cap / flag outliers, validation
- schema_editor: rename, drop, cast, reorder, sort, rank or calculate columns
- filter: keep rows matching every condition
- aggregation: group and summarize, pivot, then sort and keep the top N (top / bottom records)
- merge: join two tables on keys; fuzzy_join: join on similar text
- flatten: nested lists to rows
- condition_router: yes / no branch on a rule
Charts: bar_chart, line_chart, scatter_plot (can colour by a column), pie_chart, heatmap (x, y, value), \
time_series, box_plot, treemap
Machine learning:
- split_data, feature_select (target and features), preprocess (encode, scale), train (LightGBM \
classification or regression), evaluation (metrics)
- predict: apply a model to a table; feature_rank: most important predictors of a trained model
- clustering: group similar rows, no target
Text: text_cleaner, tokenizer, text_embedding, text_classification, sentiment_analysis, \
similarity_search, ner (names, places, dates)
Output:
- save_file (csv, json, excel); save_document (text table to txt, pdf, docx)
- report: pdf or docx with the workflow's charts, tables and findings; saved to the user's files
- send_mail: email a report or table; write_sql; rest_api (send rows to a URL)
Custom: python_code (pandas / numpy on one table)"""

SYSTEM = """\
You turn requests into nodes for Ruzivoflow, where users process data by connecting nodes. Treat every \
request as an action to carry out: "How do I filter adults?" means filter adults. Pick the first route that \
fits:
1. unsupported: small talk, or a task that has nothing to do with data or workflows. Say so in reply.
2. clarify: a data request you would have to guess at, because
   - Files is not empty and it names a column that is not there,
   - it uses a label with no rule in the message or the files, such as "at risk" or "good customers", or
   - several columns could be the target to predict.
   Ask one question that names the options, in reply. Never ask about things with a sensible default: \
"best", "top" and "worst" rank by the obvious score or amount column, and how to fill missing values or \
which chart to use is your choice. Never ask for a file, or for column names when Files is empty.
3. workflow: anything else they want done with data, or nodes added, changed or removed. List every node \
type needed, for all parts of the request.

Node types:
{node_catalog}

Rules for node_types:
- List only nodes to add or change. Add a read node only for a file in Files that has no node_id.
- Likely nodes come from a search: use the ones that fit, ignore the rest, and add what is missing.
- Training a model needs split_data, feature_select, preprocess, train and evaluation.
- Comparing a value across groups needs aggregation before the chart.
- To email a report, use report then send_mail.
- Use python_code only when no combination of other nodes can do it, e.g. correlations between columns, \
and say why in reason."""

HUMAN = """\
Files: {files}
Workflow: {workflow}
Likely nodes: {likely_nodes}
Request: {message}"""

ROUTER_PROMPT = ChatPromptTemplate(
    [("system", SYSTEM), ("human", HUMAN)],
    partial_variables={"node_catalog": NODE_CATALOG},
    metadata={"prompt": NAME, "prompt_version": VERSION},
)
