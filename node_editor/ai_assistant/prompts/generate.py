"""Propose the connected nodes that carry out the request.

BUILD_PROMPT runs on the ``chat`` model with ``WorkflowPlan`` as structured output
(method ``json_schema``); ``WorkflowPlan.to_change()`` gives the ``ProposedChange``.

Inputs: ``node_schemas`` (only the routed node types), ``extra_rules`` (from
``extra_rules_for``), ``files``, ``workflow``, ``message``.
"""
from langchain_core.prompts import ChatPromptTemplate

from .system import SYSTEM_RULES

NAME = "generate"
VERSION = "1"

BUILD_SYSTEM = SYSTEM_RULES + """

Propose the edits that fulfil the request. New nodes get the refs new_1, new_2 and so on.

- Reuse nodes already in the workflow. Add as few as possible.
- Connect every new node, starting from the node that loads the file. If Files is empty, add no read node: \
start with the first step, name columns after the words in the request, and say so in the explanation.
- Connect the first new node to the id of the existing node whose data it needs. A table can feed several \
nodes, so this is a new branch.
- Do not update or delete an existing node unless the request names it.
- Connect outputs to inputs of a matching type. A node takes one connection per input.
- Set every required setting and any other the request needs; leave out the rest.
- Use exact column names. After a node that renames or creates columns, use the new names.
- Chart choice: trend = line, comparison = bar, distribution = box, relationship = scatter, share = pie.
- In the explanation, state the assumptions you made, if any, e.g. how you measured "best"."""

BUILD_HUMAN = """\
Node settings: {node_schemas}
{extra_rules}
Files: {files}
Workflow: {workflow}
Request: {message}"""

# Added only when the router picked one of these nodes.
_AGGREGATION_RULES = """\
Aggregation: group_by is required unless it pivots or buckets by time. To rank single records, group by their \
identifier and name. Only group and output columns remain; give every rule an output_column and sort by one \
of them."""

_FILTER_RULES = """\
Filter: rows must match every condition. There is no plain "greater than" or "less than": write "over 18" as \
gte 18 and ne 18, and "under 18" as lte 18 and ne 18. "At least 18" is just gte 18."""

_CLEANING_RULES = """\
Cleaning: list only the steps you need, each with "enabled": true and that step's config keys. To show or \
highlight outliers use mode z_flag: it keeps all rows and adds the true/false column \
_cleaning_outlier_zscore, which a chart can colour by. The other modes remove or change them."""

_PYTHON_RULES = """\
Python Code: put the code in the node's code field. Read the DataFrame `input_df` and assign a DataFrame to `output_df`. Import only pandas, numpy \
and the standard math and text modules. No files or network. Move an index you need into columns with \
reset_index(). For a heatmap, return one row per cell with three named columns and use those names in the chart."""

_TRAIN_RULES = """\
Machine learning: connect split_data, feature_select, preprocess, train, evaluation in that order. \
Category target = classification, continuous number = regression. Exclude identifiers and any column that \
gives away the target."""

_MAIL_RULES = """\
Send Mail: keep execute_send false; running the workflow sends it. When the user says "me", set to to "me"."""

_EXTRA_RULES = {
    "aggregation": _AGGREGATION_RULES,
    "filter": _FILTER_RULES,
    "cleaning": _CLEANING_RULES,
    "python_code": _PYTHON_RULES,
    "train": _TRAIN_RULES,
    "send_mail": _MAIL_RULES,
}


def extra_rules_for(node_types: list[str]) -> str:
    """The rules that only matter for these node types."""
    return "\n".join(rules for node_type, rules in _EXTRA_RULES.items() if node_type in node_types)


BUILD_PROMPT = ChatPromptTemplate(
    [("system", BUILD_SYSTEM), ("human", BUILD_HUMAN)],
    metadata={"prompt": NAME, "prompt_version": VERSION},
)
