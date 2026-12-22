"""Prompt templates of the AI assistant. Text only: no model calls, no logic.

* system.py    the rules every reply follows
* router.py    what does the user want, and which nodes does it need?
* generate.py  propose the connected nodes
* grader.py    does the result match the request?

Raise a file's ``VERSION`` whenever its wording changes; it is stored in the
template's metadata, so it shows up in traces.
"""
