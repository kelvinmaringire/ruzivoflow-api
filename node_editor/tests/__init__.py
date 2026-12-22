import os

# Tests never send traces to LangSmith, whatever .env says. Set before the
# assistant's settings are first read (they are cached).
os.environ["LANGSMITH_TRACING"] = "false"
