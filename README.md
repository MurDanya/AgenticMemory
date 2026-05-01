# AgenticMemory

Lightweight memory module for LLM agents: retrieval, selective write, consolidation, and memory evolution.

## What is included

- `agentic_memory/` - core package
- `quick_dialog.py` - runnable smoke test + interactive mode

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Required environment variables

Choose backend and set credentials accordingly.

### OpenAI backend

```bash
export OPENAI_API_KEY="..."
```

### Eliza backend

```bash
export ELIZA_CLIENT_ID="..."
export ELIZA_CLIENT_SECRET="..."
```

## Quick start (one command)

```bash
python quick_dialog.py
```

Interactive commands:

- `/help`
- `/exit`
- `/logs on`
- `/logs off`
- `/logs toggle`
- `/logs status`

Useful options:

```bash
python quick_dialog.py --debug
python quick_dialog.py --mode demo
python quick_dialog.py --backend eliza --model gpt-4.1
```

## Minimal API usage

```python
from agentic_memory.memory_system import AgenticMemorySystem

memory = AgenticMemorySystem(
    model_name="all-MiniLM-L6-v2",
    llm_backend="openai",
    llm_model="gpt-4o-mini",
)

note_id = memory.add_note("User likes hiking and lives in Kazan.")
results = memory.retrieve_relevant("Where does the user live?", k=5)
context = memory.build_context_block(results)
print(context)
```
