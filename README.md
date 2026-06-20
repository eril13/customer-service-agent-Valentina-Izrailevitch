# Customer Service Data Analyst Agent
### Nebius Academy Assignment

A LangGraph-based ReAct agent that answers questions about the Bitext Customer Service dataset. The agent supports structured queries, open-ended summarization, and gracefully declines out-of-scope questions.
## Setup

1. Clone the repository:
```bash
git clone https://github.com/[your-username]/customer-service-agent-Valentina-Izrailevitch.git
cd customer-service-agent-Valentina-Izrailevitch
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```
Alternatively, if using conda:
```bash
conda create -n cs-agent python=3.13
conda activate cs-agent
pip install -r requirements.txt
```

4. Create a `.env` file with your Nebius API key:
NEBIUS_API_KEY=your_key_here

5. Download the Bitext dataset from [HuggingFace](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) and place the CSV file in the `data/` folder as `bitext_dataset.csv`.

## Running the CLI

```bash
python main.py --session my_session
```

Example queries:
- "What categories exist in the dataset?"
- "How many refund requests did we get?"
- "Show me 3 examples from the SHIPPING category"
- "Summarize the FEEDBACK category"
- "What is my favourite icecream?" ← out of scope, will be declined

Type `exit` to quit.

## MCP Server

Start the server:
```bash
python mcp_server.py
```

Connect a client and call a tool:
```python
import asyncio
from fastmcp import Client

async def test():
    async with Client("mcp_server.py") as client:
        result = await client.call_tool("get_categories_fn", {})
        print(result)

asyncio.run(test())
```

## Architecture

### Model
**Qwen/Qwen3-235B-A22B-Instruct-2507** via Nebius Token Factory. Chosen for its strong tool use capabilities and balanced cost/performance. Thinking mode is disabled (`enable_thinking: False`) to ensure reliable tool call parsing in the ReAct loop.

### Graph Structure
- **Router node** — classifies each query as structured, unstructured, or out_of_scope before tool selection
- **Agent node** — ReAct loop with tool binding
- **Tools node** — executes tool calls
- **Out-of-scope node** — returns polite decline without using LLM general knowledge

### Tools
| Tool | Description |
|------|-------------|
| `get_categories_fn` | Returns all unique categories |
| `get_intents_fn` | Returns intents for a given category |
| `count_by_intent_fn` | Counts rows matching an intent |
| `get_samples_fn` | Returns n samples with optional offset |
| `get_intent_distribution_fn` | Returns intent distribution within a category |
| `summarize_category_fn` | Returns sample data for summarization |

### Memory
- **Conversation memory** — SQLite checkpointer via LangGraph, persists across restarts by session ID
- **User profile** — per-session JSON file storing name, frequent topics, and preferences
