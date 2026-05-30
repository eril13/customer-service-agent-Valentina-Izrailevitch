from fastmcp import FastMCP
from tools_core import *

mcp = FastMCP("Customer Service Data Analyst")

mcp.tool()(get_categories_fn)
mcp.tool()(get_intents_fn)
mcp.tool()(count_by_intent_fn)
mcp.tool()(get_samples_fn)
mcp.tool()(get_intent_distribution_fn)
mcp.tool()(summarize_category_fn)

if __name__ == "__main__":
    mcp.run()