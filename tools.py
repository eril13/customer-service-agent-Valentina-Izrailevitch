from langchain.tools import tool
from pydantic import BaseModel
from typing import Optional
from tools_core import *

class CategoryInput(BaseModel):
    category: str

class IntentInput(BaseModel):
    intent: str

class SampleInput(BaseModel):
    category: Optional[str] = None
    intent: Optional[str] = None
    n: int = 5
    offset: int = 0

@tool
def get_categories() -> list[str]:
    """Returns all unique categories in the customer service dataset."""
    return get_categories_fn()

@tool
def get_intents(input: CategoryInput) -> list[str]:
    """Returns all unique intents for a given category."""
    return get_intents_fn(input.category)

@tool
def count_by_intent(input: IntentInput) -> int:
    """Counts the number of rows matching a given intent."""
    return count_by_intent_fn(input.intent)

@tool
def get_samples(input: SampleInput) -> list[dict]:
    """Returns n sample rows filtered by category and/or intent starting from offset to avoid repetition."""
    return get_samples_fn(input.category, input.intent, input.n, input.offset)

@tool
def get_intent_distribution(input: CategoryInput) -> dict:
    """Returns the distribution of intents within a given category."""
    return get_intent_distribution_fn(input.category)

@tool
def summarize_category(input: CategoryInput) -> str:
    """Returns a sample of instructions and responses for a given category for summarization."""
    return summarize_category_fn(input.category)

TOOLS = [get_categories, get_intents, count_by_intent, get_samples, get_intent_distribution, summarize_category]