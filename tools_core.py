import pandas as pd
from typing import Optional

df = pd.read_csv("data/bitext_dataset.csv")

def get_categories_fn() -> list[str]:
    return df["category"].unique().tolist()

def get_intents_fn(category: str) -> list[str]:
    filtered = df[df["category"].str.upper() == category.upper()]
    return filtered["intent"].unique().tolist()

def count_by_intent_fn(intent: str) -> int:
    filtered = df[df["intent"].str.upper() == intent.upper()]
    return len(filtered)

def get_samples_fn(category: Optional[str] = None, intent: Optional[str] = None, n: int = 5, offset: int = 0) -> list[dict]:
    filtered = df.copy()
    if category:
        filtered = filtered[filtered["category"].str.upper() == category.upper()]
    if intent:
        filtered = filtered[filtered["intent"].str.upper() == intent.upper()]
    return filtered.iloc[offset:offset + n][["instruction", "intent", "category", "response"]].to_dict(orient="records")

def get_intent_distribution_fn(category: str) -> dict:
    filtered = df[df["category"].str.upper() == category.upper()]
    return filtered["intent"].value_counts().to_dict()

def summarize_category_fn(category: str) -> str:
    filtered = df[df["category"].str.upper() == category.upper()]
    sample = filtered.sample(min(10, len(filtered)))[["instruction", "response"]]
    return sample.to_string(index=False)