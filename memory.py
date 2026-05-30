from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import json
import os


PROFILES_DIR = "user_profiles"
os.makedirs(PROFILES_DIR, exist_ok=True)

def load_profile(session_id: str) -> dict:
    path = f"{PROFILES_DIR}/{session_id}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"name": None, "frequent_topics": [], "preferences": []}

def save_profile(session_id: str, profile: dict):
    path = f"{PROFILES_DIR}/{session_id}.json"
    with open(path, "w") as f:
        json.dump(profile, f, indent=2)

conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)