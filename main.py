import argparse
from langchain_core.messages import HumanMessage
from agent import app


def run_cli(session_id: str = "default"):
    print(f"Customer Service Data Analyst Agent (session: {session_id})")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        if not user_input:
            continue

        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config={"recursion_limit": 15, "configurable": {"thread_id": session_id}},
        )

        # Printing reasoning steps
        for message in result["messages"]:
            if hasattr(message, "tool_calls") and message.tool_calls:
                for tc in message.tool_calls:
                    print(f"[Tool call] {tc['name']}({tc['args']})")
            elif hasattr(message, "name") and message.name:
                print(f"[Tool result] {message.content[:200]}")

        # Printing final answer
        print(f"Agent: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="default")
    args = parser.parse_args()
    run_cli(args.session)