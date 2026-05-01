"""
Quick memory pipeline smoke test + interactive mode.

Run:
    python quick_dialog.py
    python quick_dialog.py --mode demo
    python quick_dialog.py --debug
    python quick_dialog.py --backend eliza --model gpt-4.1 --eliza-handle /openai/v1/chat/completions

Commands in interactive mode:
    /help           show commands
    /exit           quit
    /logs on        enable debug logs
    /logs off       disable debug logs
    /logs toggle    toggle debug logs
    /logs status    show current logs state
"""

import argparse
import json

from agentic_memory.memory_system import AgenticMemorySystem


DEFAULT_ASSISTANT_RESPONSE = "Тестовый ответ ассистента."


def run_turn(
    memory: AgenticMemorySystem,
    user_message: str,
    assistant_response: str = DEFAULT_ASSISTANT_RESPONSE,
    generate_response: bool = True,
):
    # 1) Retrieve memories before current-turn write
    memories = memory.retrieve_relevant(user_message, k=5)
    context_block = memory.build_context_block(memories)

    print("\n=== Retrieved Context ===")
    print(context_block if context_block else "(empty)")

    # 2) Generate assistant response (best effort)
    if generate_response:
        assistant_response = generate_assistant_response(memory, user_message, context_block)
    print(f"Assistant: {assistant_response}")

    # 3) Store new facts from the user message
    new_ids = memory.ingest_user_message(user_message, recent_context=memories)
    print(f"New memory IDs: {new_ids}")

    # 4) Optional consolidation pass
    actions = []
    if new_ids:
        actions = memory.consolidate_after_response(
            new_ids=new_ids,
            agent_response=assistant_response,
            user_message=user_message,
            recent_context=memories,
        )
    print(f"Consolidation actions: {actions}")


def generate_assistant_response(
    memory: AgenticMemorySystem, user_message: str, context_block: str
) -> str:
    """Best-effort assistant response generation via configured LLM backend."""
    prompt = (
        "Ты помощник. Ответь кратко и по делу на русском языке.\n\n"
        f"Контекст памяти:\n{context_block if context_block else '(пусто)'}\n\n"
        f"Сообщение пользователя:\n{user_message}\n"
    )
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "assistant_response",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
    try:
        raw = memory.llm_controller.get_completion(prompt, response_format=schema, temperature=0.3)
        data = json.loads(raw)
        answer = (data.get("answer") or "").strip()
        return answer if answer else DEFAULT_ASSISTANT_RESPONSE
    except Exception as exc:
        print(f"[warn] Failed to generate model response, fallback used: {exc}")
        return DEFAULT_ASSISTANT_RESPONSE


def run_demo_dialog(memory: AgenticMemorySystem):
    test_dialog = [
        "Меня зовут Анна, я backend-разработчик на Python.",
        "Я живу в Казани и люблю пешие походы.",
        "Напомни, как меня зовут и чем я занимаюсь?",
    ]
    for idx, user_message in enumerate(test_dialog, start=1):
        print(f"\n\n--- Turn {idx} ---")
        print(f"User: {user_message}")
        run_turn(memory, user_message)
    print("\nDone. If memory works, the last turn should retrieve facts from previous turns.")


def print_interactive_help():
    print(
        "\nCommands:\n"
        "  /help         show this help\n"
        "  /exit         quit\n"
        "  /logs on      enable debug logs\n"
        "  /logs off     disable debug logs\n"
        "  /logs toggle  toggle debug logs\n"
        "  /logs status  show current state\n"
    )


def run_interactive_dialog(memory: AgenticMemorySystem, logs_enabled: bool):
    print("Interactive memory dialog mode.")
    print("Type your message and press Enter. Type /help for commands.")
    print(f"Debug logs: {'ON' if logs_enabled else 'OFF'}")

    while True:
        user_message = input("\n> ").strip()
        if not user_message:
            continue

        if user_message.startswith("/"):
            cmd = user_message.lower()
            if cmd == "/exit":
                print("Bye.")
                break
            if cmd == "/help":
                print_interactive_help()
                continue
            if cmd == "/logs on":
                logs_enabled = True
                memory.set_debug(True)
                print("Debug logs: ON")
                continue
            if cmd == "/logs off":
                logs_enabled = False
                memory.set_debug(False)
                print("Debug logs: OFF")
                continue
            if cmd == "/logs toggle":
                logs_enabled = not logs_enabled
                memory.set_debug(logs_enabled)
                print(f"Debug logs: {'ON' if logs_enabled else 'OFF'}")
                continue
            if cmd == "/logs status":
                print(f"Debug logs: {'ON' if logs_enabled else 'OFF'}")
                continue

            print("Unknown command. Type /help.")
            continue

        run_turn(memory, user_message, assistant_response=DEFAULT_ASSISTANT_RESPONSE, generate_response=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Quick memory pipeline test")
    parser.add_argument(
        "--mode",
        choices=["interactive", "demo"],
        default="interactive",
        help="Run interactive chat or fixed demo dialog.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable memory debug logs at startup.",
    )
    parser.add_argument(
        "--backend",
        default="openai",
        choices=["openai", "eliza", "ollama"],
        help="LLM backend for memory policy.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="LLM model for memory policy.",
    )
    parser.add_argument(
        "--eliza-handle",
        default="/openai/v1/chat/completions",
        help="Eliza API handle path (used when --backend eliza).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Change backend/model if needed for your environment.
    memory = AgenticMemorySystem(
        model_name="all-MiniLM-L6-v2",
        llm_backend=args.backend,
        llm_model=args.model,
        eliza_handle=args.eliza_handle,
    )
    memory.set_debug(args.debug)

    if args.mode == "demo":
        run_demo_dialog(memory)
    else:
        run_interactive_dialog(memory, logs_enabled=args.debug)


if __name__ == "__main__":
    main()

