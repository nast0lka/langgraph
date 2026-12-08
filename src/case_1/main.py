import argparse

from case_1.agent import Agent


def run_query(agent: Agent, text: str) -> None:
    def on_update(node: str, payload: dict) -> None:
        if node == "refine_query":
            print(f"\n[Уточнённый запрос] {payload.get('refined_query', '')}")
        elif node == "rag_subagent":
            for r in payload.get("pending_results") or []:
                if r.get("extract"):
                    status = (
                        f"выжимка получена (уверенность {r.get('confidence', 0):.2f})"
                    )
                else:
                    status = f"нет данных ({r.get('note', '')})"
                print(f"[Саб-агент {r.get('source')}] {status}")
        elif node == "synthesize" and payload.get("retry_feedback"):
            print(
                f"[Синтез] {payload['retry_feedback']} — переформулирую запрос..."
            )

    outcome = agent.query(text, on_update=on_update)
    print(f"\n[Итоговый ответ]\n{outcome.get('final_answer', '')}")
    contradictions = outcome.get("contradictions") or []
    if contradictions:
        print("\nОбнаруженные противоречия между источниками:")
        for c in contradictions:
            print(f"  - {c}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Мультиагентная RAG-система на LangGraph"
    )
    parser.add_argument("--seed", action="store_true", help="создать тестовые данные")
    parser.add_argument("--query", type=str, default=None, help="одиночный запрос")
    args = parser.parse_args()

    if args.seed:
        from case_1.scripts.seed_data import seed_all

        seed_all()
        return

    agent = Agent()

    if args.query:
        run_query(agent, args.query)
        return

    print("Мультиагентная RAG-система. Введите запрос (exit — выход).")
    while True:
        try:
            text = input("\nЗапрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "выход"):
            break
        run_query(agent, text)


if __name__ == "__main__":
    main()
