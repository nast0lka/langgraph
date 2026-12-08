import argparse
import json
import os
from pathlib import Path

from case_1.agent import Agent


def load_queries(path: str) -> list[str]:
    """Прочитать датасет запросов.

    Поддерживаются форматы:
      - .json: список строк ["вопрос", ...] или список объектов {"question": "..."}
      - прочие расширения: текстовый файл, один запрос на строку.
    """
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
        if not isinstance(data, list):
            raise ValueError(f"датасет {path} должен быть JSON-списком")
        queries: list[str] = []
        for item in data:  # pyright: ignore[reportUnknownVariableType]
            if isinstance(item, str):
                queries.append(item)
            elif isinstance(item, dict) and "question" in item:
                queries.append(str(item["question"]))  # pyright: ignore[reportUnknownArgumentType]
            else:
                raise ValueError(
                    f"элемент датасета должен быть строкой или объектом с ключом 'question': {item!r}"
                )
        return queries
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def default_out_path(dataset_path: str) -> str:
    return str(Path(dataset_path).with_suffix(".results.json"))


def run_dataset(
    dataset_path: str, out_path: str | None = None, agent: Agent | None = None
):
    """Прогнать все запросы из датасета через агента и записать ответы в файл.

    Для каждого вопроса в выходной файл записывается запись с самим вопросом
    и ответом системы рядом с ним: {"question": ..., "answer": ...}.
    """
    queries = load_queries(dataset_path)
    if not queries:
        raise ValueError(f"датасет {dataset_path} не содержит запросов")

    agent = agent or Agent()
    out_path = out_path or default_out_path(dataset_path)

    results = []
    total = len(queries)
    for i, query in enumerate(queries, start=1):
        print(f"[{i}/{total}] {query}")
        outcome = agent.query(query)
        results.append(
            {
                "question": query,
                "answer": outcome.get("final_answer", ""),
                "contradictions": outcome.get("contradictions") or [],
                "refined_query": outcome.get("refined_query", ""),
            }
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nРезультаты записаны в: {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Прогон датасета запросов через мультиагентную RAG-систему"
    )
    _ = parser.add_argument("dataset", type=str, help="файл с запросами (JSON или txt)")
    _ = parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="файл результатов (по умолчанию рядом с датасетом)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        raise FileNotFoundError(f"датасет не найден: {args.dataset}")

    _ = run_dataset(args.dataset, args.out)  # pyright: ignore[reportUnknownVariableType]


if __name__ == "__main__":
    main()
