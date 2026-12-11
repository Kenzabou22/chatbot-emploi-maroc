"""Évaluation du RAG avec RAGAS (https://docs.ragas.io).

RAGAS note la qualité du RAG avec un LLM « juge » (ici Gemini) sur 4 métriques, entre 0 et 1 :
  - faithfulness       : la réponse est-elle fidèle aux extraits récupérés (pas d'invention) ?
  - answer_relevancy   : la réponse répond-elle bien à la question ?
  - context_precision  : les extraits utiles sont-ils bien classés en premier ?
  - context_recall     : les extraits récupérés contiennent-ils tout ce qu'il faut pour répondre
                         (comparé à la réponse de référence) ?

Usage :
    python evaluate_ragas.py              # pose les questions, puis note avec RAGAS
    python evaluate_ragas.py --limit 5    # seulement les 5 premières questions (quota gratuit)
    python evaluate_ragas.py --reuse      # ne repose pas les questions : réutilise ragas_answers.json

Résultats : ragas_results.csv (une ligne par question) + moyennes affichées.
Remarque : le juge est Gemini en version gratuite, donc l'évaluation est lente (quota par minute).
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

import config

warnings.filterwarnings("ignore")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # pas de télémétrie

BASE = Path(__file__).parent
QUESTIONS = BASE / "ragas_questions.json"
ANSWERS = BASE / "ragas_answers.json"
REPORT = BASE / "ragas_results.csv"


def collect_answers(engine, items: list[dict]) -> list[dict]:
    rows = []
    for i, item in enumerate(items, start=1):
        result = engine.answer(item["question"], return_contexts=True)
        rows.append(
            {
                "user_input": item["question"],
                "response": result["answer"],
                "retrieved_contexts": result.get("contexts", []),
                "reference": item["reference"],
            }
        )
        print(f"{i:>2}/{len(items)} réponse obtenue : {item['question']}")
        time.sleep(5)  # respecte le quota gratuit de Gemini
    ANSWERS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="nombre maximum de questions")
    parser.add_argument("--reuse", action="store_true", help="réutiliser ragas_answers.json")
    args = parser.parse_args()

    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    from ragas.run_config import RunConfig

    from rag import RagEngine

    engine = RagEngine()
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]

    if args.reuse and ANSWERS.exists():
        rows = json.loads(ANSWERS.read_text(encoding="utf-8"))[: len(items)]
        print(f"Réponses relues depuis {ANSWERS.name} ({len(rows)} questions)")
    else:
        rows = collect_answers(engine, items)

    # Juge = Gemini ; embeddings = le même modèle e5 local que le chatbot
    judge = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=config.GEMINI_MODEL, google_api_key=config.GEMINI_API_KEY, temperature=0,
            max_output_tokens=8192,  # évite les réponses JSON du juge coupées en plein milieu
        )
    )
    embeddings = LangchainEmbeddingsWrapper(engine.embeddings)

    print("\nNotation RAGAS en cours (quelques minutes avec le quota gratuit)...")
    result = evaluate(
        dataset=EvaluationDataset.from_list(rows),
        metrics=[Faithfulness(), AnswerRelevancy(strictness=1), ContextPrecision(), ContextRecall()],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=8),
        raise_exceptions=False,
    )

    df = result.to_pandas()
    df.to_csv(REPORT, index=False, encoding="utf-8-sig")
    metric_columns = [c for c in ("faithfulness", "answer_relevancy", "context_precision", "context_recall") if c in df]
    print("\n=== Moyennes RAGAS (0 = mauvais, 1 = parfait) ===")
    for column in metric_columns:
        print(f"{column:<20} {df[column].mean():.2f}   ({df[column].notna().sum()}/{len(df)} questions notées)")
    print(f"\nDétail par question : {REPORT}")


if __name__ == "__main__":
    main()