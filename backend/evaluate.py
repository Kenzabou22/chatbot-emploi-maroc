"""Évaluation simple : pose les questions de questions_test.json et écrit un rapport CSV.

Pour chaque question, tu remplis "expected_keywords" avec les chiffres/mots que la bonne
réponse doit contenir (lis-les toi-même dans le PDF du HCP). Le script vérifie ensuite
automatiquement s'ils apparaissent dans la réponse. Les réponses sont aussi écrites dans
evaluation_results.csv pour une relecture manuelle.

Usage :  python evaluate.py
"""
import csv
import json
import time
from pathlib import Path

from rag import RagEngine

QUESTIONS = Path(__file__).parent / "questions_test.json"
REPORT = Path(__file__).parent / "evaluation_results.csv"


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    engine = RagEngine()
    rows, scored, passed = [], 0, 0

    for i, item in enumerate(questions, start=1):
        result = engine.answer(item["question"])
        answer = result["answer"]
        keywords = item.get("expected_keywords", [])
        if keywords:
            scored += 1
            ok = all(k.lower() in answer.lower() for k in keywords)
            passed += ok
            verdict = "OK" if ok else "ECHEC"
        else:
            verdict = "à relire"
        sources = "; ".join(f"{s['source']} p.{s['page']}" for s in result["sources"][:3])
        rows.append([item["question"], answer, sources, verdict])
        print(f"{i:>2}. [{verdict}] {item['question']}")
        time.sleep(5)  # respecte le quota gratuit de Gemini

    with open(REPORT, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "reponse", "sources_principales", "verdict"])
        writer.writerows(rows)

    print(f"\nRapport : {REPORT}")
    if scored:
        print(f"Score automatique : {passed}/{scored} ({100 * passed / scored:.0f} %)")


if __name__ == "__main__":
    main()
