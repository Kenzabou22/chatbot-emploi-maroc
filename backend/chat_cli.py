"""Test en console du RAG (sans API ni mobile).  Usage : python chat_cli.py"""
from rag import RagEngine


def main() -> None:
    print("Chargement...")
    engine = RagEngine()
    print(f"{engine.collection.count()} chunks en base. Tape 'q' pour quitter.\n")
    history: list[dict] = []
    while True:
        question = input("Question > ").strip()
        if question.lower() in ("q", "quit", "exit"):
            break
        if not question:
            continue
        result = engine.answer(question, history)
        print("\n" + result["answer"] + "\n")
        for s in result["sources"]:
            page = f" p.{s['page']}" if s["page"] else ""
            print(f"  [S{s['id']}] {s['source']}{page} (similarité {s['score']})")
        print()
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": result["answer"]}]


if __name__ == "__main__":
    main()
