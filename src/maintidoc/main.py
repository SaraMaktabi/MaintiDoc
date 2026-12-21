# src/maintidoc/main.py
"""
Point d'entrée CLI de MaintiDoc.

Usage :
    uv run python -m maintidoc.main extract
    uv run python -m maintidoc.main index
    uv run python -m maintidoc.main ask "votre question"          (RAG simple)
    uv run python -m maintidoc.main agent "votre question"        (agent LangChain)
    uv run python -m maintidoc.main ask-photo "question" photo.jpg
"""
import sys


def cmd_extract() -> None:
    from maintidoc.extract import run_extraction

    result = run_extraction()
    print(
        f"\n✓ Extraction terminée : "
        f"{len(result['pages'])} pages, "
        f"{len(result['tables'])} tableaux, "
        f"{len(result['images'])} images."
    )


def cmd_index() -> None:
    from maintidoc.index_llama import build_all

    build_all()


def cmd_ask() -> None:
    from maintidoc.rag import answer as rag_answer

    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main ask "votre question"')
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    result = rag_answer(question)
    print(f"\n>>> {question}\n")
    print(result["answer"])
    print("\n--- Sources ---")
    for i, h in enumerate(result["sources"], start=1):
        print(f"[{i}] {h['content_type']} page {h['metadata'].get('page')} ({h['origin']})")


def cmd_agent() -> None:
    from maintidoc.agent import answer as agent_answer

    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main agent "votre question"')
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    result = agent_answer(question)
    print(f"\n>>> {question}\n")
    print(result["answer"])
    if result.get("tool_calls"):
        print("\n=== Outils appelés ===")
        for tc in result["tool_calls"]:
            print(f"- {tc['name']}({tc['args']})")


def cmd_ask_photo() -> None:
    from maintidoc.agent import answer as agent_answer

    if len(sys.argv) < 4:
        print('Usage : uv run python -m maintidoc.main ask-photo "question" chemin/photo.jpg')
        sys.exit(1)
    question = " ".join(sys.argv[2:-1])
    result = agent_answer(question, photo_path=sys.argv[-1])
    print(result["answer"])
    print(f"\n--- OCR ---\n{result.get('ocr_text') or '(aucun texte détecté)'}")


COMMANDS = {
    "extract": cmd_extract,
    "index": cmd_index,
    "index-llama": cmd_index,  # alias conservé pour compatibilité
    "ask": cmd_ask,
    "agent": cmd_agent,
    "ask-photo": cmd_ask_photo,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage : uv run python -m maintidoc.main <command>")
        print("Commandes disponibles :", ", ".join(COMMANDS))
        sys.exit(1)
    COMMANDS[sys.argv[1]]()


if __name__ == "__main__":
    main()
