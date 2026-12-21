# src/maintidoc/main.py
"""
Point d'entrée CLI de MaintiDoc.

Usage :
    uv run python -m maintidoc.main extract [--force]
    uv run python -m maintidoc.main index
    uv run python -m maintidoc.main ask "votre question"          (réponse structurée, étape 2)
    uv run python -m maintidoc.main ask-photo "question" photo.jpg (idem + analyse VLM)
    uv run python -m maintidoc.main rag "votre question"          (RAG simple de référence)
    uv run python -m maintidoc.main agent "votre question"        (agent LangChain)

Option commune : --user <id> (défaut tech-demo). Les groupes documentaires de
l'utilisateur sont lus dans la base de maintenance et limitent la recherche.
"""
import sys


def _pop_option(name: str, default: str | None = None, flag: bool = False):
    """Retire une option de sys.argv et renvoie sa valeur."""
    if name not in sys.argv:
        return default
    index = sys.argv.index(name)
    if flag:
        sys.argv.pop(index)
        return True
    if index + 1 >= len(sys.argv):
        print(f"Valeur manquante pour {name}")
        sys.exit(1)
    value = sys.argv[index + 1]
    del sys.argv[index:index + 2]
    return value


USER_ID = "tech-demo"


def _groups() -> list[str]:
    from maintidoc.maintenance_store import MaintenanceStore

    groups = MaintenanceStore().get_user_groups(USER_ID)
    print(f"(utilisateur {USER_ID} — groupes : {', '.join(groups) or 'aucun'})")
    return groups


def cmd_extract() -> None:
    from maintidoc.extract import run_extraction, summarize

    totals = summarize(run_extraction(force=FORCE))
    print(
        f"\n✓ Extraction terminée : {totals['documents']} document(s), "
        f"{totals['pages']} pages, {totals['tables']} tableaux, {totals['images']} images."
    )


def cmd_index() -> None:
    from maintidoc.index_llama import build_all

    build_all()


def _print_result(result) -> None:
    answer = result.answer
    print(f"\n[{answer.status}] {answer.answer}")
    if answer.citations:
        print("\nCitations :")
        for c in answer.citations:
            print(f"  - {c.document_id} p.{c.page} {c.element_id}")
    if result.visual_observation:
        print(f"\nObservation visuelle : {result.visual_observation.description}")
    for item in answer.uncertainties:
        print(f"  ! {item}")
    if answer.clarification_question:
        print(f"\nQuestion de clarification : {answer.clarification_question}")
    print("\nPreuves transmises :")
    for e in result.evidence:
        print(f"  {e.ref} {e.label} ({e.content_type}, {'+'.join(e.retrievers)}, "
              f"rerank={e.rerank_score})")
    print(f"\nExécution : {result.run.model_dump_json()}")


def cmd_ask() -> None:
    from maintidoc.answering import answer_question

    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main ask "votre question"')
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    print(f"\n>>> {question}")
    _print_result(answer_question(question, groups=_groups()))


def cmd_ask_photo() -> None:
    from maintidoc.agent import _ocr_photo
    from maintidoc.answering import answer_question

    if len(sys.argv) < 4:
        print('Usage : uv run python -m maintidoc.main ask-photo "question" chemin/photo.jpg')
        sys.exit(1)
    question = " ".join(sys.argv[2:-1])
    photo = sys.argv[-1]
    ocr = _ocr_photo(photo)
    print(f"\n>>> {question}  (photo : {photo})")
    _print_result(answer_question(
        question, groups=_groups(), photo_path=photo,
        ocr_text="" if ocr.startswith("(OCR indisponible") else ocr,
    ))


def cmd_rag() -> None:
    from maintidoc.rag import answer as rag_answer, citation_label

    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main rag "votre question"')
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    result = rag_answer(question, groups=_groups())
    print(f"\n>>> {question}\n")
    print(result["answer"])
    print("\n--- Sources ---")
    for i, h in enumerate(result["sources"], start=1):
        print(f"[{i}] {citation_label(h['metadata'])} ({h['origin']})")


def cmd_agent() -> None:
    from maintidoc.agent import answer as agent_answer

    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main agent "votre question"')
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    result = agent_answer(question, groups=_groups())
    print(f"\n>>> {question}\n")
    print(result["answer"])
    if result.get("tool_calls"):
        print("\n=== Outils appelés ===")
        for tc in result["tool_calls"]:
            print(f"- {tc['name']}({tc['args']})")


COMMANDS = {
    "extract": cmd_extract,
    "index": cmd_index,
    "index-llama": cmd_index,  # alias conservé pour compatibilité
    "ask": cmd_ask,
    "ask-photo": cmd_ask_photo,
    "rag": cmd_rag,
    "agent": cmd_agent,
}


FORCE = False


def main() -> None:
    global USER_ID, FORCE
    USER_ID = _pop_option("--user", USER_ID)
    FORCE = bool(_pop_option("--force", False, flag=True))
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("Usage : uv run python -m maintidoc.main <command>")
        print("Commandes disponibles :", ", ".join(COMMANDS))
        sys.exit(1)
    COMMANDS[sys.argv[1]]()


if __name__ == "__main__":
    main()
