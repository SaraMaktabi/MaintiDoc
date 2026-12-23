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
    uv run python -m maintidoc.main workflow "question" [--equipment ID] [--photo p.jpg]
                                     [--approve | --reject]       (graphe LangGraph, étape 3)
    uv run python -m maintidoc.main api [--host H] [--port P]    (API FastAPI, étape 4)
    uv run python -m maintidoc.main bot                           (bot Telegram, étape 4)
    uv run python -m maintidoc.main set-password <utilisateur>    (mot de passe de connexion)
    uv run python -m maintidoc.main link-telegram <telegram_id> <utilisateur>
    uv run python -m maintidoc.main unlink-telegram <telegram_id>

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
    _print_result(answer_question(question, groups=_groups(), user_id=USER_ID))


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
        question, groups=_groups(), photo_path=photo, user_id=USER_ID,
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


def cmd_workflow() -> None:
    """Graphe LangGraph complet ; l'approbation du ticket se fait par --approve/--reject."""
    import json

    from maintidoc.workflow import get_workflow

    equipment_id = _pop_option("--equipment", "PUMP-ADH-140-02")
    photo_path = _pop_option("--photo")
    approve = bool(_pop_option("--approve", False, flag=True))
    reject = bool(_pop_option("--reject", False, flag=True))
    if len(sys.argv) < 3:
        print('Usage : uv run python -m maintidoc.main workflow "question" [--equipment ID] '
              "[--photo p.jpg] [--approve | --reject]")
        sys.exit(1)
    question = " ".join(sys.argv[2:])
    workflow = get_workflow()
    result = workflow.start(
        user_id=USER_ID, equipment_id=equipment_id, question=question, photo_path=photo_path,
    )
    state = result["state"]
    print(f"\n>>> {question}  ({USER_ID} · {equipment_id})\n")
    print(f"Plan : {state.get('orchestrator_plan', '-')}")
    if state.get("answer_result"):
        _print_result(_as_result(state["answer_result"]))
    if result["status"] == "awaiting_approval":
        draft = result["approval_request"]["draft"]
        print(f"\n=== Brouillon de ticket (en attente d'approbation) ===\n{draft['title']}\n")
        print(draft["description"])
        if not (approve or reject):
            print("\n(Relancer avec --approve ou --reject pour décider ; aucun ticket créé.)")
            return
        result = workflow.resume(
            thread_id=result["thread_id"],
            action="approve" if approve else "reject",
            user_id=USER_ID,
            draft_hash=result["approval_request"]["draft_hash"],
        )
        state = result["state"]
    print(f"\n=== Résultat ===\n{state.get('final_answer', '')}")
    print(f"Outils : {', '.join(state.get('tool_trace', [])) or '-'}")
    print(f"Budget : {json.dumps(state.get('usage', {}))}")
    if state.get("security_events"):
        print(f"Sécurité : {', '.join(state['security_events'])}")


def cmd_api() -> None:
    import os

    import uvicorn

    from maintidoc.api import create_app

    host = _pop_option("--host", os.getenv("MAINTIDOC_API_HOST", "127.0.0.1"))
    port = int(_pop_option("--port", os.getenv("MAINTIDOC_API_PORT", "8080")))
    uvicorn.run(create_app(), host=host, port=port)


def cmd_bot() -> None:
    from maintidoc.telegram_bot import run

    run()


def cmd_set_password() -> None:
    import getpass
    import os

    from maintidoc.maintenance_store import MaintenanceStore

    if len(sys.argv) < 3:
        print("Usage : set-password <utilisateur>   (ou MAINTIDOC_NEW_PASSWORD pour un script)")
        sys.exit(1)
    password = os.getenv("MAINTIDOC_NEW_PASSWORD") or getpass.getpass("Nouveau mot de passe : ")
    try:
        MaintenanceStore().set_password(sys.argv[2], password)
    except (LookupError, ValueError) as exc:
        print(exc)
        sys.exit(1)
    print(f"Mot de passe enregistré pour {sys.argv[2]}.")


def cmd_link_telegram() -> None:
    from maintidoc.maintenance_store import MaintenanceStore

    if len(sys.argv) < 4 or not sys.argv[2].isdigit():
        print("Usage : link-telegram <telegram_id numérique> <utilisateur>")
        sys.exit(1)
    try:
        MaintenanceStore().link_telegram(int(sys.argv[2]), sys.argv[3])
    except LookupError as exc:
        print(exc)
        sys.exit(1)
    print(f"Compte Telegram {sys.argv[2]} associé à {sys.argv[3]}.")


def cmd_unlink_telegram() -> None:
    from maintidoc.maintenance_store import MaintenanceStore

    if len(sys.argv) < 3 or not sys.argv[2].isdigit():
        print("Usage : unlink-telegram <telegram_id>")
        sys.exit(1)
    MaintenanceStore().unlink_telegram(int(sys.argv[2]))
    print(f"Association du compte Telegram {sys.argv[2]} supprimée.")


def _as_result(data: dict):
    from maintidoc.schemas import AnswerResult

    return AnswerResult(**data)


COMMANDS = {
    "extract": cmd_extract,
    "index": cmd_index,
    "index-llama": cmd_index,  # alias conservé pour compatibilité
    "ask": cmd_ask,
    "ask-photo": cmd_ask_photo,
    "rag": cmd_rag,
    "agent": cmd_agent,
    "workflow": cmd_workflow,
    "api": cmd_api,
    "bot": cmd_bot,
    "set-password": cmd_set_password,
    "link-telegram": cmd_link_telegram,
    "unlink-telegram": cmd_unlink_telegram,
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
