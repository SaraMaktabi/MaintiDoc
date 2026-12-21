# src/maintidoc/agent.py
"""
Agent LangChain v1 pour MaintiDoc.

Qwen2.5:7b via Ollama choisit parmi les outils de recherche. Les outils sont
construits à chaque requête et liés aux groupes d'accès de l'utilisateur :
l'agent ne peut jamais interroger un document non autorisé.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

import pytesseract
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_ollama import ChatOllama
from PIL import Image

from maintidoc import vector_store
from maintidoc.config import LLM_MODEL, OLLAMA_URL
from maintidoc.corpus import normalize_groups
from maintidoc.prompts import load_prompt
from maintidoc.rag import citation_label, format_context, search_by_type


NO_ACCESS_MESSAGE = "(aucun document autorisé pour cet utilisateur)"


def _ocr_photo(photo_path: str) -> str:
    """Extrait le texte visible d'une photo sans interrompre l'agent."""
    try:
        candidates = [os.getenv("TESSERACT_CMD"), r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                      r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                pytesseract.pytesseract.tesseract_cmd = candidate
                break
        return pytesseract.image_to_string(
            Image.open(photo_path).convert("RGB"), lang="fra+eng", config="--psm 6"
        ).strip()
    except Exception as exc:
        return f"(OCR indisponible : {exc})"


# ---------- Fonctions de recherche (filtrées par groupes) ----------

def _query_by_type(
    question: str, content_type: str, n: int, *, groups: Iterable[str] | None
) -> str:
    if not normalize_groups(groups):
        return NO_ACCESS_MESSAGE
    try:
        hits = search_by_type(question, content_type, n, groups=groups)
    except Exception as e:
        return f"(erreur de recherche : {e})"
    if not hits:
        return f"(aucun passage de type '{content_type}' trouvé)"
    return format_context(hits)


def _format_image_hits(hits: list[dict], kind: str, description_chars: int) -> str:
    lines = []
    for i, hit in enumerate(hits, start=1):
        meta = hit["metadata"]
        lines.append(
            f"[Source {i} | {citation_label(meta)} | {kind} | dist={hit['distance']:.3f}]\n"
            f"chemin: {meta.get('image_path', '?')}\n"
            f"description: {meta.get('description', '')[:description_chars]}"
        )
    return "\n\n---\n\n".join(lines)


def _search_clip_impl(question: str, n: int = 3, *, groups: Iterable[str] | None) -> str:
    """Recherche de figures à partir d'un texte (encodeur CLIP multilingue)."""
    if not normalize_groups(groups):
        return NO_ACCESS_MESSAGE
    try:
        hits = vector_store.query_images(
            vector_store.embed_clip_text(question), groups=groups, n=n
        )
    except Exception as e:
        return f"(erreur de recherche CLIP : {e})"
    if not hits:
        return "(aucune image trouvée)"
    return _format_image_hits(hits, "image", 300)


def _search_clip_photo_impl(photo_path: str, n: int = 3, *, groups: Iterable[str] | None) -> str:
    """Compare une photo utilisateur aux images des documents autorisés."""
    if not normalize_groups(groups):
        return NO_ACCESS_MESSAGE
    path = Path(photo_path)
    if not path.exists():
        return "(photo utilisateur introuvable)"
    try:
        embedding = vector_store.embed_image(Image.open(path).convert("RGB"))
        hits = vector_store.query_images(embedding, groups=groups, n=n)
    except Exception as e:
        return f"(erreur de recherche de la photo : {e})"
    if not hits:
        return "(aucune image comparable trouvée)"
    return _format_image_hits(hits, "image comparable", 500)


# ---------- Tools LangChain v1, liés aux groupes de l'utilisateur ----------

def make_tools(groups: Iterable[str] | None) -> dict:
    """Construit les outils de recherche pour un utilisateur donné."""
    groups = normalize_groups(groups)

    @tool
    def search_text(query: str) -> str:
        """Recherche dans les passages de texte du document technique.
        À utiliser pour les questions sur les concepts, définitions, procédures, explications.
        C'est l'outil principal."""
        return _query_by_type(query, "text", n=6, groups=groups)

    @tool
    def search_tables(query: str) -> str:
        """Recherche dans les tableaux du document.
        À utiliser pour les questions sur des valeurs numériques, comparaisons,
        spécifications, caractéristiques, intervalles d'entretien."""
        return _query_by_type(query, "table", n=3, groups=groups)

    @tool
    def search_image_descriptions(query: str) -> str:
        """Recherche dans les descriptions textuelles des images et figures.
        À utiliser pour les questions sur ce que montre une figure, un schéma, un diagramme."""
        return _query_by_type(query, "image_description", n=3, groups=groups)

    @tool
    def search_clip(query: str) -> str:
        """Recherche visuelle par similarité CLIP dans les images du document.
        À utiliser pour trouver une image à partir d'une description visuelle
        (ex : 'vue en coupe de la pompe'). Renvoie les chemins des images les plus proches."""
        return _search_clip_impl(query, n=3, groups=groups)

    @tool
    def search_clip_photo(photo_path: str) -> str:
        """Compare une photo fournie par le technicien avec les images du document.
        Le chemin de la photo est indiqué dans le message utilisateur entre crochets.
        À utiliser quand l'utilisateur mentionne une photo ou une image à analyser."""
        return _search_clip_photo_impl(photo_path, n=3, groups=groups)

    tools = [search_text, search_tables, search_image_descriptions, search_clip, search_clip_photo]
    return {t.name: t for t in tools}


def _select_initial_tool(question: str, tools: dict, photo_path: str | None = None):
    """Pré-route la première recherche pour fiabiliser les petits LLM locaux."""
    if photo_path:
        return tools["search_clip_photo"], {"photo_path": photo_path}

    normalized = question.lower()
    table_markers = (
        "tableau", "puissance", " kw", "dimension", "valeur", "combien",
        "heures", "fréquence", "calendrier", "spécification",
    )
    image_markers = ("image", "figure", "schéma", "symbole", "visuel")
    if any(marker in normalized for marker in table_markers):
        return tools["search_tables"], {"query": question}
    if any(marker in normalized for marker in image_markers):
        return tools["search_image_descriptions"], {"query": question}
    return tools["search_text"], {"query": question}


def _find_uncited_sentences(answer_text: str) -> list[str]:
    """Liste les phrases factuelles sans référence [Source N].

    On ne fabrique jamais de citation : une phrase non sourcée est signalée
    (et affichée comme telle), pas maquillée avec une référence arbitraire.
    """
    refusal = "je ne trouve pas cette information dans le document"
    if refusal in answer_text.lower():
        return []
    citation = re.compile(r"\[Source\s+\d+[^\]]*\]", re.IGNORECASE)
    sentences = re.split(r"(?<=[.!?])\s+", answer_text.strip())
    return [
        sentence for sentence in sentences
        if len(sentence.strip()) >= 15 and not citation.search(sentence)
    ]


def _recover_strong_photo_match(answer_text: str, clip_context: str) -> str:
    """Transforme une forte correspondance CLIP en réponse vérifiable.

    Un petit LLM peut refuser même lorsque CLIP retrouve exactement l'image.
    Le garde-fou ne s'active que pour une distance cosinus faible (<= 0,15).
    """
    refusal = "je ne trouve pas cette information dans le document"
    if refusal not in answer_text.lower():
        return answer_text

    match = re.search(
        r"\[Source 1 \| ([^|\]]+) \| image comparable \| dist=([0-9.]+)\]"
        r".*?description:\s*(.+?)(?:\n\n---|\Z)",
        clip_context,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not match or float(match.group(2)) > 0.15:
        return answer_text

    label = match.group(1).strip()
    page = re.search(r"p\.(\S+)", label)
    description = match.group(3).strip().splitlines()[0]
    return (
        f"La photo correspond à une image du document située à la page "
        f"{page.group(1) if page else '?'}. "
        f"Description indexée : {description} [Source 1 | {label}]"
    )


# ---------- Prompt système ----------

SYSTEM_PROMPT = load_prompt("agent_system").system  # prompts/agent_system_v1.yaml


# ---------- Construction de l'agent ----------

def build_agent(tools: dict):
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_URL,
        temperature=0.1,
        num_ctx=8192,
    )
    return create_agent(
        model=llm,
        tools=list(tools.values()),
        system_prompt=SYSTEM_PROMPT,
    )


# ---------- Point d'entrée ----------

def _empty_result(question: str, answer_text: str, ocr_text: str = "", error: str | None = None):
    return {"question": question, "answer": answer_text, "tool_calls": [],
            "tool_results": [], "uncited_sentences": [],
            "ocr_text": ocr_text, "error": error}


def answer(
    question: str,
    photo_path: str | None = None,
    *,
    groups: Iterable[str] | None,
) -> dict:
    """Répond à une question en n'utilisant que les documents autorisés pour ``groups``."""
    groups = normalize_groups(groups)
    if not groups:
        return _empty_result(
            question,
            "Accès refusé : aucun document n'est autorisé pour cet utilisateur.",
        )

    tools = make_tools(groups)
    agent = build_agent(tools)
    ocr_text = ""
    try:
        initial_tool, initial_args = _select_initial_tool(question, tools, photo_path)
        initial_content = str(initial_tool.invoke(initial_args))
        tool_calls = [{"name": initial_tool.name, "args": initial_args}]
        tool_results = [{"name": initial_tool.name, "content": initial_content}]

        if photo_path:
            ocr_text = _ocr_photo(photo_path)
            user_content = (
                f"{question}\n\n"
                f"[Texte OCR détecté : {ocr_text or '(aucun texte détecté)'}]\n"
                f"[Une photo utilisateur est disponible au chemin : {photo_path}]\n"
                f"[Résultat de la recherche visuelle préalable :]\n{initial_content}\n"
                "[Réponds avec les étiquettes [Source N | ...] présentes dans ce résultat.]"
            )
        else:
            user_content = (
                f"{question}\n\n"
                f"[Résultat de la recherche préalable avec {initial_tool.name} :]\n"
                f"{initial_content}\n"
                "[Tu peux appeler d'autres outils si nécessaire. Cite chaque affirmation "
                "avec l'étiquette [Source N | ...] exacte du contexte.]"
            )

        result = agent.invoke({
            "messages": [{"role": "user", "content": user_content}]
        })

        messages = result.get("messages", [])
        final = messages[-1].content if messages else ""

        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append({"name": tc.get("name"), "args": tc.get("args")})

            # Conserver aussi les sorties des outils. Elles permettent à l'interface
            # d'afficher les passages, tableaux et images réellement consultés.
            if getattr(msg, "type", None) == "tool":
                tool_results.append({
                    "name": getattr(msg, "name", "outil"),
                    "content": str(getattr(msg, "content", "")),
                })

        if photo_path:
            final = _recover_strong_photo_match(final, initial_content)
        uncited = _find_uncited_sentences(final)

        return {"question": question, "answer": final, "tool_calls": tool_calls,
                "tool_results": tool_results, "uncited_sentences": uncited,
                "ocr_text": ocr_text, "error": None}
    except Exception as e:
        return _empty_result(question, f"[erreur agent] {e}", ocr_text, str(e))


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Les pompes ADH peuvent-elles être utilisées en atmosphère explosive ?"
    print(f"\n>>> Question : {q}\n")
    result = answer(q, groups=["maintenance"])
    print(result["answer"])
    if result["tool_calls"]:
        print("\n=== Outils appelés ===")
        for tc in result["tool_calls"]:
            print(f"- {tc['name']}({tc['args']})")
