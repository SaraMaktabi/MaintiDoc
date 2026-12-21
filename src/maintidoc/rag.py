# src/maintidoc/rag.py
"""
RAG simple : question -> Chroma (par type) -> prompt -> Qwen via Ollama.
Pas d'agent, pas de LangChain. Sert de baseline avant l'agentique.
"""
import json
import re
import urllib.request

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from maintidoc.config import (
    CHROMA_DIR, COLLECTION_TEXT,
    EMBED_MODEL_TEXT, LLM_MODEL, OLLAMA_URL,
)


# ---------- Retrieval ----------

STOPWORDS = frozenset("""
a au aux avec ce ces cette dans de des du elle elles en est et être il ils la le les leur
lors mais ne ni non nos notre ou où par pas peut peuvent plus pour qu que quel quelle
quelles quels qui sa se ses si son sont sur ta te tes un une vos votre comment
combien faut doit dois quoi quand nous vous on y a-t-il est-ce ceci cela ça
the of and to in is are for on with what which how when does do can be by an or at
""".split())

RRF_K = 60  # constante usuelle de Reciprocal Rank Fusion


def _query_tokens(question: str) -> list[str]:
    """Mots significatifs de la question.

    Les mots vides sont ignorés ; les références contenant un chiffre (``140``,
    ``ADH140``) sont gardées même courtes car elles sont très discriminantes.
    """
    tokens = []
    for raw in re.findall(r"\w+", question.lower(), flags=re.UNICODE):
        has_digit = any(ch.isdigit() for ch in raw)
        if has_digit or (len(raw) >= 3 and raw not in STOPWORDS):
            tokens.append(raw)
    return list(dict.fromkeys(tokens))


def _lexical_score(tokens: list[str], document: str) -> float:
    """Score lexical : mots trouvés en mot entier, références chiffrées comptées double."""
    lowered = document.lower()
    score = 0.0
    for token in tokens:
        if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", lowered):
            score += 2.0 if any(ch.isdigit() for ch in token) else 1.0
    return score


def _query_by_type(coll, question: str, content_type: str, n: int) -> list[dict]:
    """Recherche hybride sémantique + lexicale fusionnée par rangs (RRF).

    La partie lexicale aide pour les références techniques (``ADH 140``) que
    l'embedding seul peut classer derrière un autre passage. Chaque hit garde
    sa vraie distance sémantique (``None`` s'il n'a été trouvé que lexicalement)
    et son origine (``semantic``, ``lexical`` ou ``both``).
    """
    semantic_hits: list[dict] = []
    try:
        res = coll.query(
            query_texts=[question],
            n_results=n,
            where={"content_type": content_type},
        )
        if res["ids"] and res["ids"][0]:
            for i in range(len(res["ids"][0])):
                semantic_hits.append({
                    "id": res["ids"][0][i],
                    "distance": res["distances"][0][i],
                    "metadata": res["metadatas"][0][i] or {},
                    "text": res["documents"][0][i] or "",
                    "content_type": content_type,
                })
    except Exception as e:
        print(f"[warn] query {content_type}: {e}")

    tokens = _query_tokens(question)
    lexical_hits: list[tuple[float, dict]] = []
    if tokens:
        try:
            # NB : parcours complet de la collection ; acceptable pour un corpus
            # réduit, à remplacer par un index BM25 avec le corpus complet.
            rows = coll.get(
                where={"content_type": content_type},
                include=["documents", "metadatas"],
            )
            for doc_id, document, metadata in zip(
                rows.get("ids", []), rows.get("documents", []), rows.get("metadatas", [])
            ):
                score = _lexical_score(tokens, document or "")
                if score > 0:
                    lexical_hits.append((score, {
                        "id": doc_id,
                        "distance": None,
                        "metadata": metadata or {},
                        "text": document or "",
                        "content_type": content_type,
                    }))
        except Exception as e:
            print(f"[warn] lexical query {content_type}: {e}")
    lexical_hits.sort(key=lambda item: item[0], reverse=True)
    lexical_hits = lexical_hits[: max(n, 5)]

    fused: dict[str, dict] = {}
    scores: dict[str, float] = {}
    lexical_scores = {hit["id"]: score for score, hit in lexical_hits}
    for rank, hit in enumerate(semantic_hits):
        fused[hit["id"]] = {**hit, "origin": "semantic"}
        scores[hit["id"]] = 1.0 / (RRF_K + rank + 1)
    for rank, (_, hit) in enumerate(lexical_hits):
        if hit["id"] in fused:
            fused[hit["id"]]["origin"] = "both"
        else:
            fused[hit["id"]] = {**hit, "origin": "lexical"}
        scores[hit["id"]] = scores.get(hit["id"], 0.0) + 1.0 / (RRF_K + rank + 1)

    # Égalité RRF : le passage qui contient le plus de termes exacts passe devant.
    ranked = sorted(
        fused.values(),
        key=lambda h: (scores[h["id"]], lexical_scores.get(h["id"], 0.0)),
        reverse=True,
    )
    for hit in ranked:
        hit["score"] = round(scores[hit["id"]], 5)
    return ranked[:n]


def retrieve(question: str, n_text: int = 6, n_table: int = 2, n_img: int = 2) -> list[dict]:
    """Récupère les passages pertinents dans les 3 types de contenu."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL_TEXT)
    coll = client.get_collection(COLLECTION_TEXT, embedding_function=embed_fn)

    hits = []
    hits += _query_by_type(coll, question, "text", n_text)
    hits += _query_by_type(coll, question, "table", n_table)
    hits += _query_by_type(coll, question, "image_description", n_img)
    return hits


# ---------- Construction du prompt ----------

def format_context(hits: list[dict]) -> str:
    """Formate les hits en un contexte lisible avec identifiants de source."""
    if not hits:
        return "(aucun passage trouvé)"

    blocks = []
    for i, h in enumerate(hits, start=1):
        page = h["metadata"].get("page", "?")
        ctype = h["content_type"]
        blocks.append(f"[Source {i} | {ctype} | page {page}]\n{h['text'][:900]}")
    return "\n\n---\n\n".join(blocks)


SYSTEM_PROMPT = """Tu es MaintiDoc, un assistant documentaire pour techniciens de maintenance.
Tu réponds UNIQUEMENT à partir du contexte fourni ci-dessous.
Si le contexte ne contient pas l'information, tu dis clairement « Je ne trouve pas cette information dans le document. »
Tu cites tes sources sous la forme [Source N] après chaque affirmation importante.
Tu réponds en français, de façon concise et technique.
Tu ne pilotes aucun équipement et tu ne remplaces pas un technicien habilité.
"""


def build_prompt(question: str, context: str) -> str:
    return f"""{SYSTEM_PROMPT}

### Contexte
{context}

### Question
{question}

### Réponse
"""


# ---------- Appel Ollama ----------

def call_ollama(prompt: str, model: str = LLM_MODEL, url: str = OLLAMA_URL,
                temperature: float = 0.1) -> str:
    """Appel direct à l'API Ollama /api/generate (pas de dépendance au SDK)."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": 4096},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


# ---------- Pipeline complet ----------

def answer(question: str) -> dict:
    hits = retrieve(question)
    context = format_context(hits)
    prompt = build_prompt(question, context)
    response = call_ollama(prompt)
    return {
        "question": question,
        "answer": response,
        "sources": hits,
    }


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Les pompes ADH peuvent-elles être utilisées en atmosphère explosive ?"
    print(f"\n>>> Question : {q}\n")
    result = answer(q)
    print(result["answer"])
    print("\n--- Sources ---")
    for i, h in enumerate(result["sources"], start=1):
        print(
            f"[{i}] {h['content_type']} page {h['metadata'].get('page')} "
            f"({h['origin']}, score={h['score']}, id={h['id']})"
        )
