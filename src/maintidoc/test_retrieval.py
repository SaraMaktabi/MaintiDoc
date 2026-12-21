# src/maintidoc/test_retrieval.py
"""
Test rapide de retrieval — sans LLM, sans agent.
Affiche les éléments retournés (avec leur citation) pour quelques questions.

    uv run python -m maintidoc.test_retrieval
"""
from maintidoc import vector_store
from maintidoc.rag import citation_label, retrieve


QUESTIONS = [
    "Les pompes ADH peuvent-elles être utilisées en atmosphère explosive ?",
    "Quelle est la puissance de la pompe ADH 140 ?",
    "Quelles sont les causes de vibrations anormales de la pompe ?",
    "Quand faut-il remplacer le joint statique ?",
    "Comment démonter le corps de pompe ?",
]
GROUPS = ["maintenance"]


def main():
    print(f"Collection texte : {vector_store.text_collection().count()} éléments\n")
    for q in QUESTIONS:
        print(f"\n{'=' * 70}\nQuestion : {q}\n{'=' * 70}")
        for hit in retrieve(q, groups=GROUPS)[:5]:
            text = hit["text"][:160].replace("\n", " ")
            print(f"  [{citation_label(hit['metadata'])}] ({hit['origin']}) {text}…")

    print("\n\n# Recherche visuelle CLIP (requêtes en français)")
    for q in ["vue en coupe d'une pompe centrifuge", "roue de pompe"]:
        hits = vector_store.query_images(vector_store.embed_clip_text(q), groups=GROUPS, n=3)
        print(f"\nRequête CLIP : {q}")
        for hit in hits:
            print(f"  [{citation_label(hit['metadata'])}] dist={hit['distance']:.4f}")


if __name__ == "__main__":
    main()
