# MaintiDoc — partie 1

MaintiDoc est un assistant documentaire multimodal destiné aux techniciens de maintenance. Cette version couvre le pipeline de la partie 1 : chargement d'un PDF, extraction du contenu, indexation, recherche et génération d'une réponse avec références.

Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.

## Fonctionnalités réalisées

- Chargement d'un PDF dans Streamlit.
- Extraction du texte avec PyMuPDF.
- Extraction des tableaux avec `find_tables()`.
- Extraction des images en PNG.
- Génération de descriptions d'images avec BLIP.
- Embeddings textuels avec `BAAI/bge-small-en-v1.5`.
- Embeddings visuels avec CLIP.
- Indexation avec LlamaIndex.
- Stockage vectoriel persistant avec ChromaDB.
- Recherche dans le texte, les tableaux et les descriptions d'images.
- Recherche visuelle par similarité CLIP.
- RAG avec Qwen exécuté via Ollama.
- Réponses accompagnées de références de pages.
- Chargement d'une photo utilisateur, OCR et comparaison avec les images du document.

## Architecture

```text
PDF -> texte/tableaux/images -> extraction -> documents LlamaIndex
                                      |-> embeddings BGE -> ChromaDB
                                      |-> descriptions BLIP
                                      |-> embeddings CLIP -> collection images

Question/photo -> recherche -> contexte sourcé -> Qwen via Ollama
```

## Installation et lancement

À partir de la racine du projet :

```powershell
uv sync
uv run streamlit run app/streamlit_app.py
```

Ouvrir ensuite `http://localhost:8501`.

Pour les réponses générées, Ollama doit être installé et le modèle disponible :

```powershell
ollama serve
ollama pull qwen2.5:7b
```

Dans l'application : charger un PDF, cliquer sur **1. Extraire**, cliquer sur **2. Indexer**, puis poser une question.

Commandes CLI :

```powershell
uv run python -m maintidoc.main extract
uv run python -m maintidoc.main index-llama
uv run python -m maintidoc.main agent "What is the Transformer architecture?"
```

## Vérifications effectuées

Vérifications réalisées le 29 novembre 2026 sur l'état du dépôt :

| Vérification | Résultat |
|---|---|
| Fichiers Python, application et configuration présents | OK |
| PDF dans `data/` | OK — 4 fichiers détectés, signature `%PDF` |
| Fichier `data/extracted.json` lisible | OK |
| Pages extraites | 34 |
| Tableaux extraits | 5 |
| Images extraites | 71 |
| Images avec description | 71/71 |
| Fichiers images référencés présents | OK — 0 fichier manquant |
| Base ChromaDB persistante | OK — `chroma_db/chroma.sqlite3` présente |
| Composants LlamaIndex, CLIP, Streamlit, Ollama et LangChain présents | OK |
| Compilation Python | OK |
| Suite complète de validation | **19/19 contrôles réussis** |

Le rapport détaillé généré par les tests est disponible dans [`TEST_REPORT.md`](TEST_REPORT.md).

## Tests fonctionnels automatisés

La suite couvre les scénarios suivants :

1. Question textuelle sur l'utilisation des pompes ADH en atmosphère explosive.
2. Question tabulaire sur la puissance de la pompe ADH 140.
3. Comparaison de `page6_img0.png` avec les images du manuel.
4. Question absente du PDF sur le mot de passe Wi-Fi de l'usine.
5. Présence d'une référence dans les réponses factuelles.
6. Conservation des pages dans tous les chunks de l'index.
7. Présence et affichabilité des résultats de tableaux et d'images.

Commandes :

```powershell
uv run python -m compileall -q src app tests
uv run python tests/validate_part1.py
uv run python tests/validate_part1.py --live
```

La première commande de validation contrôle les artefacts, l'index, les métadonnées,
le retrieval texte/tableau et CLIP. L'option `--live` ajoute les réponses Qwen via
Ollama et régénère automatiquement `TEST_REPORT.md`.

## Choix technologique et limite connue

L'énoncé propose PGVector/PostgreSQL. Cette version utilise ChromaDB comme base vectorielle persistante. Ce choix doit être expliqué dans le rapport ; si PGVector est exigé strictement, il faudra remplacer la couche ChromaDB par PostgreSQL + PGVector et refaire les tests d'indexation et de récupération.

## Périmètre

Cette version ne comprend pas le fine-tuning, MCP, l'historique des interventions, la création de tickets, la validation humaine, Telegram/Discord, la sécurité avancée ni le déploiement. Ces éléments ne font pas partie de la validation actuelle de la partie 1.
