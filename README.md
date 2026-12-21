# MaintiDoc — RAG multimodal et orchestration multi-agent

MaintiDoc est un assistant documentaire multimodal destiné aux techniciens de maintenance. Cette version couvre le pipeline de la partie 1 : chargement d'un PDF, extraction du contenu, indexation, recherche et génération d'une réponse avec références.

Le système ne pilote aucun équipement et ne remplace pas un technicien habilité. L'étape 3 ajoute un workflow multi-agent contrôlé sans modifier le périmètre documentaire de la partie 1.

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

# Secret de signature des approbations (obligatoire, jamais commité)
Copy-Item .env.example .env
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
# -> coller la valeur dans .env : MAINTIDOC_APPROVAL_SECRET=...

uv run python -m maintidoc.main extract   # si data/extracted.json est absent
uv run python -m maintidoc.main index     # reconstruit chroma_db/ (non versionné)
uv run streamlit run app/streamlit_app.py
```

`chroma_db/` n'est plus suivi par Git : l'index est régénéré localement avec la commande `index`.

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
uv run python -m maintidoc.main index
uv run python -m maintidoc.main agent "Quelle est la puissance de la pompe ADH 140 ?"
```

## Vérifications effectuées

Vérifications relancées le 10 décembre 2026 sur l'état du dépôt :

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
| Suite standard de validation | **12/12 contrôles réussis** |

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

La partie 1 reste disponible telle quelle. L'étape 3 ajoute maintenant :

- un orchestrateur LangGraph et deux sous-graphes spécialisés ;
- un agent dépanneur qui utilise le RAG multimodal comme outil ;
- un agent vérificateur de garantie avec son propre ToolNode ;
- un serveur et un client MCP en Streamable HTTP, avec `stdio` pour les tests ;
- quatre outils MCP, dont la recherche documentaire multimodale ;
- la consultation de l'historique et des tickets ouverts ;
- la génération d'un brouillon de ticket ;
- une interruption pour approbation humaine ;
- un jeton lié à l'utilisateur et au contenu exact ;
- les permissions serveur et l'idempotence.

La conception détaillée se trouve dans [`docs/STAGE3_WORKFLOW.md`](docs/STAGE3_WORKFLOW.md).

Tests de l'étape 3 :

```powershell
uv run python -m unittest tests.test_stage3 tests.test_streamlit_ui -v
```

Rapport : [`STAGE3_TEST_REPORT.md`](STAGE3_TEST_REPORT.md).

Démonstration CLI complète :

```powershell
uv run python scripts/demo_stage3.py --approve
```

Le fine-tuning, Telegram/Discord et le déploiement restent hors du périmètre actuel.


1. Question sur le texte
Les pompes ADH peuvent-elles être utilisées dans des atmosphères explosives ?
Résultat attendu : non, avec une référence à la page 4.


2. Question sur un tableau technique
Quelle est la puissance en kW de la pompe ADH 140 ?
Résultat attendu : 3,0 kW, avec le tableau de la page 9.


3. Question sur le calendrier de maintenance
À quelle fréquence faut-il nettoyer l’intérieur de la pompe et remplacer le joint rotatif ?
Résultat attendu :
- nettoyage intérieur : toutes les 5 000 heures ;
- remplacement du joint rotatif : toutes les 10 000 heures ;
- référence au tableau de la page 20.


5. Question avec une image

Compare cette photo aux images du manuel. Quelle est l’image correspondante et à quelle page se trouve-t-elle ?
Résultat attendu : correspondance avec l’image de la page 6, affichage de l’image et référence [Source 1].
