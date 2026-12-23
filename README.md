# MaintiDoc — RAG multimodal et orchestration multi-agent

MaintiDoc est un assistant documentaire multimodal destiné aux techniciens de maintenance. Cette version couvre le pipeline de la partie 1 : chargement d'un PDF, extraction du contenu, indexation, recherche et génération d'une réponse avec références.

Le système ne pilote aucun équipement et ne remplace pas un technicien habilité. L'étape 3 ajoute un workflow multi-agent contrôlé sans modifier le périmètre documentaire de la partie 1.

## Fonctionnalités réalisées

- Corpus décrit par un manifeste versionné [`config/corpus.yaml`](config/corpus.yaml) : identifiant, version, type d'équipement et groupes d'accès de chaque PDF.
- Chargement d'un PDF dans Streamlit (ajouté au manifeste) ; extraction incrémentale (seuls les PDF modifiés sont ré-extraits).
- Extraction du texte avec PyMuPDF.
- Extraction des tableaux avec `find_tables()`.
- Extraction des images en PNG.
- Génération de descriptions d'images avec BLIP.
- Embeddings textuels multilingues avec `BAAI/bge-m3`.
- Embeddings visuels avec CLIP ViT-B/32 ; requêtes texte → image en français grâce à l'encodeur `clip-ViT-B-32-multilingual-v1`.
- Métadonnées sur chaque élément indexé : `document_id`, titre, version, page, `element_id` (`text_9_0`, `table_9_0`, `figure_6_0`), type d'équipement, groupes d'accès.
- Contrôle d'accès documentaire : filtre par groupe dans la requête vectorielle, revérification avant envoi au LLM et avant affichage des images ; refus par défaut sans groupe. Les groupes sont lus côté serveur (base de maintenance, serveur MCP).
- Indexation avec LlamaIndex.
- Stockage vectoriel persistant avec ChromaDB.
- Recherche dans le texte, les tableaux et les descriptions d'images.
- Recherche visuelle par similarité CLIP.
- RAG avec Qwen exécuté via Ollama.
- Citations « document + page + élément », par exemple `[Source 2 | manuel_pompe_adh p.9 table_9_0]`.
- Chargement d'une photo utilisateur, OCR et comparaison avec les images du document.

### Étape 2 — réponses structurées multimodales

- Recherche fusionnée par **Reciprocal Rank Fusion** : sémantique (BGE-M3), lexicale, CLIP texte → figure et CLIP photo → figure ([`retrieval.py`](src/maintidoc/retrieval.py)).
- **Reranking** des 20 meilleurs candidats par `BAAI/bge-reranker-v2-m3` (`MAINTIDOC_RERANKER=none|base|finetuned`).
- **Modèle vision-langage** Qwen2.5-VL via Ollama ([`vlm.py`](src/maintidoc/vlm.py)) : la photo du technicien est décrite (voyants, plaque, texte visible), comparée à la figure retrouvée, sans diagnostic. `qwen2.5vl:3b` par défaut (CPU) ; `MAINTIDOC_VLM_MODEL=qwen2.5vl:7b` avec un GPU.
- **Prompts versionnés** dans [`prompts/`](prompts/) : `answer_v3`, `visual_analysis_v1`, `evidence_check_v2`, `ticket_draft_v2`, `orchestrator_plan_v1` (+ prompts des agents ; les versions précédentes restent pour comparaison). `answer_v3` reçoit le titre du document et l'historique de l'équipement (contexte non citable) ; une consigne d'arrêt du manuel liée au symptôme ouvre toujours la réponse (règle déterministe, `answering.apply_safety_first`).
- **Sortie Pydantic** ([`schemas.py`](src/maintidoc/schemas.py)) : `status` (`answered`, `needs_clarification`, `abstained`), `answer`, `citations` (document, page, élément), `uncertainties`, `clarification_question`, `proposed_action`.
- **Vérification des preuves** ([`answering.py`](src/maintidoc/answering.py)) : le LLM ne cite que des preuves E1…En réellement transmises ; une référence inventée est retirée ; sans citation valide → abstention ; un second appel (`evidence_check_v2`) signale les affirmations non soutenues et les contradictions (`MAINTIDOC_EVIDENCE_LLM_CHECK=0` pour le désactiver).
- **Incertitude** : abstention sans groupe d'accès, pour une demande hors rôle (pilotage, contournement de sécurité) ou sans preuve pertinente ; clarification si la photo est illisible, l'équipement non identifiable ou les sources contradictoires.
- **Traçabilité** : chaque réponse enregistre le modèle, le VLM, les versions de prompts, le reranker, la version d'index, le nombre d'appels au modèle et la latence.

### Étape 3 — workflow agentique contrôlé

- **Graphe LangGraph** ([`workflow/graph.py`](src/maintidoc/workflow/graph.py)) dans l'ordre du cahier des charges : vérification des accès → orchestrateur → recherche → analyse de l'image → historique MCP si utile → réponse puis vérification → clarification ou garantie → tickets ouverts → brouillon → approbation humaine (`interrupt`) → création via MCP.
- **Orchestrateur** : décision du LLM en sortie Pydantic (`RequestPlan` : type de demande, historique, garantie, ticket), avec un routage déterministe de secours.
- **Budgets appliqués par le code** ([`budget.py`](src/maintidoc/budget.py)) : 3 appels MCP, 6 appels au modèle, 60 s de traitement automatique hors attente humaine ; arrêt propre ou repli sans modèle au-delà.
- **Protection contre l'injection** ([`guardrails.py`](src/maintidoc/guardrails.py)) : documents, OCR, texte lu sur la photo et réponses MCP encadrés comme données ; passages suspects mis en quarantaine ; liste fermée d'outils MCP ; aucun outil pour le modèle de réponse.
- **Journal d'audit** ([`audit.py`](src/maintidoc/audit.py)) : métadonnées uniquement (utilisateur, outils, statut, budget, refus, injections) dans `logs/audit.jsonl`.
- Détails : [`docs/STAGE3_WORKFLOW.md`](docs/STAGE3_WORKFLOW.md).

### Étape 4 — API, bot, déploiement

- **API FastAPI** ([`api.py`](src/maintidoc/api.py)) : connexion par mot de passe (empreinte PBKDF2) et jeton JWT ; l'identité vient **uniquement** du jeton. Question avec photo, progression en direct, historique et tickets via MCP, brouillon, approbation liée à l'empreinte exacte, base documentaire. Documentation interactive sur `http://localhost:8080/docs`.
- **Contrôles** : un fil de workflow n'est visible que de son auteur ; quota par utilisateur (30 demandes/heure), plafond de demandes simultanées (GPU/CPU partagé), limites de taille (question, photo, PDF), blocage après 5 échecs de connexion.
- **Checkpoints LangGraph persistants** (SQLite) : un brouillon en attente survit à un redémarrage de l'API.
- **Interface Streamlit** : page de connexion, puis uniquement des appels à l'API.
- **Bot Telegram** ([`telegram_bot.py`](src/maintidoc/telegram_bot.py)) : `/start`, `/equipment`, `/ask`, `/analyze` (photo + légende), `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel` ; seuls les comptes Telegram associés à un utilisateur sont acceptés.
- **Docker Compose** : API, interface, serveur MCP (+ bot et MLflow en option) ; Ollama reste installé sur la machine ; secrets transmis seulement aux services qui en ont besoin ; serveur MCP joignable uniquement par l'API (clé de service).
- **CI GitHub Actions** : tests, audit des dépendances (`pip-audit`), recherche de secrets (`gitleaks`), construction de l'image.
- Détails : [`docs/STAGE4_DEPLOIEMENT.md`](docs/STAGE4_DEPLOIEMENT.md).

## Architecture

```text
config/corpus.yaml -> PDF -> texte/tableaux/images -> nœuds LlamaIndex (+ métadonnées)
                                      |-> embeddings BGE-M3 -> ChromaDB (filtre access__<groupe>)
                                      |-> descriptions BLIP
                                      |-> embeddings CLIP -> collection images

Question/photo -> recherche -> contexte sourcé -> Qwen via Ollama

Streamlit ─┐                     ┌─> workflow LangGraph (checkpoints SQLite) ─> Ollama
           ├─> API FastAPI (JWT) ┤
Telegram ──┘                     └─> serveur MCP (clé de service) ─> base de maintenance
```

## Installation et lancement

### Option A — Docker (de zéro à la démonstration)

Prérequis : Docker Desktop (ou Docker Engine + Compose v2), ~10 Go d'espace disque, et **Ollama installé sur la machine** (il n'est pas dans Docker) :

```powershell
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:3b
ollama serve          # si Ollama ne tourne pas déjà en arrière-plan
```

```powershell
git clone https://github.com/SaraMaktabi/MaintiDoc.git
cd MaintiDoc
Copy-Item .env.example .env
# Générer une valeur par secret (4 fois) et les coller dans .env :
#   MAINTIDOC_APPROVAL_SECRET, MAINTIDOC_API_SECRET, MAINTIDOC_BOT_KEY, MAINTIDOC_MCP_SERVICE_KEY
python -c "import secrets; print(secrets.token_urlsafe(48))"
# Mot de passe des comptes de démonstration, et délai adapté à un CPU :
#   MAINTIDOC_DEMO_PASSWORD=...      MAINTIDOC_BUDGET_SECONDS=900

docker compose up -d --build        # api, interface, serveur MCP
docker compose ps                   # attendre « healthy »
```

Les conteneurs joignent l'Ollama de la machine via `host.docker.internal:11434`. Sous Linux, Ollama doit écouter sur toutes les interfaces (`OLLAMA_HOST=0.0.0.0 ollama serve`) ; une autre adresse se règle avec `MAINTIDOC_OLLAMA_URL_DOCKER` dans `.env`.

Le corpus (`data/`) et l'index (`chroma_db/`) sont montés depuis le dossier du projet. S'ils sont absents :

```powershell
docker compose exec api python -m maintidoc.main extract
docker compose exec api python -m maintidoc.main index
```

Puis :

- interface : `http://localhost:8501` (se connecter avec `tech-demo` et le mot de passe choisi) ;
- API et documentation : `http://localhost:8080/docs`.

Les modèles Hugging Face (BGE-M3, CLIP, BLIP, reranker, ~5 Go) sont téléchargés au premier usage dans le volume `models`. Ollama tournant sur la machine, il utilise directement sa carte graphique si elle est disponible.

**Bot Telegram** (optionnel) :

1. créer un bot avec [@BotFather](https://t.me/BotFather) et copier son jeton dans `.env` (`TELEGRAM_BOT_TOKEN=...`) ;
2. associer votre compte Telegram (envoyez `/start` au bot pour connaître votre identifiant) :
   `docker compose exec api python -m maintidoc.main link-telegram <telegram_id> tech-demo` ;
3. `docker compose --profile bot up -d`.

### Option B — installation locale (développement)

À partir de la racine du projet :

```powershell
uv sync

# Secret de signature des approbations (obligatoire, jamais commité)
Copy-Item .env.example .env
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
# -> coller la valeur dans .env : MAINTIDOC_APPROVAL_SECRET=...

uv run python -m maintidoc.main extract   # si data/extracted.json est absent
uv run python -m maintidoc.main index     # reconstruit chroma_db/ (non versionné)

# Étape 4 : compléter .env (MAINTIDOC_API_SECRET, MAINTIDOC_DEMO_PASSWORD, voir .env.example)
uv run python -m maintidoc.main api       # terminal 1 : API sur http://localhost:8080
uv run streamlit run app/streamlit_app.py # terminal 2 : interface (appelle l'API)
uv run python -m maintidoc.main bot       # optionnel : bot Telegram (TELEGRAM_BOT_TOKEN, MAINTIDOC_BOT_KEY)
```

Le serveur MCP est démarré automatiquement par l'API au premier appel.

`chroma_db/` n'est plus suivi par Git : l'index est régénéré localement avec la commande `index`.

Ouvrir ensuite `http://localhost:8501`.

Pour les réponses générées, Ollama doit être installé et le modèle disponible :

```powershell
ollama serve
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:3b      # analyse des photos (étape 2)
```

Le reranker `BAAI/bge-reranker-v2-m3` (≈ 2,2 Go) est téléchargé depuis Hugging Face au premier usage.

Dans l'application : se connecter, choisir le mode et l'équipement, poser une question (photo jointe avec le bouton +). La page **Base documentaire** permet d'ajouter un PDF puis de reconstruire l'index (groupe `maintenance`).

Utilisateurs de démonstration : `tech-demo` (groupes `maintenance`, `lecture` ; deux pompes), `readonly-demo` (`lecture` ; une pompe, consultation seule), `no-access-demo` (aucun groupe : aucun document visible). Leur mot de passe initial est `MAINTIDOC_DEMO_PASSWORD` ; le changer avec `uv run python -m maintidoc.main set-password <utilisateur>`.

Commandes CLI :

```powershell
uv run python -m maintidoc.main extract            # --force pour tout ré-extraire
uv run python -m maintidoc.main index
uv run python -m maintidoc.main ask "Quelle est la puissance de la pompe ADH 140 ?"        # réponse structurée
uv run python -m maintidoc.main ask-photo "Que montre cette photo ?" data/raw/user_photo.png
uv run python -m maintidoc.main rag "Quelle est la puissance de la pompe ADH 140 ?"        # RAG simple de référence
uv run python -m maintidoc.main agent "Quelle est la puissance de la pompe ADH 140 ?"
uv run python -m maintidoc.main agent --user no-access-demo "Puissance ADH 140 ?"   # refusé
uv run python -m maintidoc.test_retrieval           # aperçu des éléments retrouvés
uv run python -m maintidoc.main set-password tech-demo
uv run python -m maintidoc.main link-telegram 123456789 tech-demo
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
3. Comparaison de `data/images/manuel_pompe_adh/page6_img0.png` avec les images du manuel.
4. Question absente du PDF sur le mot de passe Wi-Fi de l'usine.
5. Présence d'une référence dans les réponses factuelles.
6. Conservation des pages dans tous les chunks de l'index.
7. Présence et affichabilité des résultats de tableaux et d'images.
8. Métadonnées complètes sur chaque élément indexé (document, version, page, élément, équipement, groupes).
9. Refus d'accès : aucun élément retourné sans groupe ou pour un groupe non autorisé.

Tests unitaires de la phase 1 (manifeste, filtre d'accès, citations, refus côté serveur MCP) :

```powershell
uv run python -m unittest tests.test_phase1 -v
```

Phase 2 : tests unitaires (sans modèle) et validation réelle (Ollama + VLM + reranker) :

```powershell
uv run python -m unittest tests.test_phase2 -v
uv run python tests/validate_phase2.py      # écrit PHASE2_TEST_REPORT.md
```

Commandes :

```powershell
uv run python -m compileall -q src app tests
uv run python tests/validate_part1.py
uv run python tests/validate_part1.py --live
```

La première commande de validation contrôle les artefacts, l'index, les métadonnées,
le contrôle d'accès, le retrieval texte/tableau et CLIP, puis régénère `TEST_REPORT.md`.
L'option `--live` ajoute les réponses Qwen via Ollama.

## Choix technologique et limite connue

L'énoncé propose PGVector/PostgreSQL (Partie I) et la feuille de route Qdrant. Cette version utilise ChromaDB comme base vectorielle persistante. Tout l'accès à la base passe par [`vector_store.py`](src/maintidoc/vector_store.py) : migrer vers Qdrant ou PGVector ne demande de réécrire que ce module.

## Périmètre

Étape 3 réalisée : graphe LangGraph complet, orchestrateur LLM avec repli déterministe, serveur et client MCP (Streamable HTTP, `stdio` pour les tests), historique et tickets ouverts, brouillon et interruption pour approbation humaine, jeton lié à l'utilisateur et au contenu exact, permissions serveur et idempotence, budgets, protection contre l'injection et journal d'audit. Conception : [`docs/STAGE3_WORKFLOW.md`](docs/STAGE3_WORKFLOW.md).

Tests de l'étape 3 (sans Ollama) :

```powershell
uv run python -m unittest tests.test_phase3 tests.test_stage3 tests.test_streamlit_ui -v
```

Démonstration CLI :

```powershell
uv run python -m maintidoc.main workflow "La pompe vibre anormalement, que dois-je vérifier ?" --reject
uv run python scripts/demo_stage3.py --approve
```

Étape 4 réalisée : API FastAPI, interface et bot Telegram clients de l'API, Docker Compose, CI. Conception : [`docs/STAGE4_DEPLOIEMENT.md`](docs/STAGE4_DEPLOIEMENT.md).

Tous les tests (sans Ollama ni modèle, comme en CI) :

```powershell
uv run python -m unittest tests.test_phase1 tests.test_phase2 tests.test_phase3 tests.test_stage3 tests.test_api tests.test_telegram_bot tests.test_streamlit_ui
uv run python scripts/audit_deps.py         # vulnérabilités connues des dépendances
```

Le fine-tuning du reranker et l'évaluation (phase 5, avec le corpus complet) restent à faire.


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
