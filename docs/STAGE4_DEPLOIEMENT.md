# Étape 4 — API, bot Telegram, déploiement et CI

## Objectif

Rendre MaintiDoc utilisable par plusieurs personnes et plusieurs canaux, sans affaiblir
les contrôles des étapes précédentes. Un seul point d'entrée, l'API FastAPI, authentifie
l'utilisateur et applique les règles ; l'interface Streamlit et le bot Telegram n'en sont
que des clients.

```mermaid
flowchart LR
    UI[Streamlit<br/>connexion] -->|JWT| API
    BOT[Bot Telegram] -->|clé du bot + id Telegram → JWT| API
    API[API FastAPI<br/>quotas · limites · propriété des fils] --> WF[Workflow LangGraph<br/>checkpoints SQLite]
    API -->|historique, tickets| MCP
    WF -->|clé de service + utilisateur| MCP[Serveur MCP]
    WF --> OLL[Ollama sur la machine hôte<br/>Qwen2.5 / Qwen2.5-VL]
    MCP --> DB[(Base de maintenance<br/>SQLite)]
```

## Points d'accès

| Méthode | Chemin | Rôle |
|---|---|---|
| POST | `/auth/token` | Connexion (identifiant + mot de passe) → jeton JWT |
| POST | `/auth/telegram` | Réservé au bot : identifiant Telegram associé → jeton (1 h) |
| GET | `/me` | Groupes, équipements autorisés (avec garantie), quota restant |
| POST | `/ask` | Question (+ photo), mode `maintenance` ou `documentation` ; `?stream=true` → progression NDJSON |
| GET | `/history/{equipment_id}` | Historique, via MCP |
| GET | `/tickets/{equipment_id}` | Tickets ouverts, via MCP |
| POST | `/tickets/draft` | Workflow complet avec demande explicite de ticket |
| GET | `/threads/{thread_id}` | Brouillon en attente sur un fil |
| POST | `/tickets/{thread_id}/approve` | Approuve le contenu exact (empreinte `draft_hash`) → création via MCP |
| POST | `/tickets/{thread_id}/cancel` | Refuse le brouillon |
| GET / POST | `/documents`, `/documents/index` | Corpus visible ; ajout d'un PDF et réindexation (groupe `maintenance`) |
| GET | `/evidence-image?path=` | Figure d'un document autorisé |

Documentation interactive : `http://localhost:8080/docs`.

## Règles de sécurité

| Règle | Mise en œuvre |
|---|---|
| Identité issue du jeton seulement | `current_user` lit `sub` dans le JWT signé (HS256, `MAINTIDOC_API_SECRET` ≥ 32 caractères). Aucun champ `user_id` du client n'est lu ; test `test_identity_comes_from_the_token_not_from_the_request`. |
| Mots de passe | Empreinte PBKDF2-SHA256 salée (200 000 itérations), comparaison en temps constant, même durée pour un compte inconnu. 5 échecs en 15 min → blocage (429). |
| Compte désactivé | Le jeton est refusé dès que `users.active = 0`, même avant son expiration. |
| Propriété des fils | Seul l'auteur voit, approuve ou refuse un brouillon. Pour les autres : 404 (l'existence du fil n'est pas révélée). |
| Approbation exacte | L'empreinte envoyée doit correspondre au brouillon ; sinon 409 et aucun ticket. Une seconde approbation renvoie 409. |
| État interne non exposé | Seuls les champs de `PUBLIC_STATE_KEYS` sont renvoyés : ni jeton d'approbation, ni preuves brutes du graphe. |
| Équipements | `/ask` en mode maintenance vérifie le droit de lecture avant de lancer le workflow (403). |
| Quota par utilisateur | 30 demandes par heure (`MAINTIDOC_QUOTA_PER_HOUR`) ; 429 + `Retry-After`. |
| Plafond GPU/CPU | `MAINTIDOC_MAX_CONCURRENT` demandes en même temps (1 par défaut) ; au-delà, 503 + `Retry-After`. |
| Limites d'entrée | Question ≤ 2 000 caractères ; photo PNG/JPEG vérifiée par Pillow, ≤ 8 Mo ; PDF vérifié (`%PDF`), ≤ 50 Mo. |
| Images | `/evidence-image` refuse tout chemin hors de `data/images/` et toute figure d'un document non autorisé. |
| Serveur MCP | En Docker, il exige la clé `MAINTIDOC_MCP_SERVICE_KEY` : seule l'API peut l'appeler au nom d'un utilisateur. Il n'est pas exposé hors du réseau interne. |
| Bot Telegram | Clé de service `MAINTIDOC_BOT_KEY` + table `telegram_links` gérée côté serveur. Compte non associé : refus, avec son identifiant à transmettre à un administrateur. |
| Journal | Événements `auth_*`, `api_ask`, `api_decision`, `api_access_denied`, `quota_exceeded` : métadonnées seulement. |

## Checkpoints persistants

`get_workflow()` utilise un `SqliteSaver` (`data/workflow_checkpoints.db`) au lieu d'`InMemorySaver`.
Un brouillon en attente d'approbation survit à un redémarrage de l'API
(test `test_pending_draft_survives_an_api_restart`).

## Progression en direct

`POST /ask?stream=true` renvoie une ligne JSON par étape terminée du graphe, puis le résultat :

```json
{"type": "step", "node": "retrieve", "label": "Recherche dans la documentation"}
{"type": "step", "node": "get_history", "label": "Consultation de l'historique"}
{"type": "result", "data": {"status": "awaiting_approval", "...": "..."}}
```

L'interface affiche ces étapes dans un bloc de progression ; le bot édite son message « ⏳ … ».

## Bot Telegram

| Commande | Effet |
|---|---|
| `/start`, `/help` | Aide, compte associé, équipement courant |
| `/equipment [ID]` | Liste des équipements autorisés, ou choix de l'équipement courant |
| `/ask <question>` | Question ou incident (un message libre a le même effet) |
| `/analyze` | Explique l'envoi d'une photo ; photo + légende = question |
| `/history`, `/tickets` | Historique et tickets ouverts |
| `/create_ticket <description>` | Brouillon de ticket |
| `/approve`, `/cancel` | Décision sur le brouillon en attente |

Tant qu'un brouillon attend, aucune nouvelle demande n'est lancée dans la conversation.
Dans une conversation de groupe, un autre membre ne peut pas approuver le brouillon d'un
collègue (l'API répond 404).

## Docker Compose

| Service | Rôle | Exposé |
|---|---|---|
| `mcp-server` | Outils MCP (historique, tickets, recherche) | non |
| `api` | API FastAPI | 8080 |
| `streamlit` | Interface (aucun secret) | 8501 |
| `bot` (profil `bot`) | Bot Telegram | non |
| `mlflow` (profil `eval`) | Suivi des évaluations (phase 5) | 5000 |

Ollama n'est pas conteneurisé : il reste installé sur la machine (accès direct au GPU,
modèles déjà téléchargés). Les conteneurs le joignent via `host.docker.internal:11434`
(`extra_hosts: host-gateway`, nécessaire sous Linux) ; l'adresse se change avec
`MAINTIDOC_OLLAMA_URL_DOCKER`.

Une seule image ([`Dockerfile`](../Dockerfile)) : Python 3.13, uv, Tesseract (fr/en),
PyTorch CPU, exécution sans privilèges root. Données, index, journal et modèles sont des
volumes. Le corpus reste ChromaDB (décision de la phase 2), d'où l'absence de Qdrant.

## Intégration continue

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) :

1. **Tests** : toutes les suites (unitaires, intégration MCP, accès, approbation, injection,
   API, bot, interface), hors ligne, sans Ollama ni modèle (`HF_HUB_OFFLINE=1`), avec des
   secrets éphémères générés à chaque exécution.
2. **Audit des dépendances** : [`scripts/audit_deps.py`](../scripts/audit_deps.py) lance
   `pip-audit` sur `uv.lock` ; échec si une vulnérabilité a un correctif publié,
   avertissement sinon.
3. **Recherche de secrets** : `gitleaks` sur tout l'historique Git.
4. **Image Docker** : validation de `docker-compose.yml` et construction de l'image.

## Tests

```powershell
uv run python -m unittest tests.test_api tests.test_telegram_bot tests.test_streamlit_ui -v
```

| Suite | Contenu |
|---|---|
| `test_api` (24) | Jetons (absent, falsifié, expiré), mots de passe, blocage, profil, Telegram, identité, approbation exacte et unique, propriété des fils, redémarrage, droits sur les équipements, mode documentation, progression, MCP, quotas, plafond de concurrence, limites de taille, photo, documents, chemins d'images |
| `test_telegram_bot` (8) | Compte inconnu, équipements, progression puis réponse et brouillon, approbation, refus, autre utilisateur, photo, échappement HTML |
| `test_streamlit_ui` (8) | Connexion, droits, modes, chargement de l'historique, échappement, parcours complet question → approbation → ticket, refus |
