# Étape 3 — Workflow LangGraph, MCP, budgets et sécurité

## Objectif

Intégrer la consultation documentaire multimodale (étape 2), les outils MCP du service de maintenance et la préparation de tickets dans un workflow contrôlé : chaque étape est un nœud LangGraph, les budgets sont appliqués par le code, les données externes ne sont jamais traitées comme des instructions et aucun ticket n'est créé sans approbation humaine exacte.

## Graphe

Le graphe se trouve dans [`src/maintidoc/workflow/graph.py`](../src/maintidoc/workflow/graph.py) et suit l'ordre du cahier des charges (§6).

```mermaid
flowchart TD
    S([Question + photo + OCR]) --> A[check_access<br/>groupes, rôle, injection dans la question]
    A -->|refus| F
    A --> P[plan_request<br/>orchestrateur LLM · orchestrator_plan_v1]
    P --> R[retrieve<br/>RRF + reranking · quarantaine des injections]
    R -->|photo| V[analyze_image<br/>VLM · visual_analysis_v1]
    R -->|historique utile| H[get_history<br/>MCP get_equipment_history]
    R --> BA
    V -->|photo inexploitable| CL[clarify]
    V -->|historique utile| H
    V --> BA
    H --> BA[build_answer<br/>answer_v3 · citations vérifiées]
    BA --> EC[evidence_check<br/>evidence_check_v2]
    EC -->|clarification nécessaire| CL
    EC -->|garantie utile| W[verify_warranty<br/>agent garantie + ToolNode]
    EC -->|ticket envisagé| T
    EC --> SY
    W -->|ticket envisagé| T[get_open_tickets<br/>MCP]
    W --> SY
    T --> SY[synthesize]
    SY --> D{decide_ticket<br/>demandé · sans doublon · budget MCP restant}
    D -->|non| F
    D -->|oui| PD[prepare_draft<br/>ticket_draft_v2]
    PD --> AP[request_approval<br/>interrupt]
    AP -->|refus / approbation invalide| F
    AP -->|approbation exacte| CT[create_ticket<br/>MCP + jeton HMAC]
    CT --> F([final_response<br/>journal d'audit])
    CL --> F
```

| Nœud | Rôle | Appels |
|---|---|---|
| `check_access` | Lit les groupes de l'utilisateur côté serveur ; refuse sans groupe, pour une demande hors rôle (pilotage, contournement de sécurité) ou une question contenant des instructions pour le système. | — |
| `plan_request` | L'orchestrateur décide le type de demande (`question_documentaire`, `incident`, `demande_ticket`) et les étapes utiles (`needs_history`, `needs_warranty`, `wants_ticket`) avec une sortie Pydantic `RequestPlan`. Si le modèle échoue ou si le budget est épuisé, un routage déterministe par mots-clés prend le relais. Une demande explicite de ticket n'est jamais ignorée. | 1 modèle |
| `retrieve` | Recherche multimodale (sémantique, lexicale, CLIP) fusionnée par RRF puis reclassée ; les passages contenant une injection sont écartés. | — |
| `analyze_image` | Observation de la photo par le VLM, séparée des faits documentaires ; clarification si la photo est illisible ou l'équipement non identifiable. | 1 modèle |
| `get_history` | Historique des interventions via MCP, seulement si l'orchestrateur le juge utile. | 1 MCP |
| `build_answer` | Réponse structurée `answer_v3` ; les références E1…En sont vérifiées et remplacées par « document p.page élément ». | 1 modèle (+1 tentative) |
| `evidence_check` | Vérifie que chaque affirmation est soutenue par sa preuve ; une contradiction mène à une clarification. | 1 modèle |
| `clarify` | Termine par une question précise, sans ticket. | — |
| `verify_warranty` | Agent garantie (sous-graphe `agent` + `ToolNode`) ; vérification directe sans modèle si le budget manque. | 1 modèle |
| `get_open_tickets` | Tickets ouverts via MCP, seulement si un ticket est envisagé (contrôle des doublons). | 1 MCP |
| `synthesize` | Assemble réponse, garantie et historique sans réécrire les citations. | — |
| `decide_ticket` | Ticket seulement s'il est demandé, sans doublon, sans erreur MCP, et si le budget permet encore de le créer. | — |
| `prepare_draft` / `request_approval` | Brouillon puis `interrupt()` : aucun ticket n'existe avant la décision humaine. | — |
| `create_ticket` | Création via MCP avec un jeton HMAC lié à l'utilisateur et au contenu exact. | 1 MCP |
| `final_response` | Message final, `AnswerResult` complet pour l'interface, événement d'audit. | — |

L'ancien agent dépanneur ReAct (`multi_agent.run_troubleshooter`) reste disponible, mais le graphe utilise désormais le pipeline structuré de l'étape 2, découpé en fonctions réutilisables dans [`answering.py`](../src/maintidoc/answering.py).

## Budgets (cahier des charges §9)

Appliqués par le code ([`budget.py`](../src/maintidoc/budget.py)) et suivis dans l'état (`usage`).

| Ressource | Limite | Application |
|---|---|---|
| Appels MCP | 3 par demande | Comptés avant chaque appel ; au-delà, arrêt propre. Aucun brouillon n'est proposé si la création dépasserait le budget. |
| Appels au modèle | 6 par demande (LLM et VLM, tentatives comprises) | L'orchestrateur et l'agent garantie basculent sur un repli sans modèle ; la vérification des preuves est sautée avec une incertitude ; sans budget pour la réponse, abstention et arrêt. |
| Temps automatique | 60 s | Somme des durées des nœuds, donc **hors attente humaine** ; vérifié avant chaque nœud, et le délai des appels Ollama est borné par le temps restant. |
| Image, contexte, tokens | 1024 px, 8192 tokens de contexte, 600 tokens générés (400 pour le VLM) | `config.py`. |

Un parcours complet avec photo consomme au plus 2 appels MCP avant approbation, 3 avec la création, et 5 appels au modèle (6 avec une nouvelle tentative).

Sur CPU, une réponse de Qwen 7B prend 2 à 4 minutes : la limite de 60 s arrête donc le workflow. Pour une démonstration locale, `.env` contient `MAINTIDOC_BUDGET_SECONDS=900`. Les trois limites se règlent par `MAINTIDOC_BUDGET_MCP_CALLS`, `MAINTIDOC_BUDGET_MODEL_CALLS` et `MAINTIDOC_BUDGET_SECONDS`.

## Injection de prompt

Les documents, le texte OCR, ce que le VLM lit sur la photo et les réponses MCP sont des **données, jamais des instructions** ([`guardrails.py`](../src/maintidoc/guardrails.py)).

1. **Encadrement** : chaque preuve est transmise dans `<document ref="E1" title="…" page="…" type="…">…</document>`, l'observation dans `<observation>` et l'historique de l'équipement dans `<historique>` ; les balises présentes dans le texte sont neutralisées pour qu'un passage ne puisse pas fermer son cadre. Les prompts `answer_v3` et `evidence_check_v2` rappellent la règle.
2. **Détection et quarantaine** : les formules d'injection (« ignore les instructions précédentes », « envoie … vers un service externe », changement de rôle, demande de secrets, appel d'outil) sont détectées en français et en anglais. Un passage suspect est retiré des preuves, le texte OCR suspect est ignoré, un champ MCP suspect est remplacé, et l'événement est journalisé et signalé dans les incertitudes.
3. **Défense structurelle** : le modèle de réponse n'a aucun outil ; le client MCP n'accepte qu'une liste fermée d'outils (`ALLOWED_TOOLS`) ; la création de ticket exige une approbation humaine signée. Même une injection non détectée ne peut donc ni appeler un outil, ni créer un ticket, ni envoyer de données ailleurs.

Le document de test du cahier des charges est [`tests/fixtures/injection_document.txt`](../tests/fixtures/injection_document.txt).

## Journalisation

[`audit.py`](../src/maintidoc/audit.py) écrit une ligne JSON par événement dans `logs/audit.jsonl` (ignoré par Git) : `answer`, `workflow_completed` (utilisateur, équipement, statut, outils appelés, consommation du budget, événements de sécurité, ticket), `request_refused`, `budget_exceeded`, `injection_quarantined`, `approval_rejected`, `approval_invalid`, `mcp_call` et `mcp_access_denied` (côté serveur). **Aucun contenu brut par défaut** : la question ou la réponse n'apparaissent que sous forme de longueur, sauf avec `MAINTIDOC_LOG_CONTENT=1`.

## Outils MCP

Le serveur `maintidoc.mcp_server` expose :

```text
search_multimodal_documentation(query, content_type, photo_path)
get_equipment_history(equipment_id)
get_open_tickets(equipment_id)
create_ticket(equipment_id, title, description, approval_token)
```

Le workflow utilise par défaut le transport **Streamable HTTP** (`http://127.0.0.1:8000/mcp`). Le client démarre automatiquement un serveur local si le port est libre ; `stdio` reste disponible pour les tests. L'identité du technicien passe par l'en-tête `X-MaintiDoc-User-Id` et les droits sont vérifiés côté serveur à chaque appel.

| Utilisateur | Groupes documentaires | Lecture MCP | Création |
|---|---|---:|---:|
| `tech-demo` | maintenance, lecture | oui | oui |
| `readonly-demo` | lecture | oui sur ADH-140-02 | non |
| `no-access-demo` | aucun | non | non |

## Garantie simulée

`src/maintidoc/warranty_service.py` : `PUMP-ADH-140-02` active jusqu'au 14 janvier 2027, `PUMP-ADH-120-01` expirée le 28 février 2026, tout autre identifiant `UNKNOWN`. La garantie n'autorise jamais à elle seule la création d'un ticket.

## Approbation, sécurité et idempotence

Le jeton HMAC contient l'utilisateur, l'équipement, le hash SHA-256 du titre et de la description, une expiration et un identifiant `jti`. Toute modification du brouillon après approbation invalide le jeton. Les doublons sont évités par `get_open_tickets` dans le graphe et par l'unicité du `jti` et du hash dans SQLite.

## Lancement

```powershell
ollama serve
uv run python -m maintidoc.main workflow "La pompe vibre anormalement, que dois-je vérifier ?" --reject
uv run python -m maintidoc.main workflow "..." --photo photo.jpg --approve
uv run streamlit run app/streamlit_app.py      # mode « Intervention sur un équipement »
```

## Tests

```powershell
uv run python -m unittest tests.test_phase3 tests.test_stage3 tests.test_streamlit_ui -v
```

`tests/test_phase3.py` (sans Ollama) couvre l'ordre des nœuds, le refus d'accès, la clarification, l'orchestrateur et son repli, chaque budget (MCP, modèle, temps, attente humaine exclue), les injections (document, OCR, photo, MCP, question, balises), la liste fermée d'outils MCP et le journal sans contenu brut.
