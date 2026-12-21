# Étape 3 — Orchestration multi-agent LangGraph et MCP

## Objectif

Le RAG multimodal de la partie 1 reste la source documentaire. L'étape 3 ajoute un orchestrateur, deux agents spécialisés, un service MCP et une interruption humaine obligatoire avant toute création de ticket.

## Architecture réalisée

```mermaid
flowchart TD
    A[Question + photo éventuelle] --> O1[Orchestrateur : plan]
    O1 --> D[Agent dépanneur]
    D --> TD[ToolNode]
    TD -->|Streamable HTTP| MCP[Serveur MCP]
    MCP --> RAG[RAG multimodal]
    RAG --> DB[(ChromaDB texte + images)]
    D <--> L1[Qwen via Ollama]

    D --> G[Agent vérificateur de garantie]
    G --> TG[ToolNode]
    TG --> W[Outil de garantie simulé]
    G <--> L2[Qwen via Ollama]

    G --> H[get_equipment_history via MCP]
    H --> T[get_open_tickets via MCP]
    T --> O2[Orchestrateur : synthèse]
    O2 --> X{Ticket nécessaire et sans doublon ?}
    X -->|Non| F[Réponse finale]
    X -->|Oui| B[Brouillon]
    B --> I[Interrupt : validation humaine]
    I -->|Refus / validation invalide| F
    I -->|Approbation exacte| C[create_ticket via MCP]
    C --> F
```

Le graphe principal se trouve dans `src/maintidoc/workflow/graph.py`. Les sous-graphes des spécialistes se trouvent dans `src/maintidoc/multi_agent.py`. Chacun contient explicitement un nœud `agent` et un vrai `ToolNode`.

## Enchaînement des agents

1. L'orchestrateur prépare le plan et transmet la demande à l'agent dépanneur.
2. Le dépanneur choisit le type de recherche (`text`, `table`, `image` ou `photo`). Son ToolNode appelle `search_multimodal_documentation` sur le serveur MCP.
3. Le serveur interroge le RAG multimodal existant et renvoie les passages avec pages, tableaux ou chemins d'images.
4. Qwen formule un diagnostic uniquement depuis ces preuves.
5. L'agent garantie appelle `verify_equipment_warranty` via son ToolNode et résume le contrat simulé.
6. Le workflow consulte ensuite l'historique et les tickets ouverts par MCP.
7. L'orchestrateur assemble les sorties sans réécrire le diagnostic, afin de conserver exactement les références. Un brouillon n'est produit que pour un incident sans ticket ouvert.
8. `interrupt()` suspend le graphe. `create_ticket` n'est appelé qu'après une approbation humaine liée à l'utilisateur et au contenu exact.

Le premier routage d'outil des spécialistes est déterministe afin d'éviter une génération LLM inutile. Le LLM intervient ensuite pour synthétiser la preuve retournée. Cette optimisation conserve le ToolNode et réduit le temps de réponse avec un modèle local sur CPU.

## Outils MCP

Le serveur `maintidoc.mcp_server` expose :

```text
search_multimodal_documentation(query, content_type, photo_path)
get_equipment_history(equipment_id)
get_open_tickets(equipment_id)
create_ticket(equipment_id, title, description, approval_token)
```

Le workflow utilise par défaut le transport MCP **Streamable HTTP** à l'adresse `http://127.0.0.1:8000/mcp`. Le client démarre automatiquement un serveur local caché si le port est libre. Le transport `stdio` reste disponible pour les tests et le dépannage.

Variables utiles :

```text
MAINTIDOC_MCP_TRANSPORT=streamable-http
MAINTIDOC_MCP_URL=http://127.0.0.1:8000/mcp
MAINTIDOC_MCP_HOST=127.0.0.1
MAINTIDOC_MCP_PORT=8000
```

L'identité du technicien est transmise par l'en-tête `X-MaintiDoc-User-Id`. Le serveur contrôle les droits dans SQLite.

| Utilisateur | Lecture | Création |
|---|---:|---:|
| `tech-demo` | oui | oui |
| `readonly-demo` | oui sur ADH-140-02 | non |
| `no-access-demo` | non | non |

## Garantie simulée

`src/maintidoc/warranty_service.py` simule un outil de vérification :

- `PUMP-ADH-140-02` : garantie active jusqu'au 14 janvier 2027 ;
- `PUMP-ADH-120-01` : garantie expirée le 28 février 2026 ;
- tout autre identifiant : statut `UNKNOWN`.

La garantie n'autorise jamais automatiquement la création d'un ticket.

## Approbation, sécurité et idempotence

Le jeton HMAC contient l'utilisateur, l'équipement, le hash SHA-256 du titre et de la description, une expiration et un identifiant `jti`. Toute modification du brouillon après approbation invalide le jeton.

Les doublons sont évités à deux niveaux :

1. le graphe ne propose pas de ticket si `get_open_tickets` en retourne déjà un ;
2. SQLite impose l'unicité du `jti` et du hash d'un brouillon ouvert.

## Lancement et démonstration

```powershell
ollama serve
ollama pull qwen2.5:7b
uv run streamlit run app/streamlit_app.py
```

Dans l'interface, sélectionner `tech-demo` et `PUMP-ADH-140-02`, puis poser :

```text
La pompe présente du bruit et des vibrations anormales. D'après le tableau de dépannage,
quelles sont les causes possibles ? Consulte les dernières interventions et prépare un ticket
si nécessaire.
```

Vérifier que le parcours multi-agent apparaît, que le brouillon est affiché sous la réponse et qu'aucun ticket n'existe avant le clic sur **Approuver et créer le ticket**.

## Tests

```powershell
uv run python -m compileall -q src app tests
uv run python -m unittest tests.test_stage3 tests.test_streamlit_ui -v
```

Les tests couvrent les deux ToolNode, les statuts de garantie, MCP en `stdio` et Streamable HTTP, les permissions, l'interruption LangGraph, le refus, l'approbation exacte, l'idempotence et l'interface Streamlit.
