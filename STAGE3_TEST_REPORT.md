# Rapport de validation — étape 3 multi-agent

Date : 10 décembre 2026

## Résultat

L'architecture demandée est implémentée : orchestrateur LangGraph, agent dépanneur, agent de garantie, ToolNode pour chaque spécialiste, RAG multimodal exposé par MCP Streamable HTTP et création de ticket soumise à une approbation humaine.

La suite automatisée se termine avec **13 tests sur 13 réussis**.

| Contrôle | Résultat |
|---|---|
| Graphe principal avec planification et synthèse de l'orchestrateur | OK |
| Sous-graphe dépanneur avec nœuds `agent` et `tools` | OK |
| Sous-graphe garantie avec nœuds `agent` et `tools` | OK |
| Appel réel de Qwen par l'agent garantie | OK |
| Appel réel du RAG par le dépanneur via MCP HTTP | OK |
| Réponse tabulaire sourcée : ADH 140 = 3,0 kW, page 9 | OK |
| Conservation exacte des références dans la synthèse finale | OK |
| Découverte des quatre outils MCP en `stdio` | OK |
| Connexion MCP Streamable HTTP et identité par en-tête | OK |
| Consultation de l'historique et des tickets | OK |
| Statuts de garantie actif, expiré et inconnu | OK |
| Signature liée à l'utilisateur, à l'équipement et au contenu exact | OK |
| Rejet d'un jeton expiré, modifié ou absent | OK |
| Permissions de lecture et de création côté serveur | OK |
| Interruption LangGraph avant toute création | OK |
| Refus humain sans création | OK |
| Approbation exacte suivie d'une seule création | OK |
| Idempotence d'un appel répété | OK |
| Ticket ouvert détecté avant génération d'un doublon | OK |
| Interface Streamlit sans exception | OK |
| Brouillon visible et saisie bloquée pendant la décision | OK |

## Vérification réelle des agents

L'agent garantie a appelé `verify_equipment_warranty` pour `PUMP-ADH-140-02` et a retourné le contrat actif jusqu'au 14 janvier 2027.

L'agent dépanneur a appelé `search_multimodal_documentation` via MCP Streamable HTTP avec le type `table`. Pour la question « Quelle est la puissance en kW de la pompe ADH 140 ? », il a retrouvé **3,0 kW** avec la référence **page 9**.

Sur la machine de validation, Qwen 2.5 7B s'exécute uniquement sur CPU. Le premier appel réel peut donc durer environ une à deux minutes. Le routage initial d'outil a été rendu déterministe pour éviter une génération LLM supplémentaire. La synthèse finale assemble les sorties sans les réécrire afin de conserver exactement les références du document.

## Scénario de démonstration

```text
La pompe présente du bruit et des vibrations anormales. D'après le tableau de dépannage,
quelles sont les causes possibles ? Consulte les dernières interventions et prépare un ticket
si nécessaire.
```

Résultat attendu :

1. l'orchestrateur transmet la demande au dépanneur ;
2. le dépanneur consulte le tableau du manuel par MCP ;
3. la garantie est vérifiée ;
4. l'historique et les tickets ouverts sont consultés ;
5. un brouillon est affiché sous la réponse ;
6. aucun ticket n'est créé avant l'approbation ;
7. le ticket est créé une seule fois après le clic d'approbation.

## Commandes de reproduction

```powershell
uv run python -m compileall -q src app tests
uv run python -m unittest tests.test_stage3 tests.test_streamlit_ui -v
uv run streamlit run app/streamlit_app.py
```

Documentation du graphe : [`docs/STAGE3_WORKFLOW.md`](docs/STAGE3_WORKFLOW.md).
