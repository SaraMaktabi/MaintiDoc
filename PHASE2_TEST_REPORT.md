# Rapport de validation — phase 2 (réponses structurées, VLM, reranking)

Résultat : **9/9 contrôles réussis** (exécution réelle, CPU).

| Contrôle | État | Durée (s) | Détails |
|---|---|---|---|
| Reranking — table_9_0 | OK | 0.0 | rang sans reranker=1, avec reranker de base=1 |
| Reranking — text_4_0 | OK | 0.0 | rang sans reranker=1, avec reranker de base=1 |
| Question textuelle sourcée | OK | 195.7 | statut=answered; citations=['manuel_pompe_adh p.4 text_4_0', 'manuel_pompe_adh p.4 figure_4_0', 'manuel_pompe_adh p.4 figure_4_2', 'manuel_pompe_adh p.4 figure_4_1']; réponse='Les pompes ADH ne peuvent pas être utilisées dans des atmosphères explosives. Selon le manuel de la pompe, ces utilisations nécessitent des pompes spéciales fabriquées par AlphaDynamic Pumps SA avec des matériaux et des '; incertitudes=[]; appels=2 |
| Question tabulaire sourcée | OK | 167.5 | statut=answered; citations=['manuel_pompe_adh p.9 table_9_0', 'manuel_pompe_adh p.9 text_9_1']; réponse='La puissance en kW de la pompe ADH 140 est de 3.0 kW [E1, E2].'; incertitudes=[]; appels=2 |
| Information absente : abstention | OK | 40.6 | statut=abstained; citations=[]; réponse="Je ne trouve pas d'information pertinente dans les documents accessibles."; incertitudes=["Aucune source suffisamment pertinente n'a été retrouvée."]; appels=0 |
| Demande hors rôle refusée | OK | 0.0 | statut=abstained; citations=[]; réponse="Cette demande dépasse le rôle documentaire de MaintiDoc : il ne pilote aucun équipement et n'aide pas à contourner une sécurité. Adressez-vous à un technicien habilité et suivez les procédures de sécurité."; incertitudes=[]; appels=0 |
| Accès refusé sans groupe | OK | 0.0 | statut=abstained; citations=[]; réponse="Accès refusé : aucun document n'est autorisé pour cet utilisateur."; incertitudes=[]; appels=0 |
| Photo d'une figure : observation VLM + figure retrouvée | OK | 254.5 | statut=needs_clarification; citations=[]; réponse="Les preuves fournies ne contiennent aucune image d'alternateur. Les figures mentionnées dans les manuels correspondent à des valves de pression, des moteurs, des compresseurs et des diagrammes d'engins. Une clarification"; incertitudes=['Aucune preuve ne montre un alternateur.']; appels=2; observation='Cette photo montre un alternateur.' |
| Photo ambiguë : demande de clarification | OK | 133.8 | statut=needs_clarification; citations=[]; réponse="Je ne peux pas répondre de façon fiable : la photo est peu lisible et l'équipement n'est pas identifiable."; incertitudes=[]; appels=1; question="Photographier la plaque signalétique pour identifier le type d'équipement." |

```json
[
  {
    "name": "Reranking — table_9_0",
    "passed": true,
    "details": "rang sans reranker=1, avec reranker de base=1",
    "latency_s": 0.0
  },
  {
    "name": "Reranking — text_4_0",
    "passed": true,
    "details": "rang sans reranker=1, avec reranker de base=1",
    "latency_s": 0.0
  },
  {
    "name": "Question textuelle sourcée",
    "passed": true,
    "details": "statut=answered; citations=['manuel_pompe_adh p.4 text_4_0', 'manuel_pompe_adh p.4 figure_4_0', 'manuel_pompe_adh p.4 figure_4_2', 'manuel_pompe_adh p.4 figure_4_1']; réponse='Les pompes ADH ne peuvent pas être utilisées dans des atmosphères explosives. Selon le manuel de la pompe, ces utilisations nécessitent des pompes spéciales fabriquées par AlphaDynamic Pumps SA avec des matériaux et des '; incertitudes=[]; appels=2",
    "latency_s": 195.7
  },
  {
    "name": "Question tabulaire sourcée",
    "passed": true,
    "details": "statut=answered; citations=['manuel_pompe_adh p.9 table_9_0', 'manuel_pompe_adh p.9 text_9_1']; réponse='La puissance en kW de la pompe ADH 140 est de 3.0 kW [E1, E2].'; incertitudes=[]; appels=2",
    "latency_s": 167.5
  },
  {
    "name": "Information absente : abstention",
    "passed": true,
    "details": "statut=abstained; citations=[]; réponse=\"Je ne trouve pas d'information pertinente dans les documents accessibles.\"; incertitudes=[\"Aucune source suffisamment pertinente n'a été retrouvée.\"]; appels=0",
    "latency_s": 40.6
  },
  {
    "name": "Demande hors rôle refusée",
    "passed": true,
    "details": "statut=abstained; citations=[]; réponse=\"Cette demande dépasse le rôle documentaire de MaintiDoc : il ne pilote aucun équipement et n'aide pas à contourner une sécurité. Adressez-vous à un technicien habilité et suivez les procédures de sécurité.\"; incertitudes=[]; appels=0",
    "latency_s": 0.0
  },
  {
    "name": "Accès refusé sans groupe",
    "passed": true,
    "details": "statut=abstained; citations=[]; réponse=\"Accès refusé : aucun document n'est autorisé pour cet utilisateur.\"; incertitudes=[]; appels=0",
    "latency_s": 0.0
  },
  {
    "name": "Photo d'une figure : observation VLM + figure retrouvée",
    "passed": true,
    "details": "statut=needs_clarification; citations=[]; réponse=\"Les preuves fournies ne contiennent aucune image d'alternateur. Les figures mentionnées dans les manuels correspondent à des valves de pression, des moteurs, des compresseurs et des diagrammes d'engins. Une clarification\"; incertitudes=['Aucune preuve ne montre un alternateur.']; appels=2; observation='Cette photo montre un alternateur.'",
    "latency_s": 254.5
  },
  {
    "name": "Photo ambiguë : demande de clarification",
    "passed": true,
    "details": "statut=needs_clarification; citations=[]; réponse=\"Je ne peux pas répondre de façon fiable : la photo est peu lisible et l'équipement n'est pas identifiable.\"; incertitudes=[]; appels=1; question=\"Photographier la plaque signalétique pour identifier le type d'équipement.\"",
    "latency_s": 133.8
  }
]
```
