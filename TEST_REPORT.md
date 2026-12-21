# Rapport de validation — partie 1

Résultat : **16/16 contrôles réussis**.

| Contrôle | État | Détails |
|---|---|---|
| Documents extraits = manifeste | OK | 1 document(s) extrait(s), 1 au manifeste |
| Texte extrait | OK | 34 pages |
| Tableaux extraits | OK | 5 tableaux |
| Images extraites | OK | 71 images |
| Descriptions d'images | OK | 71/71 décrites |
| Fichiers images présents | OK | 0 fichier(s) manquant(s) |
| Index textuel non vide | OK | 135 vecteurs |
| Métadonnées complètes (document, version, page, élément, équipement, groupes) | OK | 135/135 éléments complets |
| Types de contenu indexés | OK | types=['image_description', 'table', 'text'] |
| Retrieval texte | OK | pages retournées=[2, 3, 4, 5, 7] |
| Retrieval tableau | OK | citations=['manuel_pompe_adh p.9 table_9_0', 'manuel_pompe_adh p.2 table_2_0'] |
| Accès refusé sans groupe | OK | 0 élément(s) retourné(s) |
| Accès refusé à un groupe non autorisé | OK | 0 élément(s) |
| Recherche image par photo | OK | [Source 1 \| manuel_pompe_adh p.6 figure_6_0 \| image comparable \| dist=0.000] |
| Résultat image affichable | OK | un chemin d'image est retourné |
| Recherche CLIP multilingue (requête en français) | OK | [Source 1 \| manuel_pompe_adh p.11 figure_11_2 \| image \| dist=0.733] |

## Données structurées

```json
[
  {
    "name": "Documents extraits = manifeste",
    "passed": true,
    "details": "1 document(s) extrait(s), 1 au manifeste"
  },
  {
    "name": "Texte extrait",
    "passed": true,
    "details": "34 pages"
  },
  {
    "name": "Tableaux extraits",
    "passed": true,
    "details": "5 tableaux"
  },
  {
    "name": "Images extraites",
    "passed": true,
    "details": "71 images"
  },
  {
    "name": "Descriptions d'images",
    "passed": true,
    "details": "71/71 décrites"
  },
  {
    "name": "Fichiers images présents",
    "passed": true,
    "details": "0 fichier(s) manquant(s)"
  },
  {
    "name": "Index textuel non vide",
    "passed": true,
    "details": "135 vecteurs"
  },
  {
    "name": "Métadonnées complètes (document, version, page, élément, équipement, groupes)",
    "passed": true,
    "details": "135/135 éléments complets"
  },
  {
    "name": "Types de contenu indexés",
    "passed": true,
    "details": "types=['image_description', 'table', 'text']"
  },
  {
    "name": "Retrieval texte",
    "passed": true,
    "details": "pages retournées=[2, 3, 4, 5, 7]"
  },
  {
    "name": "Retrieval tableau",
    "passed": true,
    "details": "citations=['manuel_pompe_adh p.9 table_9_0', 'manuel_pompe_adh p.2 table_2_0']"
  },
  {
    "name": "Accès refusé sans groupe",
    "passed": true,
    "details": "0 élément(s) retourné(s)"
  },
  {
    "name": "Accès refusé à un groupe non autorisé",
    "passed": true,
    "details": "0 élément(s)"
  },
  {
    "name": "Recherche image par photo",
    "passed": true,
    "details": "[Source 1 | manuel_pompe_adh p.6 figure_6_0 | image comparable | dist=0.000]"
  },
  {
    "name": "Résultat image affichable",
    "passed": true,
    "details": "un chemin d'image est retourné"
  },
  {
    "name": "Recherche CLIP multilingue (requête en français)",
    "passed": true,
    "details": "[Source 1 | manuel_pompe_adh p.11 figure_11_2 | image | dist=0.733]"
  }
]
```
