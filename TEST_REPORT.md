# Rapport de validation — partie 1

Résultat : **12/12 contrôles réussis**.

| Contrôle | État | Détails |
|---|---|---|
| Texte extrait | OK | 34 pages |
| Tableaux extraits | OK | 5 tableaux |
| Images extraites | OK | 71 images |
| Descriptions d'images | OK | 71/71 décrites |
| Fichiers images présents | OK | 0 fichier(s) manquant(s) |
| Index textuel non vide | OK | 136 vecteurs |
| Pages conservées après chunking | OK | 136/136 chunks avec page |
| Types de contenu indexés | OK | types=['image_description', 'table', 'text'] |
| Retrieval texte | OK | pages retournées=[2, 3, 4, 7, 17, 18] |
| Retrieval tableau | OK | pages retournées=[9, 24] |
| Recherche image par photo | OK | [Source 1 \| image comparable \| page 6 \| dist=0.000] |
| Résultat image affichable | OK | un chemin d'image est retourné |

## Données structurées

```json
[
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
    "details": "136 vecteurs"
  },
  {
    "name": "Pages conservées après chunking",
    "passed": true,
    "details": "136/136 chunks avec page"
  },
  {
    "name": "Types de contenu indexés",
    "passed": true,
    "details": "types=['image_description', 'table', 'text']"
  },
  {
    "name": "Retrieval texte",
    "passed": true,
    "details": "pages retournées=[2, 3, 4, 7, 17, 18]"
  },
  {
    "name": "Retrieval tableau",
    "passed": true,
    "details": "pages retournées=[9, 24]"
  },
  {
    "name": "Recherche image par photo",
    "passed": true,
    "details": "[Source 1 | image comparable | page 6 | dist=0.000]"
  },
  {
    "name": "Résultat image affichable",
    "passed": true,
    "details": "un chemin d'image est retourné"
  }
]
```
