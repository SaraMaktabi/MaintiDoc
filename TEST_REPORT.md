# Rapport de validation — partie 1

Résultat : **19/19 contrôles réussis**.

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
| Retrieval texte | OK | pages retournées=[3, 4, 5, 7, 10, 16] |
| Retrieval tableau | OK | pages retournées=[9] |
| Recherche image par photo | OK | [Source 1 \| image comparable \| page 6 \| dist=0.000] |
| Résultat image affichable | OK | un chemin d'image est retourné |
| Réponse textuelle sourcée | OK | outils=['search_text']; réponse='Selon le document, les pompes ADH NE PEUVENT PAS être utilisées dans des atmosphères explosives [Source 1, page 4]. Ces utilisations nécessitent des pompes spéciales fabriquées avec des matériaux et des précautions particuliers [Source 1]. Les clients doivent contacter le bureau technique de AlphaDy' |
| Sources affichables — Réponse textuelle sourcée | OK | 1 résultat(s) d'outil |
| Réponse de tableau sourcée | OK | outils=['search_tables']; réponse='La puissance en kW de la pompe ADH 140 est de 3.0 kW [Source 1, Source 2, Source 3].' |
| Sources affichables — Réponse de tableau sourcée | OK | 1 résultat(s) d'outil |
| Réponse concernant une image | OK | outils=['search_clip_photo']; réponse='La photo correspond à une image du document située à la page 6 [Source 1]. Description indexée : Description visuelle : a diagram of a compressor [Source 1]. Image extraite de la page 6 [Source 1]. Contexte textuel de la page : 4    · peut empêcher un démarrage accidentel après une tentative de déma' |
| Sources affichables — Réponse concernant une image | OK | 1 résultat(s) d'outil |
| Question hors document refusée | OK | outils=['search_text']; réponse='Je ne trouve pas cette information dans le document.' |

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
    "details": "pages retournées=[3, 4, 5, 7, 10, 16]"
  },
  {
    "name": "Retrieval tableau",
    "passed": true,
    "details": "pages retournées=[9]"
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
  },
  {
    "name": "Réponse textuelle sourcée",
    "passed": true,
    "details": "outils=['search_text']; réponse='Selon le document, les pompes ADH NE PEUVENT PAS être utilisées dans des atmosphères explosives [Source 1, page 4]. Ces utilisations nécessitent des pompes spéciales fabriquées avec des matériaux et des précautions particuliers [Source 1]. Les clients doivent contacter le bureau technique de AlphaDy'"
  },
  {
    "name": "Sources affichables — Réponse textuelle sourcée",
    "passed": true,
    "details": "1 résultat(s) d'outil"
  },
  {
    "name": "Réponse de tableau sourcée",
    "passed": true,
    "details": "outils=['search_tables']; réponse='La puissance en kW de la pompe ADH 140 est de 3.0 kW [Source 1, Source 2, Source 3].'"
  },
  {
    "name": "Sources affichables — Réponse de tableau sourcée",
    "passed": true,
    "details": "1 résultat(s) d'outil"
  },
  {
    "name": "Réponse concernant une image",
    "passed": true,
    "details": "outils=['search_clip_photo']; réponse='La photo correspond à une image du document située à la page 6 [Source 1]. Description indexée : Description visuelle : a diagram of a compressor [Source 1]. Image extraite de la page 6 [Source 1]. Contexte textuel de la page : 4    · peut empêcher un démarrage accidentel après une tentative de déma'"
  },
  {
    "name": "Sources affichables — Réponse concernant une image",
    "passed": true,
    "details": "1 résultat(s) d'outil"
  },
  {
    "name": "Question hors document refusée",
    "passed": true,
    "details": "outils=['search_text']; réponse='Je ne trouve pas cette information dans le document.'"
  }
]
```
