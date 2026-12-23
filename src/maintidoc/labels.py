"""Libellés lisibles des étapes du workflow, partagés par l'API, Streamlit et le bot."""

# Nœuds du graphe LangGraph, dans le vocabulaire du technicien.
STEP_LABELS = {
    "check_access": "Vérification des droits d'accès",
    "plan_request": "Analyse de la demande",
    "retrieve": "Recherche dans la documentation",
    "analyze_image": "Analyse de la photo",
    "get_history": "Consultation de l'historique",
    "build_answer": "Rédaction de la réponse",
    "evidence_check": "Vérification des sources",
    "clarify": "Demande de précision",
    "verify_warranty": "Vérification de la garantie",
    "get_open_tickets": "Recherche des tickets ouverts",
    "synthesize": "Synthèse",
    "decide_ticket": "Décision sur le ticket",
    "prepare_draft": "Préparation du brouillon de ticket",
    "request_approval": "En attente de votre validation",
    "create_ticket": "Création du ticket",
    "final_response": "Réponse prête",
    # Étapes propres à l'API (hors graphe).
    "ocr": "Lecture du texte de la photo",
    "documentation": "Recherche dans la documentation, rédaction et vérification",
}

# Outils réellement utilisés (tool_trace), affichés sous la réponse.
TRACE_LABELS = {
    "retrieve_evidence": "Documentation",
    "analyze_image": "Photo",
    "get_equipment_history": "Historique",
    "generate_answer": "Réponse",
    "evidence_check": "Vérification",
    "verify_equipment_warranty": "Garantie",
    "get_open_tickets": "Tickets",
    "create_ticket": "Ticket créé",
}

STATUS_LABELS = {
    "answered": "Réponse sourcée",
    "needs_clarification": "Précision nécessaire",
    "abstained": "Pas de réponse fiable",
}
