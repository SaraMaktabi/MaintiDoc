# src/maintidoc/config.py
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Charge un fichier .env local (KEY=VALUE) sans écraser l'environnement."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def to_relative(path: str | Path) -> str:
    """Chemin stocké dans les index : relatif à la racine du projet, séparateur '/'."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_path(path: str | Path) -> Path:
    """Chemin utilisable sur disque, que l'entrée soit relative ou absolue (ancien index)."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p

DATA_DIR   = ROOT / "data"
RAW_DIR    = DATA_DIR / "raw"
IMAGES_DIR = DATA_DIR / "images"
EXTRACTED  = DATA_DIR / "extracted.json"
CHROMA_DIR = ROOT / "chroma_db"
MAINTENANCE_DB = Path(os.getenv("MAINTIDOC_MAINTENANCE_DB", DATA_DIR / "maintenance.db"))

# Création des dossiers au chargement (évite les erreurs plus tard)
for _d in (DATA_DIR, RAW_DIR, IMAGES_DIR, CHROMA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Manifeste du corpus (versionné) : liste des PDF, versions, équipements, groupes d'accès
CORPUS_MANIFEST = ROOT / "config" / "corpus.yaml"

# Collections Chroma (le nom inclut le modèle : changer de modèle impose de réindexer)
COLLECTION_TEXT   = "maintidoc_text_bge_m3"   # texte + tableaux + descriptions d'images
COLLECTION_IMAGES = "maintidoc_images_clip"   # embeddings CLIP des figures

# Modèles
EMBED_MODEL_TEXT = "BAAI/bge-m3"   # multilingue, 1024 dimensions
# CLIP : encodeur d'images ViT-B/32 et encodeur de texte multilingue aligné sur le même espace,
# pour pouvoir chercher une figure avec une requête en français.
CLIP_IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"
CLIP_TEXT_MODEL  = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
LLM_MODEL        = os.getenv("MAINTIDOC_LLM_MODEL", "qwen2.5:7b")
OLLAMA_URL       = os.getenv("MAINTIDOC_OLLAMA_URL", "http://localhost:11434")

# Modèle vision-langage (Ollama). 3B par défaut : exécution CPU raisonnable ;
# qwen2.5vl:7b recommandé avec un GPU.
VLM_MODEL = os.getenv("MAINTIDOC_VLM_MODEL", "qwen2.5vl:3b")
VLM_MAX_IMAGE_SIDE = int(os.getenv("MAINTIDOC_VLM_MAX_IMAGE_SIDE", "1024"))  # pixels
VLM_MAX_REFERENCE_IMAGES = 1   # figures du corpus jointes à la photo

# Reranking : none | base | finetuned
RERANKER_MODE = os.getenv("MAINTIDOC_RERANKER", "base")
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_FINETUNED_DIR = ROOT / "models" / "reranker_finetuned"
RERANK_CANDIDATES = 20        # candidats fusionnés (RRF) envoyés au reranker
RERANK_TOP_K = 5              # éléments gardés comme preuves
# Score minimal (probabilité du reranker) pour qu'un élément compte comme preuve.
RERANK_MIN_SCORE = float(os.getenv("MAINTIDOC_RERANK_MIN_SCORE", "0.05"))

# Vérification par LLM que chaque affirmation est soutenue par ses citations.
EVIDENCE_LLM_CHECK = os.getenv("MAINTIDOC_EVIDENCE_LLM_CHECK", "1") == "1"

# Prompts versionnés
PROMPTS_DIR = ROOT / "prompts"

# Budgets par demande (cahier des charges §9), appliqués par le code.
# Sur CPU, une réponse prend plusieurs minutes : augmenter MAINTIDOC_BUDGET_SECONDS
# dans .env pour la démonstration locale.
BUDGET_MAX_MCP_CALLS = int(os.getenv("MAINTIDOC_BUDGET_MCP_CALLS", "3"))
BUDGET_MAX_MODEL_CALLS = int(os.getenv("MAINTIDOC_BUDGET_MODEL_CALLS", "6"))
BUDGET_MAX_SECONDS = float(os.getenv("MAINTIDOC_BUDGET_SECONDS", "60"))
LLM_MAX_TOKENS = int(os.getenv("MAINTIDOC_LLM_MAX_TOKENS", "600"))   # tokens générés
LLM_CONTEXT = int(os.getenv("MAINTIDOC_LLM_CONTEXT", "8192"))        # fenêtre de contexte

# Journal d'audit : métadonnées seulement ; contenu brut uniquement si MAINTIDOC_LOG_CONTENT=1.
AUDIT_LOG = Path(os.getenv("MAINTIDOC_AUDIT_LOG", ROOT / "logs" / "audit.jsonl"))
AUDIT_LOG_CONTENT = os.getenv("MAINTIDOC_LOG_CONTENT", "0") == "1"

# ---------- Étape 4 : API, bot, déploiement ----------
# Secret de signature des jetons d'accès de l'API (≥ 32 caractères, dans .env, jamais dans Git).
API_SECRET_ENV = "MAINTIDOC_API_SECRET"
API_TOKEN_TTL_MIN = int(os.getenv("MAINTIDOC_API_TOKEN_TTL_MIN", "480"))     # une journée de poste
API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8080")             # utilisé par Streamlit et le bot
# Quota par utilisateur (cahier des charges §9) et limites d'entrée.
QUOTA_REQUESTS_PER_HOUR = int(os.getenv("MAINTIDOC_QUOTA_PER_HOUR", "30"))
MAX_PHOTO_BYTES = int(os.getenv("MAINTIDOC_MAX_PHOTO_MB", "8")) * 1024 * 1024
MAX_QUESTION_CHARS = int(os.getenv("MAINTIDOC_MAX_QUESTION_CHARS", "2000"))
# Plafond de demandes traitées en même temps (GPU / CPU partagé).
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAINTIDOC_MAX_CONCURRENT", "1"))
# Checkpoints LangGraph persistants : un brouillon en attente survit à un redémarrage.
WORKFLOW_CHECKPOINT_DB = Path(os.getenv("MAINTIDOC_CHECKPOINT_DB", DATA_DIR / "workflow_checkpoints.db"))
# Clé de service du bot Telegram auprès de l'API, et clé partagée API → serveur MCP.
BOT_SERVICE_KEY_ENV = "MAINTIDOC_BOT_KEY"
MCP_SERVICE_KEY_ENV = "MAINTIDOC_MCP_SERVICE_KEY"
UPLOADS_DIR = DATA_DIR / "uploads"
