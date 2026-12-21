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

PDF_PATH = RAW_DIR / "Pompes_centrifuges_horizontales.pdf"

# Collections Chroma
COLLECTION_TEXT   = "maintidoc_text"     # texte + tableaux + descriptions d'images
COLLECTION_IMAGES = "maintidoc_images"   # embeddings CLIP

# Modèles
EMBED_MODEL_TEXT = "BAAI/bge-small-en-v1.5"          # 384d
CLIP_MODEL       = "openai/clip-vit-base-patch32"    # 512d
LLM_MODEL        = "qwen2.5:7b"
OLLAMA_URL       = "http://localhost:11434"
