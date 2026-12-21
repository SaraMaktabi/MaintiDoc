"""Analyse d'images avec un modèle vision-langage à poids ouverts (Qwen2.5-VL via Ollama).

Le VLM décrit la photo du technicien (et la compare éventuellement à une figure
du manuel). Il ne pose aucun diagnostic : sa sortie est une observation,
distincte des faits documentaires, validée par le schéma `VisualObservation`.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

from maintidoc.config import (
    OLLAMA_URL,
    VLM_MAX_IMAGE_SIDE,
    VLM_MAX_REFERENCE_IMAGES,
    VLM_MODEL,
    resolve_path,
)
from maintidoc.prompts import load_prompt
from maintidoc.schemas import VisualObservation

VLM_TIMEOUT_S = 240


class VLMError(RuntimeError):
    pass


def _image_bytes(path: str | Path, max_side: int = VLM_MAX_IMAGE_SIDE) -> bytes:
    """Image réduite (plus grand côté <= max_side) encodée en PNG : limite le coût du VLM."""
    from PIL import Image

    image = Image.open(resolve_path(path)).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def analyze_image(
    photo_path: str | Path,
    question: str,
    *,
    reference_images: Sequence[str | Path] = (),
    ocr_text: str = "",
    model: str = VLM_MODEL,
    client=None,
) -> VisualObservation:
    """Décrit la photo du technicien ; ``reference_images`` = figures du corpus à comparer."""
    if not resolve_path(photo_path).exists():
        raise VLMError(f"Photo introuvable : {photo_path}")
    references = [p for p in reference_images if resolve_path(p).exists()]
    references = references[:VLM_MAX_REFERENCE_IMAGES]

    prompt = load_prompt("visual_analysis")
    reference_note = (
        f"{len(references)} figure(s) de référence du manuel jointe(s) après la photo."
        if references
        else "Aucune figure de référence jointe."
    )
    user = prompt.render_user(
        question=question,
        ocr_text=ocr_text.strip() or "(aucun)",
        reference_note=reference_note,
    )
    images = [_image_bytes(photo_path)] + [_image_bytes(p) for p in references]

    if client is None:
        import ollama

        client = ollama.Client(host=OLLAMA_URL, timeout=VLM_TIMEOUT_S)
    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": user, "images": images},
            ],
            format=VisualObservation.model_json_schema(),
            options={"temperature": 0, "num_predict": 400},
        )
    except Exception as exc:
        raise VLMError(f"VLM {model} indisponible : {exc}") from exc

    content = response["message"]["content"] if isinstance(response, dict) else response.message.content
    try:
        observation = VisualObservation.model_validate_json(content)
    except Exception as exc:
        raise VLMError(f"Sortie du VLM non conforme au schéma : {content[:200]!r}") from exc
    if not references:
        # Sans figure jointe, aucune comparaison n'est possible, quoi qu'en dise le modèle.
        observation.matches_reference = "incertain"
    return observation
