"""API FastAPI de MaintiDoc (étape 4).

Point d'entrée unique pour Streamlit et le bot Telegram :

    POST /auth/token                 connexion (identifiant + mot de passe) → jeton
    POST /auth/telegram              jeton pour un compte Telegram associé (clé du bot)
    GET  /me                         profil : groupes, équipements, quota
    POST /ask                        question (+ photo) ; ?stream=true → progression NDJSON
    GET  /history/{equipment_id}     historique via MCP
    GET  /tickets/{equipment_id}     tickets ouverts via MCP
    POST /tickets/draft              préparer un brouillon de ticket (workflow complet)
    GET  /threads/{thread_id}        brouillon en attente sur un fil
    POST /tickets/{thread_id}/approve  approuver le brouillon exact (empreinte)
    POST /tickets/{thread_id}/cancel   refuser le brouillon
    GET  /documents, POST /documents, POST /documents/index   base documentaire
    GET  /evidence-image?path=…      figure d'un document autorisé

Règles de sécurité :
- l'identité vient **uniquement** du jeton signé (jamais d'un champ du client) ;
- un fil de workflow n'est visible et ne peut être repris que par son auteur ;
- quota par utilisateur, plafond de demandes simultanées, limites de taille ;
- l'état interne (jeton d'approbation, preuves brutes du graphe) n'est jamais renvoyé.

Lancement : ``uv run python -m maintidoc.main api`` (port 8080).
"""

from __future__ import annotations

import io
import json
import queue
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

import maintidoc.config as config
from maintidoc.audit import log_event
from maintidoc.auth import AuthError, issue_access_token, service_key_matches, verify_access_token
from maintidoc.corpus import image_is_authorized, load_manifest, slugify
from maintidoc.labels import STEP_LABELS
from maintidoc.maintenance_store import MaintenanceStore

PHOTO_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg"}
MAX_PDF_BYTES = 50 * 1024 * 1024
ADMIN_GROUP = "maintenance"     # groupe autorisé à modifier la base documentaire

# Champs de l'état du workflow exposés au client. Tout le reste (jeton d'approbation,
# brouillon interne, preuves brutes) reste côté serveur.
PUBLIC_STATE_KEYS = (
    "tool_trace", "usage", "security_events", "stop_reason", "decision_reason",
    "final_answer", "orchestrator_plan", "equipment_history", "open_tickets",
    "created_ticket", "warranty_result", "workflow_error", "approval_status",
)


# ============================================================ modèles

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user_id: str


class TelegramLogin(BaseModel):
    telegram_user_id: int


class DraftRequest(BaseModel):
    equipment_id: str
    description: str = Field(min_length=5, max_length=config.MAX_QUESTION_CHARS)


class ApprovalDecision(BaseModel):
    draft_hash: str = Field(min_length=16, max_length=128)


class AskResponse(BaseModel):
    """Réponse d'une demande : réponse structurée + issue du workflow."""

    thread_id: str | None = None
    status: Literal["completed", "awaiting_approval"]
    mode: Literal["maintenance", "documentation"]
    equipment_id: str | None = None
    answer_result: dict | None = None
    approval_request: dict | None = None
    ocr_text: str = ""
    tool_trace: list[str] = Field(default_factory=list)
    usage: dict = Field(default_factory=dict)
    security_events: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    decision_reason: str | None = None
    final_answer: str | None = None
    orchestrator_plan: str | None = None
    equipment_history: list[dict] = Field(default_factory=list)
    open_tickets: list[dict] = Field(default_factory=list)
    created_ticket: dict | None = None
    warranty_result: str | None = None
    workflow_error: str | None = None
    approval_status: str | None = None


class User(BaseModel):
    user_id: str
    groups: list[str]
    channel: str = "web"


# ============================================================ quotas

class SlidingWindowLimiter:
    """Compte les événements par clé sur une fenêtre glissante (en mémoire, par processus)."""

    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        events = self._events[key]
        while events and now - events[0] >= self.window_s:
            events.popleft()
        return events

    def hit(self, key: str) -> int | None:
        """Enregistre un événement ; renvoie le délai d'attente (s) si la limite est atteinte."""
        now = time.monotonic()
        with self._lock:
            events = self._prune(key, now)
            if len(events) >= self.limit:
                return max(1, int(self.window_s - (now - events[0])) + 1)
            events.append(now)
            return None

    def remaining(self, key: str) -> int:
        with self._lock:
            return max(0, self.limit - len(self._prune(key, time.monotonic())))

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)


class WorkGate:
    """Plafond de demandes traitées en même temps (GPU/CPU partagé).

    Retient aussi qui occupe chaque place, pour dire à l'utilisateur si c'est sa propre
    demande précédente qui tourne encore (par exemple après un rechargement de la page :
    le traitement continue côté serveur même si le client s'est déconnecté).
    """

    def __init__(self, capacity: int):
        self.capacity = max(1, capacity)
        self._active: dict[int, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._next = 0

    def acquire(self, user_id: str) -> int | None:
        """Réserve une place ; renvoie son numéro, ou None si tout est occupé."""
        with self._lock:
            if len(self._active) >= self.capacity:
                return None
            self._next += 1
            self._active[self._next] = (user_id, time.monotonic())
            return self._next

    def release(self, slot: int) -> None:
        with self._lock:
            self._active.pop(slot, None)

    def running_since(self, user_id: str) -> float | None:
        """Depuis combien de secondes la demande en cours de cet utilisateur tourne."""
        with self._lock:
            starts = [start for owner, start in self._active.values() if owner == user_id]
        return time.monotonic() - min(starts) if starts else None


# ============================================================ services par défaut

def _default_workflow():
    from maintidoc.workflow import get_workflow

    return get_workflow()


def _default_answerer(question: str, **kwargs):
    from maintidoc.answering import answer_question

    return answer_question(question, **kwargs)


def _default_client_factory(user_id: str):
    import os

    from maintidoc.mcp_client import MaintenanceMCPClient

    return MaintenanceMCPClient(user_id, transport=os.getenv("MAINTIDOC_MCP_TRANSPORT", "streamable-http"))


def ocr_photo_text(path: str) -> str:
    try:
        from maintidoc.agent import _ocr_photo

        text = _ocr_photo(path)
        return "" if text.startswith("(OCR indisponible") else text
    except Exception:
        return ""


def _warranty(equipment_id: str) -> dict:
    try:
        from maintidoc.warranty_service import check_warranty

        w = check_warranty(equipment_id)
        return {"status": w.get("status", "UNKNOWN"), "end_date": w.get("end_date")}
    except Exception:
        return {"status": "UNKNOWN", "end_date": None}


# ============================================================ application

def create_app(
    *,
    workflow: Any | None = None,
    answerer: Callable[..., Any] | None = None,
    client_factory: Callable[[str], Any] | None = None,
    store: MaintenanceStore | None = None,
    ocr: Callable[[str], str] | None = None,
    quota_per_hour: int | None = None,
    max_concurrent: int | None = None,
) -> FastAPI:
    """Construit l'application. Les paramètres servent à injecter des doubles de test."""
    from maintidoc.auth import _secret

    _secret()   # échoue au démarrage si le secret des jetons manque
    store = store or MaintenanceStore()
    get_workflow = (lambda: workflow) if workflow is not None else _default_workflow
    answer = answerer or _default_answerer
    mcp_client = client_factory or _default_client_factory
    read_ocr = ocr or ocr_photo_text
    quota = SlidingWindowLimiter(quota_per_hour or config.QUOTA_REQUESTS_PER_HOUR, 3600)
    login_failures = SlidingWindowLimiter(5, 15 * 60)
    gate = WorkGate(max_concurrent or config.MAX_CONCURRENT_REQUESTS)

    app = FastAPI(
        title="MaintiDoc API",
        version="1.0.0",
        description="Assistant de maintenance documentaire : réponses sourcées, historique MCP, "
                    "tickets soumis à approbation humaine.",
    )
    app.state.quota = quota
    oauth2 = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)

    # ---------------------------------------------------- authentification

    def current_user(token: str | None = Depends(oauth2)) -> User:
        unauthorized = HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Authentification requise.",
            headers={"WWW-Authenticate": "Bearer"},
        )
        if not token:
            raise unauthorized
        try:
            claims = verify_access_token(token)
        except AuthError as exc:
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED, str(exc), headers={"WWW-Authenticate": "Bearer"}
            ) from exc
        user_id = claims["sub"]
        if not store.is_active(user_id):
            raise unauthorized
        return User(user_id=user_id, groups=store.get_user_groups(user_id), channel=claims.get("chn", "web"))

    def can_manage(user: User) -> bool:
        return ADMIN_GROUP in user.groups

    @app.get("/health", tags=["système"])
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/auth/token", response_model=Token, tags=["authentification"])
    def login(form: OAuth2PasswordRequestForm = Depends()) -> Token:
        user_id = form.username.strip()
        failures_key = f"fail:{user_id}"
        if login_failures.remaining(failures_key) == 0:   # 5 échecs en 15 min : compte bloqué
            retry = login_failures.hit(failures_key) or 60
            log_event("auth_blocked", user_id=user_id)
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS, "Trop de tentatives : réessayez plus tard.",
                headers={"Retry-After": str(retry)},
            )
        if not store.authenticate(user_id, form.password):
            login_failures.hit(failures_key)
            log_event("auth_failed", user_id=user_id, channel="web")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Identifiants invalides.")
        login_failures.reset(failures_key)
        token, ttl = issue_access_token(user_id, channel="web")
        log_event("auth_success", user_id=user_id, channel="web")
        return Token(access_token=token, expires_in=ttl, user_id=user_id)

    @app.post("/auth/telegram", response_model=Token, tags=["authentification"])
    def telegram_login(
        body: TelegramLogin,
        x_maintidoc_bot_key: str | None = Header(default=None),
    ) -> Token:
        """Réservé au bot : échange un identifiant Telegram associé contre un jeton court."""
        if not service_key_matches(x_maintidoc_bot_key, config.BOT_SERVICE_KEY_ENV):
            log_event("auth_failed", channel="telegram", reason="bot_key")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Clé de service invalide.")
        user_id = store.user_for_telegram(body.telegram_user_id)
        if not user_id:
            log_event("auth_failed", channel="telegram", reason="unknown_account")
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Compte Telegram non associé à un utilisateur.")
        token, ttl = issue_access_token(user_id, ttl_minutes=60, channel="telegram")
        log_event("auth_success", user_id=user_id, channel="telegram")
        return Token(access_token=token, expires_in=ttl, user_id=user_id)

    @app.get("/me", tags=["authentification"])
    def me(user: User = Depends(current_user)) -> dict:
        equipment = [
            {**item, "warranty": _warranty(item["equipment_id"])}
            for item in store.get_user_equipment(user.user_id)
        ]
        return {
            "user_id": user.user_id,
            "groups": user.groups,
            "equipment": equipment,
            "can_manage_documents": can_manage(user),
            "quota": {"per_hour": quota.limit, "remaining": quota.remaining(user.user_id)},
        }

    # ---------------------------------------------------- garde-fous d'entrée

    def check_quota(user: User) -> None:
        retry = quota.hit(user.user_id)
        if retry:
            log_event("quota_exceeded", user_id=user.user_id)
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Quota atteint ({quota.limit} demandes par heure). Réessayez dans {retry // 60 + 1} min.",
                headers={"Retry-After": str(retry)},
            )

    def check_equipment(user: User, equipment_id: str | None) -> str:
        if not equipment_id:
            raise HTTPException(422, "equipment_id est requis en mode maintenance.")
        allowed = {item["equipment_id"] for item in store.get_user_equipment(user.user_id)}
        if equipment_id not in allowed:
            log_event("api_access_denied", user_id=user.user_id, equipment_id=equipment_id)
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Équipement non autorisé pour cet utilisateur.")
        return equipment_id

    def check_question(question: str) -> str:
        question = (question or "").strip()
        if not question:
            raise HTTPException(422, "La question est vide.")
        if len(question) > config.MAX_QUESTION_CHARS:
            raise HTTPException(
                413,
                f"Question trop longue (maximum {config.MAX_QUESTION_CHARS} caractères).",
            )
        return question

    def save_photo(photo: UploadFile | None) -> str | None:
        if photo is None or not photo.filename:
            return None
        suffix = PHOTO_TYPES.get((photo.content_type or "").lower())
        if not suffix:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Photo attendue au format PNG ou JPEG.")
        data = photo.file.read(config.MAX_PHOTO_BYTES + 1)
        if len(data) > config.MAX_PHOTO_BYTES:
            raise HTTPException(
                413,
                f"Photo trop lourde (maximum {config.MAX_PHOTO_BYTES // (1024 * 1024)} Mo).",
            )
        try:
            from PIL import Image

            Image.open(io.BytesIO(data)).verify()
        except Exception as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Le fichier n'est pas une image valide.") from exc
        config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        path = config.UPLOADS_DIR / f"photo_{uuid4().hex}{suffix}"
        path.write_bytes(data)
        return str(path)

    def acquire_gate(user: User) -> int:
        slot = gate.acquire(user.user_id)
        if slot is not None:
            return slot
        own = gate.running_since(user.user_id)
        if own is not None:
            message = (
                f"Votre demande précédente est encore en cours de traitement (depuis {own // 60:.0f} min "
                f"{own % 60:.0f} s). Patientez jusqu'à sa fin avant d'en lancer une nouvelle."
            )
        else:
            message = ("Le service traite la demande d'un autre utilisateur. "
                       "Réessayez dans quelques instants.")
        log_event("busy", user_id=user.user_id, own_request=own is not None)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, message, headers={"Retry-After": "30"})

    # ---------------------------------------------------- exécution

    def public_approval(request: dict | None) -> dict | None:
        if not request:
            return None
        return {key: request.get(key) for key in ("equipment_id", "user_id", "draft", "draft_hash", "message")}

    def workflow_payload(run: dict, *, equipment_id: str, ocr_text: str = "") -> dict:
        state = run["state"]
        payload = {
            "thread_id": run["thread_id"],
            "status": run["status"],
            "mode": "maintenance",
            "equipment_id": equipment_id,
            "answer_result": state.get("answer_result"),
            "approval_request": public_approval(run.get("approval_request")),
            "ocr_text": ocr_text,
        }
        for key in PUBLIC_STATE_KEYS:
            value = state.get(key)
            if value is not None:
                payload[key] = value
        return jsonable_encoder(AskResponse(**payload))

    def run_request(
        *, user: User, question: str, mode: str, equipment_id: str | None,
        photo_path: str | None, on_step: Callable[[str], None] | None = None,
    ) -> dict:
        step = on_step or (lambda _node: None)
        ocr_text = ""
        if photo_path:
            step("ocr")
            ocr_text = read_ocr(photo_path)
        if mode == "maintenance":
            run = get_workflow().start(
                user_id=user.user_id, equipment_id=equipment_id, question=question,
                photo_path=photo_path, ocr_text=ocr_text, on_step=on_step,
            )
            payload = workflow_payload(run, equipment_id=equipment_id, ocr_text=ocr_text)
        else:
            step("documentation")
            result = answer(question, groups=user.groups, photo_path=photo_path,
                            ocr_text=ocr_text, user_id=user.user_id)
            result = result.model_dump() if hasattr(result, "model_dump") else result
            payload = jsonable_encoder(AskResponse(
                status="completed", mode="documentation", answer_result=result, ocr_text=ocr_text,
            ))
        log_event(
            "api_ask", user_id=user.user_id, channel=user.channel, mode=mode, equipment_id=equipment_id,
            photo=bool(photo_path), status=payload["status"], tools=payload.get("tool_trace") or None,
        )
        return payload

    def respond(stream: bool, **kwargs):
        """Exécute la demande, en direct (JSON) ou avec la progression (NDJSON)."""
        slot = acquire_gate(kwargs["user"])
        if not stream:
            try:
                return run_request(**kwargs)
            except HTTPException:
                raise
            except Exception as exc:
                log_event("api_error", user_id=kwargs["user"].user_id, error=type(exc).__name__)
                raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Erreur interne pendant le traitement.") from exc
            finally:
                gate.release(slot)

        events: queue.Queue = queue.Queue()

        def on_step(node: str) -> None:
            events.put({"type": "step", "node": node, "label": STEP_LABELS.get(node, node)})

        def worker() -> None:
            try:
                events.put({"type": "result", "data": run_request(on_step=on_step, **kwargs)})
            except HTTPException as exc:
                events.put({"type": "error", "status": exc.status_code, "detail": exc.detail})
            except Exception as exc:
                log_event("api_error", user_id=kwargs["user"].user_id, error=type(exc).__name__)
                events.put({"type": "error", "status": 500, "detail": "Erreur interne pendant le traitement."})
            finally:
                gate.release(slot)   # libéré même si le client se déconnecte
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def lines():
            while (item := events.get()) is not None:
                yield json.dumps(item, ensure_ascii=False, default=str) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    # ---------------------------------------------------- demandes

    @app.post("/ask", tags=["assistant"], response_model=None)
    def ask(
        question: str = Form(...),
        mode: Literal["maintenance", "documentation"] = Form("maintenance"),
        equipment_id: str | None = Form(None),
        photo: UploadFile | None = File(None),
        stream: bool = Query(False, description="Progression étape par étape (NDJSON)"),
        user: User = Depends(current_user),
    ):
        question = check_question(question)
        if mode == "maintenance":
            equipment_id = check_equipment(user, equipment_id)
        else:
            equipment_id = None
        photo_path = save_photo(photo)
        check_quota(user)
        return respond(stream, user=user, question=question, mode=mode,
                       equipment_id=equipment_id, photo_path=photo_path)

    @app.post("/tickets/draft", tags=["tickets"], response_model=None)
    def draft_ticket(body: DraftRequest, stream: bool = Query(False), user: User = Depends(current_user)):
        """Lance le workflow complet avec une demande explicite de ticket."""
        equipment_id = check_equipment(user, body.equipment_id)
        description = check_question(body.description)
        check_quota(user)
        return respond(stream, user=user, question=f"Prépare un ticket d'intervention : {description}",
                       mode="maintenance", equipment_id=equipment_id, photo_path=None)

    # ---------------------------------------------------- historique et tickets (MCP)

    def via_mcp(user: User, call: Callable[[Any], Any]) -> Any:
        from maintidoc.mcp_client import MaintenanceMCPError

        try:
            return call(mcp_client(user.user_id))
        except MaintenanceMCPError as exc:
            message = str(exc)
            if "autoris" in message:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès refusé à cet équipement.") from exc
            if "inconnu" in message:
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Équipement inconnu.") from exc
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Service de maintenance indisponible.") from exc

    @app.get("/history/{equipment_id}", tags=["maintenance"])
    def history(equipment_id: str, user: User = Depends(current_user)) -> dict:
        items = via_mcp(user, lambda client: client.get_equipment_history(equipment_id))
        return {"equipment_id": equipment_id, "items": items}

    @app.get("/tickets/{equipment_id}", tags=["maintenance"])
    def open_tickets(equipment_id: str, user: User = Depends(current_user)) -> dict:
        items = via_mcp(user, lambda client: client.get_open_tickets(equipment_id))
        return {"equipment_id": equipment_id, "items": items}

    # ---------------------------------------------------- approbation

    def owned_thread(thread_id: str, user: User) -> tuple[Any, dict]:
        """Le fil doit appartenir à l'utilisateur et attendre une décision. 404 sinon,
        sans révéler l'existence d'un fil appartenant à quelqu'un d'autre."""
        wf = get_workflow()
        try:
            owner = wf.owner(thread_id)
        except Exception:
            owner = None
        if owner != user.user_id:
            if owner is not None:
                log_event("api_access_denied", user_id=user.user_id, reason="thread_owner")
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Brouillon introuvable.")
        pending = wf.pending_request(thread_id)
        if not pending:
            raise HTTPException(status.HTTP_409_CONFLICT, "Aucun brouillon en attente de décision sur ce fil.")
        return wf, pending

    @app.get("/threads/{thread_id}", tags=["tickets"])
    def thread(thread_id: str, user: User = Depends(current_user)) -> dict:
        _, pending = owned_thread(thread_id, user)
        return {"thread_id": thread_id, "approval_request": public_approval(pending)}

    def decide(thread_id: str, user: User, action: str, provided_hash: str | None) -> dict:
        wf, pending = owned_thread(thread_id, user)
        run = wf.resume(
            thread_id=thread_id, action=action, user_id=user.user_id,
            draft_hash=provided_hash or pending["draft_hash"],
        )
        state = run["state"]
        if state.get("approval_status") == "invalid":
            raise HTTPException(status.HTTP_409_CONFLICT, state.get("workflow_error") or "Approbation invalide.")
        log_event("api_decision", user_id=user.user_id, action=action,
                  ticket=(state.get("created_ticket") or {}).get("ticket_id"))
        return workflow_payload(run, equipment_id=pending["equipment_id"])

    @app.post("/tickets/{thread_id}/approve", tags=["tickets"])
    def approve(thread_id: str, body: ApprovalDecision, user: User = Depends(current_user)) -> dict:
        """Approuve **le contenu exact** identifié par son empreinte, puis crée le ticket via MCP."""
        return decide(thread_id, user, "approve", body.draft_hash)

    @app.post("/tickets/{thread_id}/cancel", tags=["tickets"])
    def cancel(thread_id: str, user: User = Depends(current_user)) -> dict:
        return decide(thread_id, user, "reject", None)

    # ---------------------------------------------------- base documentaire

    @app.get("/documents", tags=["documents"])
    def documents(user: User = Depends(current_user)) -> dict:
        manage = can_manage(user)
        items = [
            {
                "document_id": d.document_id, "title": d.title, "version": d.version,
                "equipment_type": d.equipment_type, "access_groups": list(d.access_groups),
                "pdf_present": d.pdf_path.exists(),
            }
            for d in load_manifest()
            if manage or set(d.access_groups) & set(user.groups)
        ]
        return {
            "documents": items,
            "extracted": config.EXTRACTED.exists(),
            "indexed": config.CHROMA_DIR.exists() and any(config.CHROMA_DIR.iterdir()),
            "can_manage": manage,
        }

    def require_manager(user: User) -> None:
        if not can_manage(user):
            log_event("api_access_denied", user_id=user.user_id, reason="documents_admin")
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Réservé au groupe maintenance.")

    @app.post("/documents", tags=["documents"])
    def add_document(
        pdf: UploadFile = File(...),
        document_id: str = Form(""),
        equipment_type: str = Form("non_classe"),
        groups: list[str] = Form(...),
        user: User = Depends(current_user),
    ) -> dict:
        require_manager(user)
        data = pdf.file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(413, "PDF trop lourd (maximum 50 Mo).")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Le fichier n'est pas un PDF.")
        groups = [g for g in groups if g in {"maintenance", "lecture"}]
        if not groups:
            raise HTTPException(422, "Au moins un groupe autorisé est requis.")
        from maintidoc.corpus import register_document
        from maintidoc.extract import run_extraction, summarize

        config.RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = config.RAW_DIR / Path(pdf.filename or "document.pdf").name
        target.write_bytes(data)
        slot = acquire_gate(user)
        try:
            doc = register_document(
                target, document_id=slugify(document_id) if document_id.strip() else None,
                equipment_type=equipment_type or "non_classe", access_groups=groups,
            )
            totals = summarize(run_extraction())
        finally:
            gate.release(slot)
        log_event("document_added", user_id=user.user_id, document_id=doc.document_id)
        return {"document_id": doc.document_id, "totals": totals}

    @app.post("/documents/index", tags=["documents"])
    def rebuild_index(user: User = Depends(current_user)) -> dict:
        require_manager(user)
        from maintidoc.index_llama import build_all

        slot = acquire_gate(user)
        try:
            build_all()
        finally:
            gate.release(slot)
        log_event("index_rebuilt", user_id=user.user_id)
        return {"indexed": True}

    @app.get("/evidence-image", tags=["documents"])
    def evidence_image(path: str = Query(...), user: User = Depends(current_user)):
        """Figure d'un document, seulement si l'utilisateur a accès à ce document."""
        images_root = config.IMAGES_DIR.resolve()
        target = config.resolve_path(path).resolve()
        if images_root not in target.parents or not target.is_file() or not image_is_authorized(target, user.groups):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Image introuvable.")
        return FileResponse(target)

    return app


def run(host: str = "0.0.0.0", port: int = 8080) -> None:   # pragma: no cover - lancement manuel
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)
