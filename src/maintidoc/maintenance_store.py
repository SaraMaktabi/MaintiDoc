"""Stockage SQLite de démonstration pour le service de maintenance MCP."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from maintidoc.config import MAINTENANCE_DB
from maintidoc.security import verify_approval_token


class AuthorizationError(PermissionError):
    pass


class EquipmentNotFoundError(LookupError):
    pass


class MaintenanceStore:
    def __init__(self, db_path: Path | str = MAINTENANCE_DB):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1
                );
                CREATE TABLE IF NOT EXISTS equipment (
                    equipment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    location TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS permissions (
                    user_id TEXT NOT NULL,
                    equipment_id TEXT NOT NULL,
                    can_read INTEGER NOT NULL DEFAULT 0,
                    can_create INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, equipment_id),
                    FOREIGN KEY (user_id) REFERENCES users(user_id),
                    FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
                );
                CREATE TABLE IF NOT EXISTS user_groups (
                    user_id TEXT NOT NULL,
                    group_name TEXT NOT NULL,
                    PRIMARY KEY (user_id, group_name),
                    FOREIGN KEY (user_id) REFERENCES users(user_id)
                );
                CREATE TABLE IF NOT EXISTS history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    equipment_id TEXT NOT NULL,
                    event_date TEXT NOT NULL,
                    action TEXT NOT NULL,
                    description TEXT NOT NULL,
                    technician TEXT NOT NULL,
                    FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    equipment_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    approval_jti TEXT NOT NULL UNIQUE,
                    draft_hash TEXT NOT NULL,
                    FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id),
                    FOREIGN KEY (created_by) REFERENCES users(user_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS idx_open_ticket_exact_draft
                ON tickets(equipment_id, draft_hash)
                WHERE status IN ('OPEN', 'IN_PROGRESS');
                """
            )
            self._seed(conn)

    @staticmethod
    def _seed(conn: sqlite3.Connection) -> None:
        conn.executemany(
            "INSERT OR IGNORE INTO users(user_id, role, active) VALUES (?, ?, 1)",
            [
                ("tech-demo", "technician"),
                ("readonly-demo", "viewer"),
                ("no-access-demo", "technician"),
            ],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO equipment(equipment_id, name, location) VALUES (?, ?, ?)",
            [
                ("PUMP-ADH-140-02", "Pompe centrifuge ADH 140", "Atelier A"),
                ("PUMP-ADH-120-01", "Pompe centrifuge ADH 120", "Atelier B"),
            ],
        )
        conn.executemany(
            """INSERT OR IGNORE INTO permissions
               (user_id, equipment_id, can_read, can_create) VALUES (?, ?, ?, ?)""",
            [
                ("tech-demo", "PUMP-ADH-140-02", 1, 1),
                ("tech-demo", "PUMP-ADH-120-01", 1, 1),
                ("readonly-demo", "PUMP-ADH-140-02", 1, 0),
            ],
        )
        # Groupes documentaires (filtrage des documents du corpus, voir corpus.yaml).
        # no-access-demo n'a aucun groupe : il ne voit aucun document.
        conn.executemany(
            "INSERT OR IGNORE INTO user_groups(user_id, group_name) VALUES (?, ?)",
            [
                ("tech-demo", "maintenance"),
                ("tech-demo", "lecture"),
                ("readonly-demo", "lecture"),
            ],
        )
        count = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        if count == 0:
            conn.executemany(
                """INSERT INTO history
                   (equipment_id, event_date, action, description, technician)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (
                        "PUMP-ADH-140-02",
                        "2026-09-18",
                        "Inspection",
                        "Vibrations légères observées; contrôle des fixations effectué.",
                        "TECH-04",
                    ),
                    (
                        "PUMP-ADH-140-02",
                        "2026-06-03",
                        "Entretien préventif",
                        "Nettoyage intérieur et vérification du joint rotatif.",
                        "TECH-02",
                    ),
                    (
                        "PUMP-ADH-120-01",
                        "2026-08-11",
                        "Remplacement",
                        "Remplacement du joint statique après 10 000 heures.",
                        "TECH-03",
                    ),
                ],
            )

    def _authorize(self, conn: sqlite3.Connection, user_id: str, equipment_id: str, action: str) -> None:
        equipment = conn.execute(
            "SELECT 1 FROM equipment WHERE equipment_id = ?", (equipment_id,)
        ).fetchone()
        if not equipment:
            raise EquipmentNotFoundError(f"Équipement inconnu: {equipment_id}")
        column = "can_create" if action == "create" else "can_read"
        row = conn.execute(
            f"""SELECT p.{column} AS allowed, u.active
                FROM permissions p JOIN users u ON u.user_id = p.user_id
                WHERE p.user_id = ? AND p.equipment_id = ?""",
            (user_id, equipment_id),
        ).fetchone()
        if not row or not row["active"] or not row["allowed"]:
            raise AuthorizationError(
                f"Utilisateur {user_id!r} non autorisé pour {action} sur {equipment_id}"
            )

    def get_user_groups(self, user_id: str) -> list[str]:
        """Groupes documentaires d'un utilisateur actif ; liste vide sinon (refus par défaut)."""
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT g.group_name FROM user_groups g
                   JOIN users u ON u.user_id = g.user_id
                   WHERE g.user_id = ? AND u.active = 1
                   ORDER BY g.group_name""",
                (user_id,),
            ).fetchall()
            return [row["group_name"] for row in rows]

    def get_equipment_history(self, user_id: str, equipment_id: str) -> list[dict]:
        with self.connection() as conn:
            self._authorize(conn, user_id, equipment_id, "read")
            rows = conn.execute(
                """SELECT event_date, action, description, technician
                   FROM history WHERE equipment_id = ? ORDER BY event_date DESC""",
                (equipment_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_open_tickets(self, user_id: str, equipment_id: str) -> list[dict]:
        with self.connection() as conn:
            self._authorize(conn, user_id, equipment_id, "read")
            rows = conn.execute(
                """SELECT ticket_id, equipment_id, title, description, status,
                          created_by, created_at
                   FROM tickets
                   WHERE equipment_id = ? AND status IN ('OPEN', 'IN_PROGRESS')
                   ORDER BY created_at DESC""",
                (equipment_id,),
            ).fetchall()
            return [dict(row) for row in rows]

    def create_ticket(
        self,
        *,
        caller_user_id: str,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
    ) -> dict:
        approval = verify_approval_token(
            approval_token,
            equipment_id=equipment_id,
            title=title,
            description=description,
            expected_user_id=caller_user_id,
        )
        with self.connection() as conn:
            self._authorize(conn, caller_user_id, equipment_id, "create")

            replay = conn.execute(
                """SELECT ticket_id, equipment_id, title, description, status,
                          created_by, created_at
                   FROM tickets WHERE approval_jti = ?""",
                (approval["jti"],),
            ).fetchone()
            if replay:
                result = dict(replay)
                result["idempotent_replay"] = True
                return result

            duplicate = conn.execute(
                """SELECT ticket_id, equipment_id, title, description, status,
                          created_by, created_at
                   FROM tickets
                   WHERE equipment_id = ? AND draft_hash = ?
                     AND status IN ('OPEN', 'IN_PROGRESS')""",
                (equipment_id, approval["draft_hash"]),
            ).fetchone()
            if duplicate:
                result = dict(duplicate)
                result["duplicate_prevented"] = True
                return result

            next_number = conn.execute("SELECT COUNT(*) + 1 FROM tickets").fetchone()[0]
            ticket_id = f"TCK-{next_number:05d}"
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """INSERT INTO tickets
                   (ticket_id, equipment_id, title, description, status,
                    created_by, created_at, approval_jti, draft_hash)
                   VALUES (?, ?, ?, ?, 'OPEN', ?, ?, ?, ?)""",
                (
                    ticket_id,
                    equipment_id,
                    title,
                    description,
                    caller_user_id,
                    created_at,
                    approval["jti"],
                    approval["draft_hash"],
                ),
            )
            return {
                "ticket_id": ticket_id,
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "status": "OPEN",
                "created_by": caller_user_id,
                "created_at": created_at,
                "idempotent_replay": False,
            }
