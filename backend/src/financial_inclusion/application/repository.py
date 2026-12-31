"""SQLAlchemy repository for Component 02 assessment drafts."""
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from frontend.api.db import AuditLog, Component02Assessment, LoanCase


class Component02AssessmentRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_case(self, case_id: int) -> LoanCase | None:
        return self.session.get(LoanCase, case_id)

    def get(self, assessment_id: str) -> Component02Assessment | None:
        try:
            UUID(assessment_id)
        except (TypeError, ValueError):
            return None
        return self.session.get(Component02Assessment, assessment_id)

    def get_by_client_request_id(self, officer_id: str, request_id: str) -> Component02Assessment | None:
        return self.session.scalars(
            select(Component02Assessment).where(
                Component02Assessment.created_by_officer_id == officer_id,
                Component02Assessment.client_request_id == request_id,
            )
        ).first()

    def create(self, values: dict[str, Any], actor_id: str) -> Component02Assessment:
        now = datetime.now(timezone.utc)
        row = Component02Assessment(**values, created_by_officer_id=actor_id,
                                    created_at=now, updated_at=now, revision=1)
        self.session.add(row)
        self.session.flush()
        self._audit(row, actor_id, "C02_DRAFT_CREATED")
        self.session.commit()
        self.session.refresh(row)
        return row

    def update_draft(self, row: Component02Assessment, expected_revision: int,
                     responses: dict[str, Any], actor_id: str) -> Component02Assessment:
        now = datetime.now(timezone.utc)
        result = self.session.execute(
            update(Component02Assessment)
            .where(Component02Assessment.assessment_id == row.assessment_id,
                   Component02Assessment.revision == expected_revision,
                   Component02Assessment.status.in_(["DRAFT", "VALIDATION_FAILED", "VALIDATED_DRAFT", "BLOCKED_BY_SOURCE_DEFINITION"]))
            .values(responses_json=responses, status="DRAFT", revision=expected_revision + 1,
                    validation_json={}, updated_at=now)
        )
        if result.rowcount != 1:
            self.session.rollback()
            raise HTTPException(status_code=409, detail={"code": "revision_conflict", "message": "Draft revision changed or is not editable."})
        fresh = self.get(row.assessment_id)
        self._audit(fresh, actor_id, "C02_DRAFT_UPDATED")
        self.session.commit()
        self.session.refresh(fresh)
        return fresh

    def set_validation(self, row: Component02Assessment, expected_revision: int,
                       status: str, validation: dict[str, Any], actor_id: str) -> Component02Assessment:
        now = datetime.now(timezone.utc)
        result = self.session.execute(
            update(Component02Assessment)
            .where(Component02Assessment.assessment_id == row.assessment_id,
                   Component02Assessment.revision == expected_revision,
                   Component02Assessment.status.in_(["DRAFT", "VALIDATION_FAILED", "VALIDATED_DRAFT", "BLOCKED_BY_SOURCE_DEFINITION"]))
            .values(status=status, validation_json=validation, updated_at=now)
        )
        if result.rowcount != 1:
            self.session.rollback()
            raise HTTPException(status_code=409, detail={"code": "invalid_status_transition_or_revision_conflict", "message": "Assessment changed or does not permit validation."})
        fresh = self.get(row.assessment_id)
        self._audit(fresh, actor_id, f"C02_STATUS_{status}")
        self.session.commit()
        self.session.refresh(fresh)
        return fresh

    def history(self, case_id: int, limit: int, cursor: str | None = None,
                status: str | None = None) -> tuple[list[Component02Assessment], str | None]:
        query = select(Component02Assessment).where(Component02Assessment.case_id == case_id)
        if status:
            query = query.where(Component02Assessment.status == status)
        if cursor:
            marker = self.get(cursor)
            if marker is None or marker.case_id != case_id:
                raise HTTPException(status_code=422, detail={"code": "invalid_cursor", "message": "History cursor is invalid for this case."})
            query = query.where(or_(Component02Assessment.created_at < marker.created_at,
                and_(Component02Assessment.created_at == marker.created_at,
                     Component02Assessment.assessment_id < marker.assessment_id)))
        rows = list(self.session.scalars(query.order_by(Component02Assessment.created_at.desc(),
                                                       Component02Assessment.assessment_id.desc()).limit(limit + 1)))
        more = len(rows) > limit
        rows = rows[:limit]
        next_cursor = rows[-1].assessment_id if more and rows else None
        return rows, next_cursor

    def _audit(self, row: Component02Assessment, actor_id: str, action: str) -> None:
        self.session.add(AuditLog(case_id=row.case_id, officer_id=actor_id, action=action,
            details=f"assessment_id={row.assessment_id}; status={row.status}; revision={row.revision}"))

