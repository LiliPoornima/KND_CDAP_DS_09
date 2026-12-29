-- Component 02 draft persistence. Customer identity remains in loan_cases.
-- Audit events are written to the existing audit_logs table in the same transaction.
CREATE TABLE IF NOT EXISTS component02_assessments (
    assessment_id VARCHAR(36) PRIMARY KEY,
    case_id INTEGER NOT NULL REFERENCES loan_cases(case_id) ON DELETE CASCADE,
    created_by_officer_id VARCHAR(40) REFERENCES officers(officer_id) ON DELETE SET NULL,
    branch_reference VARCHAR(40),
    status VARCHAR(40) NOT NULL DEFAULT 'DRAFT',
    form_schema_version VARCHAR(40) NOT NULL,
    assessment_contract_version VARCHAR(40) NOT NULL,
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    responses_json JSONB NOT NULL DEFAULT '{}',
    validation_json JSONB NOT NULL DEFAULT '{}',
    client_request_id VARCHAR(80),
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_component02_assessments_case_id
    ON component02_assessments (case_id);

CREATE INDEX IF NOT EXISTS ix_component02_assessments_updated_at
    ON component02_assessments (updated_at);

CREATE UNIQUE INDEX IF NOT EXISTS uq_component02_officer_client_request
    ON component02_assessments (created_by_officer_id, client_request_id)
    WHERE client_request_id IS NOT NULL;
