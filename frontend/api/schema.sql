-- FinSight AI Real Banking System — PostgreSQL 17+ Schema
-- Run this against a PostgreSQL database (e.g., finsight_banking on port 5433)
-- Note: SQLAlchemy init_db() in frontend/api/db.py also creates these tables automatically.

CREATE TABLE IF NOT EXISTS officers (
    officer_id      VARCHAR(40) PRIMARY KEY,
    email           VARCHAR(160) UNIQUE NOT NULL,
    full_name       VARCHAR(160) NOT NULL,
    branch_code     VARCHAR(40) NOT NULL DEFAULT 'HQ-001',
    role            VARCHAR(80) NOT NULL DEFAULT 'Credit Decision Officer',
    password_hash   VARCHAR(255) NOT NULL,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS loan_cases (
    case_id             SERIAL PRIMARY KEY,
    applicant_reference VARCHAR(64) UNIQUE NOT NULL,
    applicant_name      VARCHAR(160),
    requested_amount    DOUBLE PRECISION,
    annual_income       DOUBLE PRECISION,
    status              VARCHAR(48) NOT NULL DEFAULT 'Pending',
    assigned_officer_id VARCHAR(40) REFERENCES officers(officer_id) ON DELETE SET NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_loan_cases_status ON loan_cases(status);
CREATE INDEX IF NOT EXISTS idx_loan_cases_officer ON loan_cases(assigned_officer_id);

CREATE TABLE IF NOT EXISTS component_assessments (
    assessment_id   SERIAL PRIMARY KEY,
    case_id         INTEGER NOT NULL REFERENCES loan_cases(case_id) ON DELETE CASCADE,
    component_code  VARCHAR(16) NOT NULL, -- 'CR_01', 'FI_02', 'MR_03', 'FC_04'
    summary_label   VARCHAR(120),
    score_numeric   DOUBLE PRECISION,
    payload_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
    assessed_by     VARCHAR(40) REFERENCES officers(officer_id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_assessments_case_comp ON component_assessments(case_id, component_code);

CREATE TABLE IF NOT EXISTS underwriting_decisions (
    decision_id     SERIAL PRIMARY KEY,
    case_id         INTEGER NOT NULL REFERENCES loan_cases(case_id) ON DELETE CASCADE,
    officer_id      VARCHAR(40) REFERENCES officers(officer_id) ON DELETE SET NULL,
    decision        VARCHAR(64) NOT NULL,
    notes           TEXT NOT NULL DEFAULT '',
    decided_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    log_id          SERIAL PRIMARY KEY,
    case_id         INTEGER REFERENCES loan_cases(case_id) ON DELETE CASCADE,
    officer_id      VARCHAR(40),
    action          VARCHAR(80) NOT NULL,
    details         TEXT NOT NULL DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS notifications (
    notification_id   SERIAL PRIMARY KEY,
    title             VARCHAR(160) NOT NULL,
    detail            TEXT NOT NULL,
    target_officer_id VARCHAR(40),
    priority          VARCHAR(24) NOT NULL DEFAULT 'info',
    created_by        VARCHAR(40) REFERENCES officers(officer_id) ON DELETE SET NULL,
    is_active         BOOLEAN NOT NULL DEFAULT TRUE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
