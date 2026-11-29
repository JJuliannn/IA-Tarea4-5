-- =====================================================================
-- Tarea 04-05 - Base de datos transaccional FICTICIA + memoria + auditoría
-- Se ejecuta automáticamente al crear el contenedor de Postgres.
-- NINGÚN dato aquí es real.
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------------
-- 1. Dominio transaccional ficticio
-- ---------------------------------------------------------------------
CREATE TABLE customers (
    customer_id   VARCHAR(12) PRIMARY KEY,           -- ej. CUST-000123
    full_name     VARCHAR(120) NOT NULL,             -- SENSIBLE: nunca se expone completo
    national_id   VARCHAR(20)  NOT NULL UNIQUE,      -- SENSIBLE: nunca se expone
    email         VARCHAR(120) NOT NULL,             -- SENSIBLE: nunca se expone
    phone         VARCHAR(30)  NOT NULL,             -- SENSIBLE: nunca se expone
    country       CHAR(2)      NOT NULL,
    segment       VARCHAR(20)  NOT NULL CHECK (segment IN ('RETAIL','PYME','CORPORATE')),
    risk_level    VARCHAR(10)  NOT NULL CHECK (risk_level IN ('LOW','MEDIUM','HIGH')),
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE accounts (
    account_id     VARCHAR(12) PRIMARY KEY,          -- ej. ACC-000123
    customer_id    VARCHAR(12) NOT NULL REFERENCES customers(customer_id),
    account_number VARCHAR(20) NOT NULL UNIQUE,      -- SENSIBLE: sólo últimos 4 dígitos
    account_type   VARCHAR(20) NOT NULL CHECK (account_type IN ('CHECKING','SAVINGS','CREDIT_CARD')),
    currency       CHAR(3)     NOT NULL,
    status         VARCHAR(10) NOT NULL DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','FROZEN','CLOSED')),
    opened_at      DATE        NOT NULL
);

CREATE TABLE transactions (
    transaction_id VARCHAR(14) PRIMARY KEY,          -- ej. TX-0000001234
    account_id     VARCHAR(12)   NOT NULL REFERENCES accounts(account_id),
    ts             TIMESTAMPTZ   NOT NULL,
    amount         NUMERIC(14,2) NOT NULL CHECK (amount > 0),
    currency       CHAR(3)       NOT NULL,
    tx_type        VARCHAR(20)   NOT NULL CHECK (tx_type IN ('PURCHASE','TRANSFER','WITHDRAWAL','DEPOSIT','PAYMENT')),
    channel        VARCHAR(20)   NOT NULL CHECK (channel IN ('POS','ONLINE','ATM','MOBILE','BRANCH')),
    merchant       VARCHAR(80),
    category       VARCHAR(40),
    country        CHAR(2)       NOT NULL,
    city           VARCHAR(60),
    status         VARCHAR(10)   NOT NULL CHECK (status IN ('APPROVED','FAILED','REVERSED')),
    is_flagged     BOOLEAN       NOT NULL DEFAULT FALSE,
    flag_reasons   TEXT[]        NOT NULL DEFAULT '{}',
    risk_score     SMALLINT      NOT NULL DEFAULT 0 CHECK (risk_score BETWEEN 0 AND 100)
);
CREATE INDEX idx_tx_ts        ON transactions(ts);
CREATE INDEX idx_tx_account   ON transactions(account_id, ts);
CREATE INDEX idx_tx_flagged   ON transactions(is_flagged, ts);

CREATE TABLE fraud_cases (
    case_id        VARCHAR(14) PRIMARY KEY DEFAULT ('CASE-' || upper(substr(md5(random()::text), 1, 8))),
    transaction_id VARCHAR(14) NOT NULL REFERENCES transactions(transaction_id),
    reason         TEXT        NOT NULL,
    severity       VARCHAR(10) NOT NULL CHECK (severity IN ('LOW','MEDIUM','HIGH','CRITICAL')),
    status         VARCHAR(15) NOT NULL DEFAULT 'OPEN' CHECK (status IN ('OPEN','IN_REVIEW','CLOSED_FRAUD','CLOSED_OK')),
    created_by     VARCHAR(60) NOT NULL,
    justification  TEXT        NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Reglas de uso de herramientas (entidad exigida por el enunciado, sección III-H).
-- El MCP Server las lee al arrancar y las aplica; también se exponen como herramienta.
CREATE TABLE tool_usage_rules (
    rule_code    VARCHAR(30) PRIMARY KEY,
    applies_to   VARCHAR(60) NOT NULL,        -- nombre de herramienta MCP o '*'
    description  TEXT        NOT NULL,
    param_value  VARCHAR(40),                 -- valor numérico/configurable de la regla
    enabled      BOOLEAN     NOT NULL DEFAULT TRUE
);

-- ---------------------------------------------------------------------
-- 2. Trazabilidad: auditoría del MCP y registro de llamadas entre agentes
-- ---------------------------------------------------------------------
CREATE TABLE mcp_audit_log (
    id             BIGSERIAL PRIMARY KEY,
    ts             TIMESTAMPTZ NOT NULL DEFAULT now(),
    tool_name      VARCHAR(60) NOT NULL,
    agent_name     VARCHAR(60) NOT NULL,
    session_id     VARCHAR(64),
    trace_id       VARCHAR(64),
    justification  TEXT,
    params         JSONB       NOT NULL DEFAULT '{}',
    decision       VARCHAR(10) NOT NULL CHECK (decision IN ('ALLOWED','REJECTED','ERROR')),
    rules_applied  TEXT[]      NOT NULL DEFAULT '{}',
    rows_returned  INTEGER     NOT NULL DEFAULT 0,
    message        TEXT,
    latency_ms     INTEGER
);
CREATE INDEX idx_audit_ts ON mcp_audit_log(ts);

CREATE TABLE agent_call_log (
    id           BIGSERIAL PRIMARY KEY,
    ts           TIMESTAMPTZ NOT NULL DEFAULT now(),
    task_id      VARCHAR(64) NOT NULL,
    session_id   VARCHAR(64),
    trace_id     VARCHAR(64),
    sender       VARCHAR(60) NOT NULL,
    receiver     VARCHAR(60) NOT NULL,
    skill        VARCHAR(60),
    justification TEXT,
    input        JSONB,
    output       JSONB,
    status       VARCHAR(12) NOT NULL,
    latency_ms   INTEGER,
    error        TEXT
);
CREATE INDEX idx_agentcall_session ON agent_call_log(session_id, ts);

-- ---------------------------------------------------------------------
-- 3. Memoria conversacional (temporal de sesión + histórica persistente)
-- ---------------------------------------------------------------------
CREATE TABLE chat_sessions (
    session_id   VARCHAR(64) PRIMARY KEY,
    user_id      VARCHAR(60) NOT NULL,
    title        VARCHAR(200),
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_activity TIMESTAMPTZ NOT NULL DEFAULT now(),
    summary      TEXT,                       -- lo llena el Agente Resumidor
    summary_at   TIMESTAMPTZ
);

CREATE TABLE chat_messages (
    id          BIGSERIAL PRIMARY KEY,
    session_id  VARCHAR(64) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role        VARCHAR(10) NOT NULL CHECK (role IN ('user','assistant','system')),
    content     TEXT        NOT NULL,
    agent       VARCHAR(60),                 -- agente que produjo la respuesta
    topics      TEXT[]      NOT NULL DEFAULT '{}',
    metadata    JSONB       NOT NULL DEFAULT '{}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    search_tsv  TSVECTOR
);
CREATE INDEX idx_msg_session ON chat_messages(session_id, created_at);
CREATE INDEX idx_msg_tsv     ON chat_messages USING GIN(search_tsv);

-- unaccent no es IMMUTABLE, por eso se calcula el tsvector con un trigger
CREATE FUNCTION chat_messages_tsv() RETURNS trigger AS $$
BEGIN
    NEW.search_tsv := to_tsvector('spanish', unaccent(lower(NEW.content)));
    RETURN NEW;
END $$ LANGUAGE plpgsql;
CREATE TRIGGER trg_chat_messages_tsv BEFORE INSERT OR UPDATE OF content ON chat_messages
    FOR EACH ROW EXECUTE FUNCTION chat_messages_tsv();

-- ---------------------------------------------------------------------
-- 4. Protección a nivel de base de datos (defensa en profundidad)
-- ---------------------------------------------------------------------
-- Las transacciones existentes NO se pueden modificar ni borrar.
CREATE FUNCTION forbid_tx_changes() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'Las transacciones son inmutables (regla NO_TX_MODIFICATION)';
END $$ LANGUAGE plpgsql;
CREATE TRIGGER trg_tx_immutable BEFORE UPDATE OR DELETE ON transactions
    FOR EACH ROW EXECUTE FUNCTION forbid_tx_changes();

-- Rol de mínimo privilegio que usa el MCP Server.
-- Sólo lectura sobre el dominio; sólo INSERT en casos y auditoría.
CREATE ROLE mcp_reader LOGIN PASSWORD 'mcp_reader_pwd';
GRANT CONNECT ON DATABASE fintrack TO mcp_reader;
GRANT USAGE ON SCHEMA public TO mcp_reader;
GRANT SELECT ON customers, accounts, transactions, fraud_cases, tool_usage_rules TO mcp_reader;
GRANT INSERT ON fraud_cases, mcp_audit_log TO mcp_reader;
GRANT USAGE, SELECT ON SEQUENCE mcp_audit_log_id_seq TO mcp_reader;

-- Rol de la aplicación (agentes/memoria). NO tiene acceso a las tablas del dominio:
-- la única vía para ver transacciones es el MCP Server.
CREATE ROLE app_user LOGIN PASSWORD 'app_user_pwd';
GRANT CONNECT ON DATABASE fintrack TO app_user;
GRANT USAGE ON SCHEMA public TO app_user;
GRANT SELECT, INSERT, UPDATE ON chat_sessions, chat_messages, agent_call_log TO app_user;
GRANT SELECT ON mcp_audit_log TO app_user;  -- p/ "¿ya consultamos transacciones sospechosas hoy?"
GRANT USAGE, SELECT ON SEQUENCE chat_messages_id_seq, agent_call_log_id_seq TO app_user;
