CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

CREATE TABLE IF NOT EXISTS chat_turns (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id UUID NOT NULL,
    user_message TEXT NOT NULL,
    assistant_message TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    price NUMERIC,
    latency_ms INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE chat_turns IS '사용자와 어시스턴트 간의 Q/A 턴 저장';
COMMENT ON COLUMN chat_turns.id IS '턴 고유 식별자';
COMMENT ON COLUMN chat_turns.session_id IS '대화 세션 식별자';
COMMENT ON COLUMN chat_turns.user_message IS '사용자 질문';
COMMENT ON COLUMN chat_turns.assistant_message IS '어시스턴트 답변';
COMMENT ON COLUMN chat_turns.prompt_tokens IS '입력 토큰 수';
COMMENT ON COLUMN chat_turns.completion_tokens IS '출력 토큰 수';
COMMENT ON COLUMN chat_turns.total_tokens IS '총 토큰 수';
COMMENT ON COLUMN chat_turns.price IS 'LLM 호출 비용(USD)';
COMMENT ON COLUMN chat_turns.latency_ms IS '응답 지연 시간(ms)';
COMMENT ON COLUMN chat_turns.created_at IS '생성 시각';
COMMENT ON COLUMN chat_turns.updated_at IS '수정 시각';

CREATE INDEX IF NOT EXISTS idx_chat_turns_session_created
    ON chat_turns (session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS workflow_node_io (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    chat_turn_id UUID NOT NULL,
    node_key TEXT NOT NULL,
    status TEXT NOT NULL,
    input JSONB NOT NULL DEFAULT '{}',
    output JSONB,
    error JSONB,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    price NUMERIC,
    latency_ms INTEGER,
    finished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE workflow_node_io IS '워크플로우 노드별 입출력 기록';
COMMENT ON COLUMN workflow_node_io.id IS '노드 실행 고유 식별자';
COMMENT ON COLUMN workflow_node_io.chat_turn_id IS '연결된 chat_turns.id';
COMMENT ON COLUMN workflow_node_io.node_key IS '노드 식별자 (classifier, retriever, generator 등)';
COMMENT ON COLUMN workflow_node_io.status IS '실행 상태 (success/error)';
COMMENT ON COLUMN workflow_node_io.input IS '노드 입력 데이터';
COMMENT ON COLUMN workflow_node_io.output IS '노드 출력 데이터';
COMMENT ON COLUMN workflow_node_io.error IS '에러 정보';
COMMENT ON COLUMN workflow_node_io.prompt_tokens IS '입력 토큰 수';
COMMENT ON COLUMN workflow_node_io.completion_tokens IS '출력 토큰 수';
COMMENT ON COLUMN workflow_node_io.total_tokens IS '총 토큰 수';
COMMENT ON COLUMN workflow_node_io.price IS 'LLM 호출 비용(USD)';
COMMENT ON COLUMN workflow_node_io.latency_ms IS '노드 실행 시간(ms)';
COMMENT ON COLUMN workflow_node_io.finished_at IS '노드 실행 완료 시각';
COMMENT ON COLUMN workflow_node_io.created_at IS '노드 실행 시작 시각';

CREATE INDEX IF NOT EXISTS idx_workflow_node_io_turn_created
    ON workflow_node_io (chat_turn_id, created_at DESC);
