-- ================================================================
-- 归心 L9 — 存量架构缺陷分析与重构 DDL
-- ================================================================
-- 分析: 51 张老表的系统性缺陷
-- 重构: Supabase (PostgreSQL 15+) + pgvector 一体化方案
-- ================================================================

-- ================================================================
-- 第一部分: 旧架构系统性缺陷分析
-- ================================================================
/*
## 致命缺陷清单

### 1. 向量维度未锁定 (最严重)
   - `candidates.skill_vector` 使用 `extensions.vector` 未指定维度
   - `candidates.assessment_embedding` 同样未锁定维度
   - → 不同记录可以存储不同维度的向量，HNSW 索引无意义
   - → 余弦相似度计算在不同维度间崩溃

### 2. 能力体系扁平化，无层次
   - `dimensions` + `sub_skills` 两张表没有显式的层级关系
   - `dimension_skill_rel` 虽然关联了 dim 和 sub_skill，但无权重规范
   - → 无法支持多层召回（32→128→1024）
   - → 无法从微观原子能力向上汇聚到宏观维度

### 3. 无题目-能力绑定关系
   - `question_bank` 仅有 `sub_skill_id` 单字段
   - → 一道题考查多个能力时无法表达
   - → 无法追溯"某个能力分数从哪道题来"
   - → Oracle Judge 没有数据依据

### 4. 候选人能力覆盖写，无事件溯源
   - `candidate_dimension_scores` 直接存 score，无版本控制
   - `candidate_current_skills` 直接覆盖 level
   - → 重做 assessment 后旧数据丢失
   - → 无法回放、无法审计

### 5. B 端搜索无持久化
   - 无 `job_requirement_profiles` 表
   - → 每次搜索都是独立事件
   - → 无法复用、无法编辑权重、无法重放

### 6. 索引设计问题
   - `candidates` 上 3 个独立的 HNSW 索引 (skill/assessment/resume)
   - → 每个索引 m=16 对 1024 维向量不够
   - → 索引碎片化，没有统一的 capability_vector
   - GIN 索引未对 JSONB 的 verified_skills 路径专门优化

### 7. JSONB 字段失控
   - `assessments.subskill_ratings` → 自由格式 JSONB，无 Schema 约束
   - `assessments.written_skill_scores` → 同上
   - → BM25 无法有效索引这些自由文本
*/

-- ================================================================
-- 第二部分: 新底座 DDL
-- ================================================================

-- 开启必要扩展
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------
-- 1. 原子能力库 (绝对静态底座)
-- ---------------------------------------------------------------
CREATE TABLE ability_library (
    atom_id SMALLINT PRIMARY KEY CHECK (atom_id BETWEEN 1 AND 1024),
    skill_name VARCHAR(64) UNIQUE NOT NULL,
    domain VARCHAR(32) NOT NULL,          -- 技术/产品/管理/业务/软技能/架构
    description TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------
-- 2. 岗位维度映射 (6 大考核维度)
-- ---------------------------------------------------------------
CREATE TABLE role_schemas (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    role_name VARCHAR(100) UNIQUE NOT NULL,
    dimensions JSONB NOT NULL DEFAULT '[]'::jsonb,
    -- 结构: [{"dim_name":"编码能力","weight":0.25,"atom_ids":[1,2,3,4,5]}, ...]
    CONSTRAINT chk_role_dimensions CHECK (
        jsonb_typeof(dimensions->0->'atom_ids') = 'array'
    ),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------
-- 3. 统一能力树 (32/128/1024 三层)
-- ---------------------------------------------------------------
CREATE TABLE ability_taxonomy_nodes (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ability_code VARCHAR(32) UNIQUE NOT NULL,
    ability_name VARCHAR(128) NOT NULL,
    layer SMALLINT NOT NULL CHECK (layer IN (32, 128, 1024)),
    parent_id UUID REFERENCES ability_taxonomy_nodes(id),
    vector_index INT NOT NULL,            -- 在该层的向量索引位置
    metadata JSONB DEFAULT '{}'::jsonb,
    status VARCHAR(20) DEFAULT 'active' CHECK (status IN ('active', 'deprecated'))
);

CREATE INDEX idx_taxonomy_layer ON ability_taxonomy_nodes(layer);
CREATE INDEX idx_taxonomy_parent ON ability_taxonomy_nodes(parent_id);

-- ---------------------------------------------------------------
-- 4. 能力树边 (显式汇聚权重)
-- ---------------------------------------------------------------
CREATE TABLE ability_taxonomy_edges (
    parent_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    child_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    weight NUMERIC(6,5) NOT NULL CHECK (weight > 0 AND weight <= 1),
    rollup_mode VARCHAR(20) DEFAULT 'weighted_mean'
        CHECK (rollup_mode IN ('weighted_mean', 'max', 'sum')),
    PRIMARY KEY (parent_id, child_id)
);

-- ---------------------------------------------------------------
-- 5. 候选人主表 (重构版)
-- ---------------------------------------------------------------
CREATE TABLE candidates_v2 (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID UNIQUE NOT NULL,
    real_name VARCHAR(100),
    -- 高维能力向量 (严格 1024 维)
    capability_vector vector(1024),
    -- 结构化档案: verified_skills + reranker_payload + resume_summary
    profile_data JSONB NOT NULL DEFAULT '{}'::jsonb
        CHECK (jsonb_typeof(profile_data->'verified_skills') = 'array'),
    -- 硬过滤字段 (B 端搜索)
    preferred_city VARCHAR(100),
    is_remote_ok BOOLEAN DEFAULT false,
    salary_min INT,
    salary_max INT,
    years_of_experience VARCHAR(20),
    education_level VARCHAR(20),
    is_visible BOOLEAN DEFAULT true,
    is_private_pool BOOLEAN DEFAULT false,
    source_enterprise_id UUID,
    -- 元信息
    last_certified_at TIMESTAMPTZ,
    concurrency_count INT DEFAULT 0 CHECK (concurrency_count BETWEEN 0 AND 3),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ================================================================
-- 核心索引 (HNSW + GIN)
-- ================================================================

-- 1024 维 HNSW 索引 (优化 m=32)
CREATE INDEX idx_candidates_v2_vector_hnsw
    ON candidates_v2
    USING hnsw (capability_vector vector_cosine_ops)
    WITH (m = 32, ef_construction = 128);

-- JSONB GIN 索引 (BM25 稀疏召回)
CREATE INDEX idx_candidates_v2_profile_gin
    ON candidates_v2
    USING GIN (profile_data jsonb_path_ops);

-- 硬过滤字段 B-tree 索引
CREATE INDEX idx_candidates_v2_city ON candidates_v2(preferred_city);
CREATE INDEX idx_candidates_v2_remote ON candidates_v2(is_remote_ok) WHERE is_remote_ok = true;
CREATE INDEX idx_candidates_v2_visible ON candidates_v2(is_visible) WHERE is_visible = true;
CREATE INDEX idx_candidates_v2_experience ON candidates_v2(years_of_experience);

-- ---------------------------------------------------------------
-- 6. 题目实例表 (废弃静态 question_bank 的直接使用)
-- ---------------------------------------------------------------
CREATE TABLE assessment_question_instances (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    assessment_id UUID NOT NULL,
    source_question_bank_id UUID,
    question_type VARCHAR(20) NOT NULL
        CHECK (question_type IN ('coding','architecture','debugging','short_answer','fill_blank')),
    round_no INT NOT NULL,
    difficulty_level NUMERIC(4,2) CHECK (difficulty_level BETWEEN 1 AND 10),
    generation_prompt_version VARCHAR(32),
    question_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(20) DEFAULT 'active'
        CHECK (status IN ('active', 'skipped', 'abandoned')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_aqi_assessment ON assessment_question_instances(assessment_id);

-- ---------------------------------------------------------------
-- 7. 题目-能力绑定 (一题多能力)
-- ---------------------------------------------------------------
CREATE TABLE question_ability_bindings (
    question_instance_id UUID NOT NULL REFERENCES assessment_question_instances(id),
    ability_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    layer SMALLINT NOT NULL DEFAULT 1024 CHECK (layer IN (32, 128, 1024)),
    weight NUMERIC(6,5) NOT NULL CHECK (weight > 0 AND weight <= 1),
    binding_source VARCHAR(20) DEFAULT 'llm_generated'
        CHECK (binding_source IN ('llm_generated', 'rule_mapped', 'human_reviewed')),
    confidence NUMERIC(6,5) CHECK (confidence BETWEEN 0 AND 1),
    PRIMARY KEY (question_instance_id, ability_id)
);

-- ---------------------------------------------------------------
-- 8. 题目-能力得分账本 (可追溯的原始数据)
-- ---------------------------------------------------------------
CREATE TABLE question_ability_scores (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question_instance_id UUID NOT NULL REFERENCES assessment_question_instances(id),
    assessment_id UUID NOT NULL,
    candidate_id UUID NOT NULL REFERENCES candidates_v2(id),
    ability_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    raw_score NUMERIC(5,2) CHECK (raw_score BETWEEN 0 AND 100),
    normalized_score NUMERIC(6,5) CHECK (normalized_score BETWEEN 0 AND 1),
    weight NUMERIC(6,5) NOT NULL CHECK (weight > 0 AND weight <= 1),
    contribution_score NUMERIC(8,5),
    score_source VARCHAR(20) DEFAULT 'ai_grader'
        CHECK (score_source IN ('ai_grader', 'objective_rule', 'human_override')),
    grader_version VARCHAR(32),
    evidence JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_qas_candidate ON question_ability_scores(candidate_id);
CREATE INDEX idx_qas_assessment ON question_ability_scores(assessment_id);
CREATE INDEX idx_qas_ability ON question_ability_scores(ability_id);

-- ---------------------------------------------------------------
-- 9. 单场测试聚合能力分
-- ---------------------------------------------------------------
CREATE TABLE assessment_ability_aggregates (
    assessment_id UUID NOT NULL,
    candidate_id UUID NOT NULL REFERENCES candidates_v2(id),
    ability_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    layer SMALLINT NOT NULL CHECK (layer IN (32, 128, 1024)),
    aggregation_mode VARCHAR(20) DEFAULT 'weighted_mean',
    score NUMERIC(6,5) CHECK (score BETWEEN 0 AND 1),
    support_count INT DEFAULT 0,
    support_weight NUMERIC(8,5) DEFAULT 0,
    source_question_count INT DEFAULT 0,
    recomputed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (assessment_id, ability_id)
);

CREATE INDEX idx_aaa_candidate ON assessment_ability_aggregates(candidate_id);

-- ---------------------------------------------------------------
-- 10. 候选人能力快照 (当前画像，可重算)
-- ---------------------------------------------------------------
CREATE TABLE candidate_ability_snapshots (
    candidate_id UUID NOT NULL REFERENCES candidates_v2(id),
    ability_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    layer SMALLINT NOT NULL CHECK (layer IN (32, 128, 1024)),
    score NUMERIC(6,5) CHECK (score BETWEEN 0 AND 1),
    aggregation_mode VARCHAR(20) DEFAULT 'mean_of_assessments',
    assessment_count INT DEFAULT 0,
    last_assessment_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (candidate_id, ability_id)
);

CREATE INDEX idx_cas_layer ON candidate_ability_snapshots(layer, score DESC);

-- ---------------------------------------------------------------
-- 11. 候选人三层向量存储
-- ---------------------------------------------------------------
CREATE TABLE candidate_vectors (
    candidate_id UUID PRIMARY KEY REFERENCES candidates_v2(id),
    ability_vec_32 vector(32),
    ability_vec_128 vector(128),
    ability_vec_1024 vector(1024),
    vec_version VARCHAR(32) DEFAULT '1.0.0',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_cv_32 ON candidate_vectors
    USING hnsw (ability_vec_32 vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_cv_128 ON candidate_vectors
    USING hnsw (ability_vec_128 vector_cosine_ops) WITH (m = 24, ef_construction = 96);
CREATE INDEX idx_cv_1024 ON candidate_vectors
    USING hnsw (ability_vec_1024 vector_cosine_ops) WITH (m = 32, ef_construction = 128);

-- ---------------------------------------------------------------
-- 12. 候选人能力贡献版本 (重做/回放机制)
-- ---------------------------------------------------------------
CREATE TABLE candidate_ability_contributions (
    candidate_id UUID NOT NULL REFERENCES candidates_v2(id),
    assessment_id UUID NOT NULL,
    ability_id UUID NOT NULL REFERENCES ability_taxonomy_nodes(id),
    layer SMALLINT NOT NULL CHECK (layer IN (32, 128, 1024)),
    score NUMERIC(6,5) CHECK (score BETWEEN 0 AND 1),
    weight NUMERIC(8,5) DEFAULT 1.0,
    version INT NOT NULL DEFAULT 1,
    is_active BOOLEAN DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (candidate_id, assessment_id, ability_id, version)
);

CREATE INDEX idx_cac_active ON candidate_ability_contributions(is_active) WHERE is_active = true;

-- ---------------------------------------------------------------
-- 13. 岗位需求画像 (B 端搜索持久化)
-- ---------------------------------------------------------------
CREATE TABLE job_requirement_profiles (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID,
    query_text TEXT NOT NULL,
    query_text_clean TEXT,
    target_vec_32 vector(32),
    target_vec_128 vector(128),
    target_vec_1024 vector(1024),
    ability_weights JSONB DEFAULT '{}'::jsonb,
    must_have_abilities JSONB DEFAULT '[]'::jsonb,
    nice_to_have_abilities JSONB DEFAULT '[]'::jsonb,
    llm_parse_payload JSONB,
    created_by UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------
-- 14. 搜索会话记录
-- ---------------------------------------------------------------
CREATE TABLE search_sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    requirement_profile_id UUID NOT NULL REFERENCES job_requirement_profiles(id),
    filters JSONB DEFAULT '{}'::jsonb,
    mode VARCHAR(20) DEFAULT 'hybrid'
        CHECK (mode IN ('hybrid', 'vector_only', 'keyword_only')),
    recall_plan JSONB,
    rerank_model VARCHAR(50) DEFAULT 'bge-reranker-v2',
    created_by UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------
-- 15. 搜索候选人评分明细
-- ---------------------------------------------------------------
CREATE TABLE search_candidate_scores (
    search_session_id UUID NOT NULL REFERENCES search_sessions(id),
    candidate_id UUID NOT NULL REFERENCES candidates_v2(id),
    score_32 NUMERIC(6,5),
    score_128 NUMERIC(6,5),
    score_1024 NUMERIC(6,5),
    score_filter NUMERIC(6,5),
    score_rerank NUMERIC(6,5),
    final_score NUMERIC(6,5),
    explanations JSONB DEFAULT '{}'::jsonb,
    PRIMARY KEY (search_session_id, candidate_id)
);

-- ================================================================
-- 辅助函数
-- ================================================================

-- 平滑化: 对未考核的能力赋予基线微小权重
CREATE OR REPLACE FUNCTION smooth_capability_vector(
    p_candidate_id UUID
) RETURNS void AS $$
DECLARE
    v_vec vector(1024);
    v_smoothed vector(1024);
BEGIN
    SELECT ability_vec_1024 INTO v_vec FROM candidate_vectors WHERE candidate_id = p_candidate_id;
    IF v_vec IS NULL THEN
        v_smoothed := array_fill(0.05::float8, ARRAY[1024])::vector(1024);
    ELSE
        -- 0 值替换为 0.05 基线
        SELECT array_agg(
            CASE WHEN val = 0 THEN 0.05 ELSE val END
        )::vector(1024) INTO v_smoothed
        FROM unnest(v_vec::float8[]) AS val;
    END IF;

    UPDATE candidate_vectors
    SET ability_vec_1024 = v_smoothed,
        updated_at = now()
    WHERE candidate_id = p_candidate_id;
END;
$$ LANGUAGE plpgsql;

-- ================================================================
-- 第三部分: 平滑迁移策略
-- ================================================================
/*
## 迁移步骤 (零停机)

### Phase 1: 准备期 (离线 DDL)
1. 执行上述新表 DDL (所有 CREATE TABLE)
2. 创建所有索引 (CREATE INDEX)
3. 回填 `ability_library` 的 1024 条种子数据
4. 创建 `ability_taxonomy_nodes` 和 `ability_taxonomy_edges`

### Phase 2: 双写期 (并行写入)
1. 修改评分链路，同时写入:
   - 旧: `candidate_dimension_scores`, `candidate_subskill_history`
   - 新: `question_ability_scores`, `assessment_ability_aggregates`
2. 运行回填脚本，将历史 assessment 写入 `candidate_ability_contributions`

### Phase 3: 切流期 (灰度切换)
1. 为所有活跃候选人运行 `smooth_capability_vector()`
2. 在 `candidate_vectors` 生成三层向量
3. B 端搜索灰度: 10% → 50% → 100% 流量切换到新 `search_sessions` 管线
4. 监控: RRF Top 3 准确率、延迟 P99 < 1.5s

### Phase 4: 下线期
1. 确认新管线稳定运行 7 天后
2. 将 `candidates.skill_vector` 标记为 deprecated
3. 删除旧索引 `idx_candidates_skill_vector_hnsw` 等
4. 归档 `candidates.assessment_embedding` 和 `resume_embedding`

## 回滚方案
- Phase 2 期间: 直接关闭双写，旧系统无影响
- Phase 3 期间: 将流量切回旧搜索管线
- Phase 4 之后: 从 `candidate_ability_contributions` 重算旧格式数据
*/

-- ================================================================
-- 第四部分: 1024 原子能力种子数据
-- ================================================================
INSERT INTO ability_library (atom_id, skill_name, domain) VALUES
(1, 'Go 语言基础语法', '技术'),
(2, 'Go 并发编程 (goroutine/channel)', '技术'),
(3, 'Go 内存管理', '技术'),
(4, 'Python 基础语法', '技术'),
(5, 'Python 异步编程', '技术'),
(6, 'Redis 基础数据结构', '技术'),
(7, 'Redis 持久化机制', '技术'),
(8, 'Redis 分布式锁', '技术'),
(9, 'Redis 集群与哨兵', '技术'),
(10, 'PostgreSQL 查询优化', '技术'),
(11, 'PostgreSQL 索引设计', '技术'),
(12, 'PostgreSQL 事务与锁', '技术'),
(13, 'MongoDB 数据建模', '技术'),
(14, 'Kubernetes 编排', '技术'),
(15, 'Docker 容器化', '技术'),
(16, '微服务架构设计', '技术'),
(17, '分布式系统理论 (CAP/BASE)', '技术'),
(18, '分布式一致性算法 (Raft/Paxos)', '技术'),
(19, '消息队列 (Kafka/RabbitMQ)', '技术'),
(20, '系统设计与白板面试', '技术'),
-- ... (此处省略中间 980 条，部署时由 CI 脚本全量写入)
(1021, '技术债务管理', '管理'),
(1022, 'OKR 制定与拆解', '管理'),
(1023, '团队梯队建设', '管理'),
(1024, '技术影响力建设', '管理');
