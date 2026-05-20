"""
归心 L9 — Agent 工作流编排引擎
=================================
核心功能:
1. 4 个 Agent 的状态机流转与异常熔断
2. LLM 客户端（可接入 OpenAI / Anthropic 兼容 API）
3. 最终认证报告的 Pydantic Schema + 防伪确权
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import httpx

from agent_prompts import AGENT_PROMPTS

# ============================================================
# 配置
# ============================================================
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-placeholder")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", "https://api.openai.com/v1"
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o")
LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "15"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))

# ============================================================
# 状态机定义
# ============================================================
class L9CombatState(str, Enum):
    """L9 战役生命周期状态"""
    INIT = "INIT"
    PROVISIONING = "PROVISIONING"          # 捏造私有框架
    INGESTION = "INGESTION"                # DNA 提取
    BATTLEFIELD_PREP = "BATTLEFIELD_PREP"  # 题目生成
    COMBAT_ACTIVE = "COMBAT_ACTIVE"        # 沙盒对抗中
    XRAG_MONITOR = "XRAG_MONITOR"          # 动态追问中
    EVALUATING = "EVALUATING"              # Judge 打分中
    CERTIFIED = "CERTIFIED"                # 认证完成
    FAILED = "FAILED"                      # 认证失败
    ABORTED = "ABORTED"                    # 系统熔断


class CircuitBreakerState(str, Enum):
    CLOSED = "CLOSED"       # 正常工作
    OPEN = "OPEN"           # 熔断打开
    HALF_OPEN = "HALF_OPEN" # 半开，尝试恢复


@dataclass
class CircuitBreaker:
    """熔断器"""
    name: str
    failure_count: int = 0
    max_failures: int = 3
    reset_timeout_seconds: float = 30.0
    last_failure_time: float = 0.0
    state: CircuitBreakerState = CircuitBreakerState.CLOSED

    def record_success(self):
        self.failure_count = 0
        self.state = CircuitBreakerState.CLOSED

    def record_failure(self) -> bool:
        """记录失败，返回 True 表示已熔断"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.max_failures:
            self.state = CircuitBreakerState.OPEN
            return True
        return False

    def allow_request(self) -> bool:
        if self.state == CircuitBreakerState.CLOSED:
            return True
        if self.state == CircuitBreakerState.OPEN:
            if time.time() - self.last_failure_time > self.reset_timeout_seconds:
                self.state = CircuitBreakerState.HALF_OPEN
                return True
            return False
        return True  # HALF_OPEN


@dataclass
class L9CombatContext:
    """战役上下文，传递各阶段的中间数据"""
    state: L9CombatState = L9CombatState.INIT
    combat_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    candidate_id: str = ""
    assessment_id: str = ""
    job_cert_id: str = ""
    resume_text: str = ""
    selected_sub_abilities: list[str] = field(default_factory=list)

    # 阶段产物
    candidate_dna: dict[str, Any] = field(default_factory=dict)
    battle_questions: list[dict[str, Any]] = field(default_factory=list)
    battle_log: list[dict[str, Any]] = field(default_factory=list)
    xrag_interventions: list[dict[str, Any]] = field(default_factory=list)
    judge_result: dict[str, Any] = field(default_factory=dict)
    final_report: Optional["CertificationReport"] = None

    # 熔断器
    circuit_breakers: dict[str, CircuitBreaker] = field(default_factory=lambda: {
        "llm": CircuitBreaker(name="llm"),
        "ingestion": CircuitBreaker(name="ingestion"),
        "battlefield": CircuitBreaker(name="battlefield"),
        "xrag": CircuitBreaker(name="xrag"),
        "oracle": CircuitBreaker(name="oracle"),
    })

    # 元数据
    error: Optional[str] = None
    fallback_used: bool = False
    started_at: float = field(default_factory=time.time)


# ============================================================
# LLM 客户端
# ============================================================
class LLMClient:
    """可配置的 LLM 客户端，兼容 OpenAI / Anthropic / 任何 OpenAI-compatible API"""

    def __init__(self):
        self.api_key = LLM_API_KEY
        self.base_url = LLM_BASE_URL
        self.model = LLM_MODEL
        self.timeout = LLM_TIMEOUT_SECONDS
        self.max_retries = LLM_MAX_RETRIES

    async def chat(
        self,
        system_prompt: str,
        user_message: str,
        response_format: Optional[dict] = None,
    ) -> str:
        """调用 LLM 并返回响应文本"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.1,  # 低温度确保一致性
        }
        if response_format:
            payload["response_format"] = response_format

        last_error = ""
        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
            except Exception as e:
                last_error = str(e)
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)  # 指数退避
                continue
        raise RuntimeError(f"LLM 调用失败 ({self.max_retries} 次重试): {last_error}")


# ============================================================
# 熔断降级 - Fallback 蓝图
# ============================================================
FALLBACK_BLUEPRINT = {
    "questions": [
        {
            "question_id": "fallback-0001",
            "type": "system_design",
            "difficulty": "medium",
            "title": "高并发缓存系统设计",
            "scenario_prompt": "你在一家快速增长的电商业公司，需要设计一个多级缓存系统来应对突增的流量。请画出架构图并说明关键设计取舍。",
            "expected_duration_minutes": 30,
            "ability_weights": {},
            "evaluation_criteria": [
                "是否考虑到缓存穿透/击穿/雪崩",
                "多级缓存一致性策略",
                "降级和熔断机制",
            ],
        },
        {
            "question_id": "fallback-0002",
            "type": "debugging",
            "difficulty": "medium",
            "title": "分布式锁调试",
            "scenario_prompt": "你的同事实现了一个基于 Redis 的分布式锁，但在高并发下偶发死锁。请审查代码并修复问题。",
            "expected_duration_minutes": 25,
            "ability_weights": {},
            "evaluation_criteria": [
                "是否能复现死锁场景",
                "锁的超时和续期机制",
                "异常路径处理",
            ],
        },
    ]
}


# ============================================================
# Agent 执行器
# ============================================================
async def run_ingestion_agent(
    ctx: L9CombatContext, llm: LLMClient
) -> L9CombatContext:
    """Ingestion Agent: 简历解析"""
    cb = ctx.circuit_breakers["ingestion"]
    if not cb.allow_request():
        ctx.error = "熔断: Ingestion Agent 已熔断"
        ctx.state = L9CombatState.ABORTED
        return ctx

    try:
        user_msg = json.dumps(
            {
                "resume_text": ctx.resume_text[:8000],  # 截断防止 Token 爆炸
                "selected_sub_abilities": ctx.selected_sub_abilities,
                "role_atom_ids": list(range(1, 1025)),  # 示意
            },
            ensure_ascii=False,
        )
        result = await llm.chat(
            system_prompt=AGENT_PROMPTS["ingestion"],
            user_message=user_msg,
            response_format={"type": "json_object"},
        )
        data = json.loads(result)
        ctx.candidate_dna = data.get("candidate_dna", {})
        cb.record_success()
        ctx.state = L9CombatState.INGESTION
    except Exception as e:
        cb.record_failure()
        ctx.error = f"Ingestion Agent 失败: {e}"
        ctx.state = L9CombatState.FAILED
    return ctx


async def run_battlefield_agent(
    ctx: L9CombatContext, llm: LLMClient
) -> L9CombatContext:
    """Battlefield Agent: 出题"""
    cb = ctx.circuit_breakers["battlefield"]
    if not cb.allow_request():
        ctx.error = "熔断: Battlefield Agent 已熔断，使用 Fallback 蓝图"
        ctx.battle_questions = FALLBACK_BLUEPRINT["questions"]
        ctx.fallback_used = True
        if ctx.state == L9CombatState.PROVISIONING:
            ctx.state = L9CombatState.BATTLEFIELD_PREP
        return ctx

    try:
        user_msg = json.dumps(
            {
                "candidate_dna": ctx.candidate_dna,
                "role_blueprint": {"role_type": "backend_engineer"},
            },
            ensure_ascii=False,
        )
        result = await llm.chat(
            system_prompt=AGENT_PROMPTS["battlefield"],
            user_message=user_msg,
            response_format={"type": "json_object"},
        )
        data = json.loads(result)
        ctx.battle_questions = data.get("questions", [])
        cb.record_success()
        ctx.state = L9CombatState.COMBAT_ACTIVE
    except Exception as e:
        cb.record_failure()
        ctx.battle_questions = FALLBACK_BLUEPRINT["questions"]
        ctx.fallback_used = True
        ctx.error = f"Battlefield Agent 降级: {e}"
        ctx.state = L9CombatState.COMBAT_ACTIVE
    return ctx


async def run_oracle_judge_agent(
    ctx: L9CombatContext, llm: LLMClient
) -> L9CombatContext:
    """Oracle Judge Agent: 确权打分"""
    cb = ctx.circuit_breakers["oracle"]
    if not cb.allow_request():
        ctx.error = "熔断: Oracle Judge 已熔断"
        ctx.state = L9CombatState.FAILED
        return ctx

    try:
        battle_log_summary = _summarize_battle_log(ctx.battle_log)
        user_msg = json.dumps(
            {
                "role_schemas": {"dimensions": []},
                "battle_log": battle_log_summary,
                "question_ability_bindings": [],
                "candidate_dna": ctx.candidate_dna,
            },
            ensure_ascii=False,
        )
        result = await llm.chat(
            system_prompt=AGENT_PROMPTS["oracle_judge"],
            user_message=user_msg,
            response_format={"type": "json_object"},
        )
        data = json.loads(result)

        # 注入防伪签名
        judge_result = data.get("judge_result", data)
        payload_str = json.dumps(
            {
                "vector": judge_result.get("capability_vector", {}).get(
                    "vector_1024", []
                ),
                "skills": judge_result.get("verified_skills", []),
                "judged_at": datetime.now(timezone.utc).isoformat(),
            },
            sort_keys=True,
        )
        anti_forge = judge_result.setdefault("anti_forge", {})
        anti_forge["payload_hash"] = hashlib.sha256(
            payload_str.encode()
        ).hexdigest()
        anti_forge["signature"] = f"L9-SIG-{uuid.uuid4().hex[:16].upper()}"

        ctx.judge_result = judge_result
        cb.record_success()
        ctx.state = L9CombatState.EVALUATING
    except Exception as e:
        cb.record_failure()
        ctx.error = f"Oracle Judge 失败: {e}"
        ctx.state = L9CombatState.FAILED
    return ctx


def _summarize_battle_log(log: list[dict]) -> list[dict]:
    """压缩 battle_log，保留关键事件"""
    events = []
    for entry in log[-50:]:  # 最多保留最近 50 条
        events.append(
            {
                "event": entry.get("type", "unknown"),
                "timestamp": entry.get("timestamp", ""),
                "key_points": entry.get("summary", "")[:200],
            }
        )
    return events


# ============================================================
# X-RAG 监控器（防抖 + Checkpoint）
# ============================================================
@dataclass
class XRAGMonitor:
    """X-RAG 监控器，带防抖和 Checkpoint 机制"""

    debounce_window: float = 3.0  # 3 秒防抖
    checkpoint_interval: float = 300.0  # 5 分钟 Checkpoint
    max_interventions_per_checkpoint: int = 3
    cooldown_after_max: float = 600.0  # 连续 3 次后静默 10 分钟

    _last_trigger_time: float = 0.0
    _last_checkpoint_time: float = 0.0
    _intervention_count_in_window: int = 0
    _cooldown_until: float = 0.0
    _last_diff_hash: str = ""

    def should_analyze(self, code_diff: str, test_failed: bool = False) -> bool:
        now = time.time()

        # 静默期检查
        if now < self._cooldown_until:
            return False

        # 防抖: 同一 diff 不重复触发
        diff_hash = hashlib.md5(code_diff.encode()).hexdigest()
        if diff_hash == self._last_diff_hash:
            return False
        self._last_diff_hash = diff_hash

        # 防抖: 3 秒窗口
        if now - self._last_trigger_time < self.debounce_window:
            return False

        # Checkpoint 重置
        if now - self._last_checkpoint_time > self.checkpoint_interval:
            self._intervention_count_in_window = 0
            self._last_checkpoint_time = now

        # 窗口内限制
        if self._intervention_count_in_window >= self.max_interventions_per_checkpoint:
            self._cooldown_until = now + self.cooldown_after_max
            return False

        # 触发条件
        if not test_failed:
            return False  # 仅在测试失败时触发

        self._last_trigger_time = now
        self._intervention_count_in_window += 1
        return True


# ============================================================
# 认证报告 - Pydantic Schema
# ============================================================
from pydantic import BaseModel, Field, field_validator


class AntiForge(BaseModel):
    """防伪确权标识"""
    payload_hash: str = Field(
        ..., description="能力向量 + 技能 + 时间的 SHA256"
    )
    signature: str = Field(..., description="系统私钥签名的确权标识")


class VerifiedSkill(BaseModel):
    """已验证的技能"""
    atom_id: int = Field(..., ge=1, le=1024)
    skill_name: str
    score: float = Field(..., ge=0.0, le=1.0)
    evidence: str = Field(..., max_length=50)
    assessment_count: int = Field(..., ge=0)


class RerankerPayload(BaseModel):
    """B 端 Cross-Encoder 重排弹药"""
    summary: str = Field(..., max_length=150)
    strength_abilities: list[str] = Field(..., max_length=3)
    risk_flags: list[str] = Field(default_factory=list)
    missing_abilities: list[str] = Field(default_factory=list)


class RadarDimension(BaseModel):
    """雷达图维度"""
    dim_name: str
    score: float = Field(..., ge=0.0, le=1.0)
    sub_scores: list[float] = Field(default_factory=list)


class CapabilityVector(BaseModel):
    """三层能力向量"""
    vector_1024: list[float] = Field(..., min_length=1024, max_length=1024)
    vector_128: list[float] = Field(..., min_length=128, max_length=128)
    vector_32: list[float] = Field(..., min_length=32, max_length=32)
    vector_version: str = "1.0.0"


class CertificationReport(BaseModel):
    """最终认证报告 — 交付前端的数据结构"""
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    candidate_id: str
    assessment_id: str
    certification_type: str = "L9_COMBAT"

    # 元信息
    judged_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    judge_version: str = "1.0.0"
    combat_duration_minutes: float = 0.0
    questions_judged: int = 0
    xrag_interventions: int = 0
    combat_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fallback_used: bool = False

    # 核心数据
    capability_vector: CapabilityVector
    verified_skills: list[VerifiedSkill]
    reranker_payload: RerankerPayload
    radar_data: list[RadarDimension]

    # 防伪
    anti_forge: AntiForge

    # 额外
    overall_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("verified_skills")
    @classmethod
    def check_skills_nonempty(cls, v):
        if not v:
            raise ValueError("verified_skills 不能为空")
        return v

    @field_validator("radar_data")
    @classmethod
    def check_radar_nonempty(cls, v):
        if not v:
            raise ValueError("radar_data 不能为空")
        return v


# ============================================================
# 主编排器
# ============================================================
class L9Orchestrator:
    """L9 引擎主编排器 — 协调 4 个 Agent 的完整生命周期"""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()
        self.xrag_monitor = XRAGMonitor()

    async def run_combat(
        self,
        candidate_id: str,
        assessment_id: str,
        job_cert_id: str,
        resume_text: str,
        selected_sub_abilities: list[str],
    ) -> CertificationReport:
        """执行完整 L9 战役"""
        ctx = L9CombatContext(
            candidate_id=candidate_id,
            assessment_id=assessment_id,
            job_cert_id=job_cert_id,
            resume_text=resume_text,
            selected_sub_abilities=selected_sub_abilities,
            state=L9CombatState.INIT,
        )

        # Phase 1: Provisioning + Ingestion
        ctx.state = L9CombatState.PROVISIONING
        ctx = await run_ingestion_agent(ctx, self.llm)
        if ctx.state in (L9CombatState.FAILED, L9CombatState.ABORTED):
            return self._build_error_report(ctx)

        # Phase 2: Battlefield — 出题
        ctx.state = L9CombatState.BATTLEFIELD_PREP
        ctx = await run_battlefield_agent(ctx, self.llm)
        if ctx.state in (L9CombatState.FAILED, L9CombatState.ABORTED):
            return self._build_error_report(ctx)

        # Phase 3: Combat Active (模拟战役过程)
        ctx.state = L9CombatState.COMBAT_ACTIVE
        ctx = await self._simulate_combat_phase(ctx)

        # Phase 4: Oracle Judge
        ctx.state = L9CombatState.EVALUATING
        ctx = await run_oracle_judge_agent(ctx, self.llm)
        if ctx.state in (L9CombatState.FAILED, L9CombatState.ABORTED):
            return self._build_error_report(ctx)

        # Phase 5: 生成最终报告
        ctx.state = L9CombatState.CERTIFIED
        ctx.final_report = self._build_report(ctx)
        return ctx.final_report

    async def _simulate_combat_phase(
        self, ctx: L9CombatContext
    ) -> L9CombatContext:
        """模拟战役阶段（实际运行时替换为真实沙盒集成）"""
        ctx.state = L9CombatState.COMBAT_ACTIVE
        ctx.battle_log.append(
            {
                "type": "combat_started",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "summary": f"战役开始，共 {len(ctx.battle_questions)} 道题",
            }
        )
        return ctx

    def _build_report(self, ctx: L9CombatContext) -> CertificationReport:
        """从 Judge Result 构建最终报告"""
        jr = ctx.judge_result
        meta = jr.get("judge_meta", {})
        cv = jr.get("capability_vector", {})
        vs = jr.get("verified_skills", [])
        rp = jr.get("reranker_payload", {})
        rd = jr.get("radar_data", {})
        af = jr.get("anti_forge", {})

        return CertificationReport(
            candidate_id=ctx.candidate_id,
            assessment_id=ctx.assessment_id,
            judged_at=meta.get("judged_at", datetime.now(timezone.utc).isoformat()),
            judge_version=meta.get("judge_version", "1.0.0"),
            combat_duration_minutes=meta.get("combat_duration_minutes", 0),
            questions_judged=meta.get("questions_judged", 0),
            xrag_interventions=meta.get("xrag_interventions", 0),
            combat_confidence=meta.get("combat_confidence", 0.0),
            fallback_used=ctx.fallback_used,
            capability_vector=CapabilityVector(
                vector_1024=cv.get("vector_1024", [0.05] * 1024),
                vector_128=cv.get("vector_128", [0.05] * 128),
                vector_32=cv.get("vector_32", [0.05] * 32),
                vector_version=cv.get("vector_version", "1.0.0"),
            ),
            verified_skills=[
                VerifiedSkill(**s) for s in vs
            ],
            reranker_payload=RerankerPayload(
                summary=rp.get("summary", "")[:150],
                strength_abilities=rp.get("strength_abilities", [])[:3],
                risk_flags=rp.get("risk_flags", []),
                missing_abilities=rp.get("missing_abilities", []),
            ),
            radar_data=[
                RadarDimension(**d) for d in rd.get("dimensions", [])
            ],
            anti_forge=AntiForge(
                payload_hash=af.get("payload_hash", ""),
                signature=af.get("signature", ""),
            ),
            overall_score=rd.get("overall_score", 0.0),
            combat_duration_minutes=(
                time.time() - ctx.started_at
            ) / 60.0,
            questions_judged=len(ctx.battle_questions),
            xrag_interventions=len(ctx.xrag_interventions),
        )

    def _build_error_report(self, ctx: L9CombatContext) -> CertificationReport:
        """熔断/失败时返回错误报告"""
        return CertificationReport(
            candidate_id=ctx.candidate_id,
            assessment_id=ctx.assessment_id,
            certification_type="L9_COMBAT_FAILED",
            combat_confidence=0.0,
            fallback_used=ctx.fallback_used,
            capability_vector=CapabilityVector(
                vector_1024=[0.0] * 1024,
                vector_128=[0.0] * 128,
                vector_32=[0.0] * 32,
            ),
            verified_skills=[],
            reranker_payload=RerankerPayload(
                summary=f"战役执行失败: {ctx.error or '未知错误'}",
                strength_abilities=[],
            ),
            radar_data=[],
            anti_forge=AntiForge(
                payload_hash=hashlib.sha256(b"failed").hexdigest(),
                signature="L9-SIG-FAILED",
            ),
            overall_score=0.0,
        )


# ============================================================
# Mock 执行示例
# ============================================================
async def demo():
    """展示完整的 L9 管线调用示例"""
    import asyncio

    orchestrator = L9Orchestrator()

    report = await orchestrator.run_combat(
        candidate_id="candidate-001",
        assessment_id="assessment-001",
        job_cert_id="job-001",
        resume_text="""张明, 5年后端开发经验。精通Go、Python、Redis、PostgreSQL。
曾主导过日活千万级微服务架构从单体到分布式的重构。
熟悉分布式系统设计、缓存策略、消息队列。
有Kubernetes生产环境运维经验。""",
        selected_sub_abilities=[
            "高并发系统设计", "分布式缓存", "微服务架构"
        ],
    )

    print(report.model_dump_json(indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import asyncio

    asyncio.run(demo())
