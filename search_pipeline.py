"""
归心 L9 — B 端工业级混合搜索管线
==================================
FastAPI 可运行服务，完整实现 L1→L3 分层召回 + RRF 倒数秩融合 + Cross-Encoder 重排。

设计原则:
- 无需连接真实数据库，底层 RPC 全量使用 Mock 函数
- 全链路延迟目标 < 1.5 秒
- 分层召回: L1(32维粗) → L2(128维中) → L3(1024维精) + Sparse 补漏
- RRF 融合权重: 0.15 × score32 + 0.25 × score128 + 0.40 × score1024 + 0.20 × sparse

启动方式:
    pip install fastapi uvicorn numpy scikit-learn
    uvicorn search_pipeline:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from mock_data import CANDIDATES, VEC_1024_DIM, VEC_128_DIM, VEC_32_DIM, MockCandidate

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("search_pipeline")

# ============================================================
# 配置
# ============================================================
TOP_K_L1 = 200       # L1 粗召回量
TOP_K_L2 = 80        # L2 中召回量
TOP_K_L3 = 40        # L3 精召回量 (L3+Sparse 融合前)
TOP_K_FUSION = 50    # RRF 融合后 Top-N
TOP_K_RERANK = 3     # Cross-Encoder 最终输出

RRF_K = 60           # RRF 常量
TIME_DECAY_LAMBDA = 0.02  # 时间衰减因子 (按距离上次认证的月数)
CROSS_ENCODER_TOP_K = 50  # 送入 Cross-Encoder 的候选数

# RRF 分层权重 (L3+Sparse 融合后 L1/L2/L3/Sparse 的权重)
LAYER_WEIGHTS = {
    "l1": 0.15,
    "l2": 0.25,
    "l3": 0.40,
    "sparse": 0.20,
}

# ============================================================
# Pydantic Schema
# ============================================================
class SearchRequest(BaseModel):
    """B 端搜索请求"""
    query: str = Field(..., min_length=2, max_length=500, description="HR 原始搜索查询")
    must_have_abilities: list[str] = Field(
        default_factory=list, description="必须包含的能力标签"
    )
    nice_to_have_abilities: list[str] = Field(
        default_factory=list, description="期望包含的能力标签"
    )
    filters: dict[str, Any] = Field(
        default_factory=dict,
        description="硬过滤条件, 如 {'city': '北京', 'remote': True}",
    )
    top_k: int = Field(default=TOP_K_RERANK, ge=1, le=20)


class CandidateResult(BaseModel):
    """搜索结果中的候选人"""
    candidate_id: str
    name: str
    title: str
    score_l1: float = 0.0
    score_l2: float = 0.0
    score_l3: float = 0.0
    score_sparse: float = 0.0
    score_rrf: float = 0.0
    score_rerank: float = 0.0
    final_score: float = 0.0
    similarity_details: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """搜索响应"""
    request_id: str
    query: str
    total_candidates_in_pool: int
    results: list[CandidateResult]
    layer_stats: dict[str, int] = Field(
        default_factory=lambda: {
            "l1_recall": 0,
            "l2_recall": 0,
            "l3_recall": 0,
            "sparse_recall": 0,
            "fusion_output": 0,
            "rerank_output": 0,
        }
    )
    latency_ms: float = 0.0


# ============================================================
# 查询解析块 (模拟 Query Parser Agent)
# ============================================================
@dataclass
class ParsedQuery:
    """解析后的查询"""
    raw_text: str
    tags: list[str]
    target_vec_32: list[float]
    target_vec_128: list[float]
    target_vec_1024: list[float]


def parse_query(query: str, must_have: list[str]) -> ParsedQuery:
    """
    模拟 Query Parser Agent: 意图降维
    真实场景由 LLM 完成，这里用规则模拟
    """
    # 模拟标签提取
    all_tech_keywords = [
        "Go", "Python", "Java", "Redis", "Kubernetes", "Docker", "PostgreSQL",
        "MySQL", "React", "微服务", "分布式", "高并发", "AI", "大模型", "Kafka",
        "消息队列", "缓存", "系统设计", "架构", "云原生", "数据库", "前端",
        "后端", "全栈", "安全", "测试", "移动端", "Android", "iOS", "机器学习",
        "数据", "DevOps", "算法", "嵌入式", "区块链",
    ]
    extracted_tags = []
    for kw in all_tech_keywords:
        if kw.lower() in query.lower():
            extracted_tags.append(kw)
    extracted_tags.extend([t for t in must_have if t not in extracted_tags])

    # 用固定 seed 生成目标向量，确保相同 query 得到相同向量
    seed = hash(query) & 0x7FFFFFFF
    rng = np.random.RandomState(seed)
    target_1024 = rng.uniform(-0.1, 0.5, VEC_1024_DIM).astype(np.float64)
    # 根据标签增强相关维度
    for tag in extracted_tags:
        tag_seed = hash(tag) & 0x7FFFFFFF
        idxs = np.random.RandomState(tag_seed).choice(
            VEC_1024_DIM, min(20, VEC_1024_DIM), replace=False
        )
        target_1024[idxs] += 0.5
    target_1024 = target_1024 / np.linalg.norm(target_1024)

    # 下采样到 128 和 32 维
    rng_128 = np.random.RandomState(seed + 1)
    target_128 = rng_128.uniform(-0.1, 0.5, VEC_128_DIM).astype(np.float64)
    rng_32 = np.random.RandomState(seed + 2)
    target_32 = rng_32.uniform(-0.1, 0.5, VEC_32_DIM).astype(np.float64)

    return ParsedQuery(
        raw_text=query,
        tags=extracted_tags,
        target_vec_32=_normalize(target_32.tolist()),
        target_vec_128=_normalize(target_128.tolist()),
        target_vec_1024=_normalize(target_1024.tolist()),
    )


def _normalize(v: list[float]) -> list[float]:
    arr = np.array(v, dtype=np.float64)
    norm = np.linalg.norm(arr)
    return (arr / norm).tolist() if norm > 0 else v


# ============================================================
# 模拟 RPC 函数 (Mock 数据库层)
# ============================================================
def _rpc_filter_gate(
    candidates: list[MockCandidate], filters: dict[str, Any]
) -> list[MockCandidate]:
    """
    Filter Gate: 硬过滤
    模拟 SQL WHERE 条件过滤
    """
    if not filters:
        return candidates[:]

    result = candidates[:]
    if "city" in filters:
        city = filters["city"]
        result = [c for c in result if c.preferred_city == city]
    if filters.get("remote") is True:
        result = [c for c in result if c.is_remote_ok]
    if "salary_min" in filters:
        result = [c for c in result if c.salary_max >= filters["salary_min"]]
    if "salary_max" in filters:
        result = [c for c in result if c.salary_min <= filters["salary_max"]]
    if "experience" in filters:
        result = [c for c in result if c.years_of_experience == filters["experience"]]
    return result


def _rpc_search_by_vec_32(
    target: list[float], limit: int, candidates: list[MockCandidate]
) -> list[tuple[str, float, int]]:
    """
    L1: 32 维粗召回
    模拟: SELECT id, cosine_sim(vec_32, target) AS score
          ORDER BY score DESC LIMIT limit
    返回: [(candidate_id, score, rank)]
    """
    target_arr = np.array(target, dtype=np.float64)
    scores = []
    for c in candidates:
        vec = np.array(c.vec_32, dtype=np.float64)
        sim = float(np.dot(vec, target_arr))
        scores.append((c.id, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [(sid, s, i + 1) for i, (sid, s) in enumerate(scores[:limit])]


def _rpc_search_by_vec_128(
    target: list[float],
    limit: int,
    candidate_ids: list[str],
) -> list[tuple[str, float, int]]:
    """
    L2: 128 维中召回 (仅在 L1 结果集上)
    """
    id_set = set(candidate_ids)
    target_arr = np.array(target, dtype=np.float64)
    candidates_pool = [c for c in CANDIDATES if c.id in id_set]
    scores = []
    for c in candidates_pool:
        vec = np.array(c.vec_128, dtype=np.float64)
        sim = float(np.dot(vec, target_arr))
        scores.append((c.id, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [(sid, s, i + 1) for i, (sid, s) in enumerate(scores[:limit])]


def _rpc_search_by_vec_1024(
    target: list[float],
    limit: int,
    candidate_ids: list[str],
    must_have: list[str] | None = None,
) -> list[tuple[str, float, int]]:
    """
    L3: 1024 维精召回 + must_have boost
    """
    id_set = set(candidate_ids)
    target_arr = np.array(target, dtype=np.float64)
    candidates_pool = [c for c in CANDIDATES if c.id in id_set]
    scores = []
    for c in candidates_pool:
        vec = np.array(c.vec_1024, dtype=np.float64)
        sim = float(np.dot(vec, target_arr))
        # Hard boost: must_have 匹配则 +0.1
        if must_have and any(
            tag.lower() in " ".join(c.verified_skills).lower()
            for tag in must_have
        ):
            sim += 0.1
        scores.append((c.id, min(sim, 1.0)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return [(sid, s, i + 1) for i, (sid, s) in enumerate(scores[:limit])]


def _rpc_search_text_sparse(
    target_tags: list[str],
    candidate_ids: list[str],
    limit: int,
) -> list[tuple[str, float, int]]:
    """
    Sparse Text Recall (BM25 风格模拟):
    对 JSONB 的 verified_skills 做标签匹配，补漏 L1/L2 没覆盖的候选人
    """
    id_set = set(candidate_ids)
    pool = [c for c in CANDIDATES if c.id not in id_set]

    scores = []
    for c in pool:
        match_count = sum(
            1 for tag in target_tags
            if tag.lower() in " ".join(c.verified_skills).lower()
        )
        if match_count > 0:
            score = match_count / len(target_tags) if target_tags else 0
            scores.append((c.id, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [(sid, s, i + 1) for i, (sid, s) in enumerate(scores[:limit])]


# ============================================================
# RRF 倒数秩融合
# ============================================================
def compute_rrf(
    l1_results: list[tuple[str, float, int]],
    l2_results: list[tuple[str, float, int]],
    l3_results: list[tuple[str, float, int]],
    sparse_results: list[tuple[str, float, int]],
    k: int = RRF_K,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    """
    RRF (Reciprocal Rank Fusion) 权重合并算法

    公式: RRF_score(d) = sum(weight_layer / (k + rank_layer(d)))

    Args:
        l1_results: [(id, sim, rank)]
        l2_results, l3_results, sparse_results: 同上
        k: RRF 常量 (默认 60)
        weights: 各层权重字典 {"l1": 0.15, "l2": 0.25, "l3": 0.40, "sparse": 0.20}

    Returns: [(candidate_id, rrf_score)] 按 rrf_score 降序
    """
    if weights is None:
        weights = LAYER_WEIGHTS

    # 构建 rank 映射: {candidate_id: {layer: rank}}
    rank_map: dict[str, dict[str, int]] = {}
    for results, layer in [
        (l1_results, "l1"),
        (l2_results, "l2"),
        (l3_results, "l3"),
        (sparse_results, "sparse"),
    ]:
        for cid, _sim, rank in results:
            if cid not in rank_map:
                rank_map[cid] = {}
            rank_map[cid][layer] = rank

    # 计算 RRF 得分
    rrf_scores: dict[str, float] = {}
    for cid, layers in rank_map.items():
        score = 0.0
        for layer_name, weight in weights.items():
            if layer_name in layers:
                score += weight / (k + layers[layer_name])
        rrf_scores[cid] = score

    # 按 RRF 得分降序排列
    sorted_scores = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_scores


# ============================================================
# Cross-Encoder 重排 (模拟)
# ============================================================
def _mock_cross_encoder_score(
    query: str, candidate: MockCandidate
) -> float:
    """
    模拟 BGE-Reranker Cross-Encoder 重排评分

    真实场景调用: BGE-Reranker-v2 模型进行交叉注意力计算
    这里模拟: query 与 candidate 的相关性分数
    """
    score = 0.0
    query_lower = query.lower()
    skills_text = " ".join(candidate.verified_skills).lower()
    summary_text = candidate.reranker_payload.lower()
    combined_text = skills_text + " " + summary_text

    # 关键词匹配
    keywords = query_lower.split()
    match_ratio = sum(1 for kw in keywords if kw in combined_text) / max(len(keywords), 1)
    score += match_ratio * 0.5

    # 标签覆盖
    tag_hits = sum(1 for tag in candidate.verified_skills if tag.lower() in combined_text)
    score += min(tag_hits / 5, 1.0) * 0.3

    # 工作经验 (越短权重越低)
    exp_bonus = 0.0
    if candidate.years_of_experience == "10年以上":
        exp_bonus = 1.0
    elif candidate.years_of_experience == "5-10年":
        exp_bonus = 0.8
    elif candidate.years_of_experience == "3-5年":
        exp_bonus = 0.5
    else:
        exp_bonus = 0.3
    score += exp_bonus * 0.2

    return min(score, 1.0)


def rerank_with_cross_encoder(
    query: str,
    candidates: list[tuple[str, float]],
    top_k: int = 3,
) -> list[tuple[str, float, float]]:
    """
    Cross-Encoder 重排绝杀

    输入: RRF 融合后的 Top-50 list
    输出: 最终 Top-3 结果

    Returns: [(candidate_id, rrf_score, rerank_score)]
    """
    id_to_candidate = {c.id: c for c in CANDIDATES}
    scored = []
    for cid, rrf_score in candidates:
        candidate = id_to_candidate.get(cid)
        if candidate is None:
            continue
        rerank_score = _mock_cross_encoder_score(query, candidate)
        scored.append((cid, rrf_score, rerank_score))

    # 按重排得分降序
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:top_k]


# ============================================================
# 时间衰减修正
# ============================================================
def apply_time_decay(
    candidates: list[tuple[str, float]],
    months_since_cert: float = 6.0,
    decay_lambda: float = TIME_DECAY_LAMBDA,
) -> list[tuple[str, float]]:
    """
    技术能力时间衰减: score *= e^(-lambda * delta_month)
    """
    decay = np.exp(-decay_lambda * months_since_cert)
    return [(cid, score * decay) for cid, score in candidates]


# ============================================================
# 主编排管线
# ============================================================
class HybridSearchPipeline:
    """混合搜索主编排器"""

    def __init__(self):
        self.candidates = CANDIDATES

    def search(
        self,
        request: SearchRequest,
    ) -> SearchResponse:
        """执行完整搜索管线"""
        start_time = time.time()
        request_id = str(uuid.uuid4())
        logger.info(f"[{request_id}] 搜索开始: query='{request.query}'")

        # Step 0: 解析查询
        parsed = parse_query(request.query, request.must_have_abilities)
        logger.info(
            f"[{request_id}] 查询解析完成: tags={parsed.tags[:5]}..."
        )

        # Step 1: Filter Gate (硬过滤)
        filtered = _rpc_filter_gate(self.candidates, request.filters)
        logger.info(
            f"[{request_id}] Filter Gate: {len(self.candidates)} → {len(filtered)}"
        )

        # Step 2: L1 粗召回 (32维)
        l1_results = _rpc_search_by_vec_32(
            parsed.target_vec_32, TOP_K_L1, filtered
        )
        l1_ids = [r[0] for r in l1_results]
        logger.info(f"[{request_id}] L1 粗召回: {len(l1_results)}")

        # Step 3: L2 中召回 (128维, 在L1结果集上)
        l2_results = _rpc_search_by_vec_128(
            parsed.target_vec_128, TOP_K_L2, l1_ids
        )
        l2_ids = [r[0] for r in l2_results]
        logger.info(f"[{request_id}] L2 中召回: {len(l2_results)}")

        # Step 4: L3 精召回 (1024维, 在L2结果集上)
        l3_ids_all = set(l1_ids) | set(l2_ids)
        l3_results = _rpc_search_by_vec_1024(
            parsed.target_vec_1024,
            TOP_K_L3,
            list(l3_ids_all),
            must_have=request.must_have_abilities,
        )
        l3_ids = [r[0] for r in l3_results]
        logger.info(f"[{request_id}] L3 精召回: {len(l3_results)}")

        # Step 5: Sparse Text Recall (补漏)
        sparse_results = _rpc_search_text_sparse(
            parsed.tags,
            list(l3_ids_all),
            max(TOP_K_L3 // 2, 10),
        )
        sparse_ids = [r[0] for r in sparse_results]
        logger.info(f"[{request_id}] Sparse 补漏: {len(sparse_results)}")

        # Step 6: RRF 融合
        fusion_results = compute_rrf(
            l1_results, l2_results, l3_results, sparse_results
        )
        fusion_results = apply_time_decay(fusion_results)
        fusion_top = fusion_results[:TOP_K_FUSION]
        logger.info(
            f"[{request_id}] RRF 融合完成: Top {len(fusion_top)}"
        )

        # Step 7: Cross-Encoder 重排
        reranked = rerank_with_cross_encoder(
            request.query, fusion_top, request.top_k
        )
        logger.info(
            f"[{request_id}] Cross-Encoder 重排完成: Top {len(reranked)}"
        )

        # 构建响应
        id_to_candidate = {c.id: c for c in self.candidates}
        l1_map = {r[0]: (r[1], r[2]) for r in l1_results}
        l2_map = {r[0]: (r[1], r[2]) for r in l2_results}
        l3_map = {r[0]: (r[1], r[2]) for r in l3_results}
        sparse_map = {r[0]: (r[1], r[2]) for r in sparse_results}
        fusion_map = dict(fusion_results)

        results = []
        for cid, rrf_score, rerank_score in reranked:
            candidate = id_to_candidate.get(cid)
            if candidate is None:
                continue
            l1_sim, l1_rank = l1_map.get(cid, (0.0, 0))
            l2_sim, l2_rank = l2_map.get(cid, (0.0, 0))
            l3_sim, l3_rank = l3_map.get(cid, (0.0, 0))
            sp_sim, sp_rank = sparse_map.get(cid, (0.0, 0))

            results.append(
                CandidateResult(
                    candidate_id=cid,
                    name=candidate.name,
                    title=candidate.title,
                    score_l1=round(l1_sim, 4),
                    score_l2=round(l2_sim, 4),
                    score_l3=round(l3_sim, 4),
                    score_sparse=round(sp_sim, 4),
                    score_rrf=round(rrf_score, 4),
                    score_rerank=round(rerank_score, 4),
                    final_score=round(rerank_score, 4),
                    similarity_details={
                        "l1_rank": l1_rank,
                        "l2_rank": l2_rank,
                        "l3_rank": l3_rank,
                        "sparse_rank": sp_rank,
                        "skills": candidate.verified_skills,
                        "payload": candidate.reranker_payload[:100],
                    },
                )
            )

        latency = (time.time() - start_time) * 1000
        logger.info(f"[{request_id}] 搜索完成, 延迟={latency:.1f}ms")

        return SearchResponse(
            request_id=request_id,
            query=request.query,
            total_candidates_in_pool=len(filtered),
            results=results,
            layer_stats={
                "l1_recall": len(l1_results),
                "l2_recall": len(l2_results),
                "l3_recall": len(l3_results),
                "sparse_recall": len(sparse_results),
                "fusion_output": len(fusion_top),
                "rerank_output": len(reranked),
            },
            latency_ms=round(latency, 1),
        )


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="归心 L9 混合搜索管",
    version="1.0.0",
    description="B 端工业级混合搜索 API — L1→L3 分层召回 + RRF + Cross-Encoder 重排",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = HybridSearchPipeline()


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "candidates_count": len(CANDIDATES),
        "vec_dims": {
            "l1_32": VEC_32_DIM,
            "l2_128": VEC_128_DIM,
            "l3_1024": VEC_1024_DIM,
        },
    }


@app.post("/api/v1/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    混合搜索主入口

    执行完整管线:
    Filter Gate → L1(32维粗召回) → L2(128维中召回) → L3(1024维精召回)
    → Sparse Text 补漏 → RRF 融合 → Cross-Encoder 重排 → 输出 Top-3
    """
    logger.info(
        f"收到搜索请求: query='{request.query}', "
        f"must_have={request.must_have_abilities}, "
        f"filters={request.filters}"
    )
    return pipeline.search(request)


@app.post("/api/v1/search/debug", response_model=dict)
async def search_debug(request: SearchRequest):
    """
    调试模式: 返回各层中间结果的详细信息
    """
    logger.info(f"调试搜索: query='{request.query}'")

    parsed = parse_query(request.query, request.must_have_abilities)
    filtered = _rpc_filter_gate(CANDIDATES, request.filters)

    l1 = _rpc_search_by_vec_32(parsed.target_vec_32, TOP_K_L1, filtered)
    l1_ids = [r[0] for r in l1]
    l2 = _rpc_search_by_vec_128(parsed.target_vec_128, TOP_K_L2, l1_ids)
    l2_ids_set = set(l1_ids) | set(r[0] for r in l2)
    l3 = _rpc_search_by_vec_1024(
        parsed.target_vec_1024, TOP_K_L3, list(l2_ids_set),
        must_have=request.must_have_abilities,
    )
    sparse = _rpc_search_text_sparse(
        parsed.tags, list(l2_ids_set), max(TOP_K_L3 // 2, 10)
    )

    fusion = compute_rrf(l1, l2, l3, sparse)
    fusion_top = apply_time_decay(fusion)[:TOP_K_FUSION]
    reranked = rerank_with_cross_encoder(
        request.query, fusion_top, request.top_k
    )

    return {
        "parsed_query": {
            "tags": parsed.tags,
            "vec_32_head": parsed.target_vec_32[:5],
            "vec_1024_head": parsed.target_vec_1024[:5],
        },
        "layer_stats": {
            "l1_count": len(l1),
            "l2_count": len(l2),
            "l3_count": len(l3),
            "sparse_count": len(sparse),
            "fusion_top": len(fusion_top),
            "rerank_top": len(reranked),
        },
        "top_3": [
            {
                "candidate_id": r[0],
                "rrf_score": round(r[1], 4),
                "rerank_score": round(r[2], 4),
            }
            for r in reranked
        ],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
