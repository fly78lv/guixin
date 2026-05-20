"""
归心 L9 — B 端混合搜索 Mock 数据
===================================
50 条中文候选人模拟数据，用于 search_pipeline.py 的沙盒测试。
全量数据在内存中构建，无需连接真实数据库。
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class MockCandidate:
    """模拟候选人"""
    id: str
    name: str
    title: str
    years_of_experience: str
    education: str
    preferred_city: str
    is_remote_ok: bool
    salary_min: int
    salary_max: int

    # 能力向量 (三层)
    vec_32: list[float]          # 32 维粗粒度
    vec_128: list[float]         # 128 维中粒度
    vec_1024: list[float]        # 1024 维细粒度

    # 结构化数据
    verified_skills: list[str]
    reranker_payload: str
    last_assessment_summary: str

    # 硬标签
    must_have_tags: list[str] = field(default_factory=list)


def _normalize(v: list[float]) -> list[float]:
    """L2 归一化"""
    arr = np.array(v, dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return v
    return (arr / norm).tolist()


def _mock_vec(dim: int, seed: int, active_ratio: float = 0.3) -> list[float]:
    """
    生成模拟向量:
    - active_ratio 比例的非零值
    - 其余为 0.05 基线值（模拟平滑化处理）
    """
    rng = np.random.RandomState(seed)
    vec = np.full(dim, 0.05, dtype=np.float64)
    active_count = int(dim * active_ratio)
    active_indices = rng.choice(dim, active_count, replace=False)
    vec[active_indices] = rng.uniform(0.3, 1.0, active_count)
    # 打乱一下避免顺序偏差
    rng.shuffle(vec)
    return _normalize(vec.tolist())


# ============================================================
# 50 条中文候选人数据
# ============================================================
CANDIDATES: list[MockCandidate] = [
    MockCandidate(
        id=str(uuid.uuid4()),
        name="张明", title="高级后端工程师",
        years_of_experience="5-10年", education="硕士",
        preferred_city="北京", is_remote_ok=True,
        salary_min=35000, salary_max=55000,
        vec_32=_mock_vec(32, 1001),
        vec_128=_mock_vec(128, 1001),
        vec_1024=_mock_vec(1024, 1001),
        verified_skills=["Go", "Redis", "PostgreSQL", "Kubernetes", "微服务架构"],
        reranker_payload="5年后端经验，主导过日活千万级微服务从单体到分布式重构，精通Go并发编程和Redis分布式锁，有K8s生产运维经验。",
        last_assessment_summary="L9战役得分0.85，在分布式锁调试和高并发缓存设计两道HARD题中表现优异，X-RAG追问中处理了Redis故障注入场景。",
        must_have_tags=["高并发", "分布式系统", "Go"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="李婷", title="AI架构师",
        years_of_experience="5-10年", education="博士",
        preferred_city="上海", is_remote_ok=False,
        salary_min=45000, salary_max=70000,
        vec_32=_mock_vec(32, 1002),
        vec_128=_mock_vec(128, 1002),
        vec_1024=_mock_vec(1024, 1002),
        verified_skills=["Python", "PyTorch", "大模型推理", "RAG", "系统设计"],
        reranker_payload="AI方向博士，主导过大模型推理优化项目，推理成本降低60%。精通RAG管线设计和向量数据库选型。",
        last_assessment_summary="L9战役得分0.91，在AI推理系统设计题中展现深度，X-RAG追问中成功处理了模型精度-成本权衡场景。",
        must_have_tags=["AI", "大模型", "RAG"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="王强", title="全栈工程师",
        years_of_experience="3-5年", education="本科",
        preferred_city="深圳", is_remote_ok=True,
        salary_min=25000, salary_max=40000,
        vec_32=_mock_vec(32, 1003),
        vec_128=_mock_vec(128, 1003),
        vec_1024=_mock_vec(1024, 1003),
        verified_skills=["React", "Node.js", "TypeScript", "PostgreSQL", "Docker"],
        reranker_payload="3年全栈经验，独立交付过3个中大型前端项目。前端技术栈扎实，后端有Node.js微服务经验。",
        last_assessment_summary="L9战役得分0.72，前端工程化题目表现优秀，后端分布式题目处于中等。",
        must_have_tags=["全栈", "React", "TypeScript"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="刘洋", title="DevOps 工程师",
        years_of_experience="5-10年", education="本科",
        preferred_city="北京", is_remote_ok=True,
        salary_min=30000, salary_max=50000,
        vec_32=_mock_vec(32, 1004),
        vec_128=_mock_vec(128, 1004),
        vec_1024=_mock_vec(1024, 1004),
        verified_skills=["Kubernetes", "Docker", "CI/CD", "Terraform", "监控体系"],
        reranker_payload="6年运维/DevOps经验，管理过200+节点K8s集群。精通GitOps流程，主导过从传统部署到K8s的完整迁移。",
        last_assessment_summary="L9战役得分0.80，K8s网络故障排查题表现突出。",
        must_have_tags=["Kubernetes", "DevOps"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="陈静", title="数据工程师",
        years_of_experience="3-5年", education="硕士",
        preferred_city="杭州", is_remote_ok=False,
        salary_min=28000, salary_max=45000,
        vec_32=_mock_vec(32, 1005),
        vec_128=_mock_vec(128, 1005),
        vec_1024=_mock_vec(1024, 1005),
        verified_skills=["Spark", "Flink", "Kafka", "Hadoop", "SQL"],
        reranker_payload="4年数据工程经验，主导过实时数仓从0到1建设。Flink流处理日处理量10亿+。",
        last_assessment_summary="L9战役得分0.75，实时计算场景设计题表现优秀。",
        must_have_tags=["大数据", "实时计算", "Kafka"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="赵刚", title="后端工程师",
        years_of_experience="1-3年", education="本科",
        preferred_city="广州", is_remote_ok=True,
        salary_min=15000, salary_max=25000,
        vec_32=_mock_vec(32, 1006),
        vec_128=_mock_vec(128, 1006),
        vec_1024=_mock_vec(1024, 1006),
        verified_skills=["Java", "Spring Boot", "MySQL", "Redis", "RabbitMQ"],
        reranker_payload="2年后端经验，参与过电商平台订单系统开发。熟悉Java技术栈和常用中间件。",
        last_assessment_summary="L9战役得分0.60，常规CRUD题目表现尚可，分布式场景理解有待提升。",
        must_have_tags=["Java", "Spring"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="孙丽", title="产品经理",
        years_of_experience="5-10年", education="硕士",
        preferred_city="北京", is_remote_ok=False,
        salary_min=35000, salary_max=60000,
        vec_32=_mock_vec(32, 1007),
        vec_128=_mock_vec(128, 1007),
        vec_1024=_mock_vec(1024, 1007),
        verified_skills=["产品策略", "数据分析", "用户研究", "A/B测试", "PRD撰写"],
        reranker_payload="7年产品经验，负责过DAU 500万+的内容平台产品。精通数据驱动决策和增长实验设计。",
        last_assessment_summary="L9战役得分0.82，在资源受限下的优先级决策场景表现突出。",
        must_have_tags=["产品管理", "数据分析"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="周磊", title="安全工程师",
        years_of_experience="5-10年", education="硕士",
        preferred_city="北京", is_remote_ok=False,
        salary_min=40000, salary_max=65000,
        vec_32=_mock_vec(32, 1008),
        vec_128=_mock_vec(128, 1008),
        vec_1024=_mock_vec(1024, 1008),
        verified_skills=["渗透测试", "零信任架构", "WAF", "SDL", "密码学"],
        reranker_payload="8年安全经验，曾发现并修复多个高危漏洞。主导过零信任架构从评估到落地全过程。",
        last_assessment_summary="L9战役得分0.88，在零信任架构设计和渗透测试实战中表现顶尖。",
        must_have_tags=["安全", "渗透测试"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="吴芳", title="算法工程师",
        years_of_experience="3-5年", education="博士",
        preferred_city="上海", is_remote_ok=True,
        salary_min=40000, salary_max=65000,
        vec_32=_mock_vec(32, 1009),
        vec_128=_mock_vec(128, 1009),
        vec_1024=_mock_vec(1024, 1009),
        verified_skills=["推荐系统", "NLP", "TensorFlow", "特征工程", "A/B测试"],
        reranker_payload="4年推荐算法经验，负责过信息流推荐核心算法。CTR提升25%，精通召回-排序全链路。",
        last_assessment_summary="L9战役得分0.83，在推荐系统架构设计和冷启动优化方面表现突出。",
        must_have_tags=["推荐系统", "机器学习"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="郑涛", title="技术总监",
        years_of_experience="10年以上", education="硕士",
        preferred_city="北京", is_remote_ok=True,
        salary_min=60000, salary_max=90000,
        vec_32=_mock_vec(32, 1010),
        vec_128=_mock_vec(128, 1010),
        vec_1024=_mock_vec(1024, 1010),
        verified_skills=["团队管理", "技术战略", "架构设计", "OKR管理", "技术面试"],
        reranker_payload="12年技术经验，管理40人+技术团队。主导过公司核心业务从0到IPO的技术体系建设。",
        last_assessment_summary="L9战役得分0.90，在技术战略规划和团队梯队建设方面表现卓越。",
        must_have_tags=["技术管理", "架构"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="黄海", title="Android 工程师",
        years_of_experience="5-10年", education="本科",
        preferred_city="深圳", is_remote_ok=False,
        salary_min=30000, salary_max=50000,
        vec_32=_mock_vec(32, 1011),
        vec_128=_mock_vec(128, 1011),
        vec_1024=_mock_vec(1024, 1011),
        verified_skills=["Android", "Kotlin", "Jetpack Compose", "Flutter", "性能优化"],
        reranker_payload="6年移动端经验，主导过日活300万的App架构升级。精通性能优化和包体积治理。",
        last_assessment_summary="L9战役得分0.78，在App启动优化和内存泄漏治理中表现优秀。",
        must_have_tags=["Android", "移动端"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="林峰", title="前端工程师",
        years_of_experience="3-5年", education="本科",
        preferred_city="杭州", is_remote_ok=True,
        salary_min=22000, salary_max=38000,
        vec_32=_mock_vec(32, 1012),
        vec_128=_mock_vec(128, 1012),
        vec_1024=_mock_vec(1024, 1012),
        verified_skills=["React", "Vue", "Webpack", "性能优化", "微前端"],
        reranker_payload="4年前端经验，主导过微前端架构迁移。精通前端性能优化和工程化建设。",
        last_assessment_summary="L9战役得分0.76，在微前端架构设计和性能优化场景中表现不错。",
        must_have_tags=["前端", "React", "微前端"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="何琳", title="数据分析师",
        years_of_experience="1-3年", education="本科",
        preferred_city="上海", is_remote_ok=False,
        salary_min=18000, salary_max=30000,
        vec_32=_mock_vec(32, 1013),
        vec_128=_mock_vec(128, 1013),
        vec_1024=_mock_vec(1024, 1013),
        verified_skills=["SQL", "Python", "Tableau", "业务分析", "数据可视化"],
        reranker_payload="2年数据分析经验，支持过电商和金融两大赛道的业务决策。熟悉AB实验设计和因果推断。",
        last_assessment_summary="L9战役得分0.65，常规分析题目表现扎实，复杂因果推断有待提升。",
        must_have_tags=["数据分析", "SQL"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="马超", title="嵌入式工程师",
        years_of_experience="5-10年", education="硕士",
        preferred_city="深圳", is_remote_ok=False,
        salary_min=30000, salary_max=48000,
        vec_32=_mock_vec(32, 1014),
        vec_128=_mock_vec(128, 1014),
        vec_1024=_mock_vec(1024, 1014),
        verified_skills=["C/C++", "Linux驱动", "RTOS", "ARM架构", "I2C/SPI"],
        reranker_payload="7年嵌入式经验，量产过3款IoT设备。精通Linux驱动开发和实时系统优化。",
        last_assessment_summary="L9战役得分0.80，在驱动开发和资源受限系统优化方面表现出色。",
        must_have_tags=["嵌入式", "Linux驱动"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="曹雪", title="测试开发工程师",
        years_of_experience="3-5年", education="本科",
        preferred_city="北京", is_remote_ok=True,
        salary_min=25000, salary_max=40000,
        vec_32=_mock_vec(32, 1015),
        vec_128=_mock_vec(128, 1015),
        vec_1024=_mock_vec(1024, 1015),
        verified_skills=["自动化测试", "性能测试", "Python", "Selenium", "JMeter"],
        reranker_payload="4年测试开发经验，搭建过全链路自动化测试体系，覆盖5000+用例。精通性能测试和全链路压测。",
        last_assessment_summary="L9战役得分0.73，在测试架构设计和性能瓶颈分析方面表现良好。",
        must_have_tags=["测试", "自动化"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="韩冰", title="Go后端工程师",
        years_of_experience="3-5年", education="本科",
        preferred_city="北京", is_remote_ok=True,
        salary_min=28000, salary_max=45000,
        vec_32=_mock_vec(32, 1016),
        vec_128=_mock_vec(128, 1016),
        vec_1024=_mock_vec(1024, 1016),
        verified_skills=["Go", "gRPC", "Redis", "Kafka", "Docker"],
        reranker_payload="4年Go后端经验，参与过实时消息推送系统开发。精通gRPC微服务和消息队列。",
        last_assessment_summary="L9战役得分0.77，在Go并发编程和gRPC服务调优中表现不错。",
        must_have_tags=["Go", "微服务"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="杨柳", title="UI/UX 设计师",
        years_of_experience="5-10年", education="本科",
        preferred_city="上海", is_remote_ok=True,
        salary_min=25000, salary_max=45000,
        vec_32=_mock_vec(32, 1017),
        vec_128=_mock_vec(128, 1017),
        vec_1024=_mock_vec(1024, 1017),
        verified_skills=["Figma", "用户研究", "交互设计", "设计系统", "动效设计"],
        reranker_payload="6年UI/UX经验，主导过企业级设计系统从0到1。精通用户研究和数据驱动的设计迭代。",
        last_assessment_summary="L9战役得分0.78，在设计系统和用户研究方法论方面表现突出。",
        must_have_tags=["UI/UX", "设计系统"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="徐明", title="Java架构师",
        years_of_experience="10年以上", education="硕士",
        preferred_city="北京", is_remote_ok=False,
        salary_min=50000, salary_max=80000,
        vec_32=_mock_vec(32, 1018),
        vec_128=_mock_vec(128, 1018),
        vec_1024=_mock_vec(1024, 1018),
        verified_skills=["Java", "Spring Cloud", "分布式架构", "高并发", "MySQL"],
        reranker_payload="11年后端经验，主导过多次双11大促架构保障。精通高并发系统设计和数据库调优。",
        last_assessment_summary="L9战役得分0.87，在高并发架构和分布式事务场景中表现卓越。",
        must_have_tags=["Java", "高并发", "架构"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="冯燕", title="云原生工程师",
        years_of_experience="3-5年", education="硕士",
        preferred_city="杭州", is_remote_ok=True,
        salary_min=30000, salary_max=50000,
        vec_32=_mock_vec(32, 1019),
        vec_128=_mock_vec(128, 1019),
        vec_1024=_mock_vec(1024, 1019),
        verified_skills=["Kubernetes", "Istio", "Prometheus", "Helm", "ArgoCD"],
        reranker_payload="4年云原生经验，管理过100+微服务的Service Mesh。精通可观测性建设和GitOps实践。",
        last_assessment_summary="L9战役得分0.82，在Service Mesh和可观测性方案设计上表现出色。",
        must_have_tags=["Kubernetes", "云原生", "Istio"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="钱伟", title="区块链工程师",
        years_of_experience="3-5年", education="硕士",
        preferred_city="深圳", is_remote_ok=True,
        salary_min=35000, salary_max=55000,
        vec_32=_mock_vec(32, 1020),
        vec_128=_mock_vec(128, 1020),
        vec_1024=_mock_vec(1024, 1020),
        verified_skills=["Solidity", "以太坊", "智能合约", "Web3", "DeFi"],
        reranker_payload="4年区块链经验，主导过DeFi项目从0到1开发。精通智能合约审计和Gas优化。",
        last_assessment_summary="L9战役得分0.79，在智能合约安全和DeFi架构设计方面表现突出。",
        must_have_tags=["区块链", "Web3"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="谢鑫", title="Python后端工程师",
        years_of_experience="3-5年", education="本科",
        preferred_city="上海", is_remote_ok=True,
        salary_min=25000, salary_max=40000,
        vec_32=_mock_vec(32, 1021),
        vec_128=_mock_vec(128, 1021),
        vec_1024=_mock_vec(1024, 1021),
        verified_skills=["Python", "FastAPI", "PostgreSQL", "Redis", "Celery"],
        reranker_payload="4年Python后端经验，负责过SaaS平台的核心API开发。熟悉异步编程和消息队列。",
        last_assessment_summary="L9战役得分0.72，在FastAPI高性能API设计和数据库优化方面表现不错。",
        must_have_tags=["Python", "FastAPI"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="任峰", title="系统架构师",
        years_of_experience="10年以上", education="硕士",
        preferred_city="北京", is_remote_ok=False,
        salary_min=55000, salary_max=85000,
        vec_32=_mock_vec(32, 1022),
        vec_128=_mock_vec(128, 1022),
        vec_1024=_mock_vec(1024, 1022),
        verified_skills=["架构设计", "分布式系统", "高可用", "性能优化", "技术规划"],
        reranker_payload="15年技术经验，主导过多个亿级用户平台架构升级。精通异地多活和高可用架构设计。",
        last_assessment_summary="L9战役得分0.92，在万亿级分布式系统架构设计中展现顶级水准。",
        must_have_tags=["架构", "高可用", "分布式"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="余露", title="机器学习工程师",
        years_of_experience="1-3年", education="硕士",
        preferred_city="北京", is_remote_ok=False,
        salary_min=20000, salary_max=35000,
        vec_32=_mock_vec(32, 1023),
        vec_128=_mock_vec(128, 1023),
        vec_1024=_mock_vec(1024, 1023),
        verified_skills=["Python", "scikit-learn", "MLflow", "特征工程", "模型部署"],
        reranker_payload="2年ML工程经验，参与过风控模型从训练到部署的全流程。熟悉MLOps实践。",
        last_assessment_summary="L9战役得分0.62，ML基础扎实，工程化经验有待积累。",
        must_have_tags=["机器学习", "MLOps"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="潘龙", title="DBA",
        years_of_experience="5-10年", education="本科",
        preferred_city="上海", is_remote_ok=True,
        salary_min=30000, salary_max=50000,
        vec_32=_mock_vec(32, 1024),
        vec_128=_mock_vec(128, 1024),
        vec_1024=_mock_vec(1024, 1024),
        verified_skills=["MySQL", "PostgreSQL", "MongoDB", "数据库调优", "备份恢复"],
        reranker_payload="8年DBA经验，管理过500+数据库实例。精通备份恢复体系和SQL审核流程。",
        last_assessment_summary="L9战役得分0.83，在数据库故障恢复和性能调优方面表现杰出。",
        must_have_tags=["DBA", "数据库"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="蒋浩", title="iOS工程师",
        years_of_experience="5-10年", education="本科",
        preferred_city="深圳", is_remote_ok=False,
        salary_min=30000, salary_max=50000,
        vec_32=_mock_vec(32, 1025),
        vec_128=_mock_vec(128, 1025),
        vec_1024=_mock_vec(1024, 1025),
        verified_skills=["Swift", "UIKit", "SwiftUI", "CoreData", "性能优化"],
        reranker_payload="6年iOS经验，主导过日活200万App的Swift重写。精通内存优化和包体积治理。",
        last_assessment_summary="L9战役得分0.79，在SwiftUI迁移和性能优化方面表现出色。",
        must_have_tags=["iOS", "Swift"],
    ),
    MockCandidate(
        id=str(uuid.uuid4()),
        name="唐雅", title="前端架构师",
        years_of_experience="5-10年", education="硕士",
        preferred_city="北京", is_remote_ok=True,
        salary_min=40000, salary_max=65000,
        vec_32=_mock_vec(32, 1026),
        vec_128=_mock_vec(128, 1026),
        vec_1024=_mock_vec(1024, 1026),
        verified_skills=["React", "TypeScript", "架构设计", "性能优化", "工程化"],
        reranker_payload="8年前端经验，主导过前端基础设施建设和Monorepo迁移。精通构建工具链和性能体系搭建。",
        last_assessment_summary="L9战役得分0.85，在前端工程化架构和性能优化方面表现卓越。",
        must_have_tags=["前端架构", "工程化"],
    ),
]

# ============================================================
# 向量维度和dtype
# ============================================================
VEC_32_DIM = 32
VEC_128_DIM = 128
VEC_1024_DIM = 1024


def get_candidate_by_id(cid: str) -> MockCandidate | None:
    """通过 ID 查找候选人"""
    for c in CANDIDATES:
        if c.id == cid:
            return c
    return None


if __name__ == "__main__":
    print(f"已加载 {len(CANDIDATES)} 条 Mock 候选人数据")
    print(f"姓名列表: {[c.name for c in CANDIDATES]}")
