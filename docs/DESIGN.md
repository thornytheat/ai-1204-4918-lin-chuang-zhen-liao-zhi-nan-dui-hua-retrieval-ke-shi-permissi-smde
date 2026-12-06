# 系统设计文档 · 临床诊疗指南对话检索与科室权限版本失效（`clinical_rag_guard`）

## 1. 系统定位与架构概览

- 领域：AI/ML - 搜索与推荐
- 核心机制：面向医院临床诊疗指南多轮对话检索，实现中英混排原文偏移保形切分、多轮指代消解、SQLite WAL 科室权限前置裁剪、BM25+稠密 RRF/IPS 稳定检索、指南半开生效窗重叠隔离与乐观锁热废止缓存失效、温度校准 OOD 拒识及零泄露可溯源问答证据单落盘。
- 使用者与场景：医院临床决策辅助检索与知识治理工程师验证多科室权限隔离、指南修订版本热废止失效及高风险临床问答拒识机制。
- **业务对象与输出**：对象：医生多轮诊疗追问与临床指南修订版本/科室 ACL；结果：权限前置过滤且零引用废止指南的可溯源问答证据单
- **运行与存储基线**：零第三方运行时依赖；持久化采用本地 SQLite WAL 事务与原子 JSON 快照写入，支持只读目录挂载下自动回退临时运行目录。

## 2. 子系统职责与模块边界

各功能子系统采用物理子包隔离，仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互，模块依赖保持严格有向无环图（DAG）。

| 子系统 | 核心职责 | 调用入口 | 关键源码 | 对应测试 |
| --- | --- | --- | --- | --- |
| 临床指南条文偏移切分 | 按章节与剂量保护切分临床指南并验证原文 `[start, end)` 偏移 | `POST /api/clauses/split` | `src/clinical_rag_guard/guideline_clause_splitter/offset_segmenter.py` `src/clinical_rag_guard/guideline_clause_splitter/contracts.py` `src/clinical_rag_guard/guideline_clause_splitter/service.py` | `tests/test_guideline_clause_splitter.py` |
| 多轮追问指代消解 | 解析医生多轮问诊中的药物/患者指代省略并执行受控临床术语扩展 | `POST /api/dialogue/resolve` | `src/clinical_rag_guard/dialogue_coref_resolver/coref_rewriter.py` `src/clinical_rag_guard/dialogue_coref_resolver/contracts.py` `src/clinical_rag_guard/dialogue_coref_resolver/service.py` | `tests/test_dialogue_coref_resolver.py` |
| 科室权限前置过滤 | 持久化科室/职称/密级 ACL 规则并在检索前按显式优先级裁剪候选集 | `POST /api/acl/evaluate` | `src/clinical_rag_guard/dept_acl_prefilter/acl_adjudicator.py` `src/clinical_rag_guard/dept_acl_prefilter/contracts.py` `src/clinical_rag_guard/dept_acl_prefilter/service.py` | `tests/test_dept_acl_prefilter.py` |
| 权限前置混合检索 | 在授权活跃池执行 BM25+稠密语义 RRF+IPS 秩融合与 LogSumExp 归一化 | `POST /api/search/hybrid` | `src/clinical_rag_guard/clinical_hybrid_search/rrf_fusion_engine.py` `src/clinical_rag_guard/clinical_hybrid_search/contracts.py` `src/clinical_rag_guard/clinical_hybrid_search/service.py` | `tests/test_clinical_hybrid_search.py` |
| 指南版本生效与废止中心 | 管理半开生效窗、隔离重叠版本、执行乐观锁热废止并刷新缓存失效摘要 | `POST /api/editions/revoke` | `src/clinical_rag_guard/edition_revocation_hub/revocation_engine.py` `src/clinical_rag_guard/edition_revocation_hub/contracts.py` `src/clinical_rag_guard/edition_revocation_hub/service.py` | `tests/test_edition_revocation_hub.py` |
| 跨段落精排与校准拒识 | 拟合温度缩放校准概率、执行 OOD/弱证据拒答并逐句核验活跃引用 | `POST /api/evidence/rerank` | `src/clinical_rag_guard/evidence_cross_reranker/calibrated_reranker.py` `src/clinical_rag_guard/evidence_cross_reranker/contracts.py` `src/clinical_rag_guard/evidence_cross_reranker/service.py` | `tests/test_evidence_cross_reranker.py` |
| 可溯源证据单审计台账 | 断言零废止零越权泄露、持久化拦截事件至 SQLite WAL 并原子导出 JSON | `GET /api/ledger/receipts` | `src/clinical_rag_guard/clinical_rag_ledger/receipt_auditor.py` `src/clinical_rag_guard/clinical_rag_ledger/contracts.py` `src/clinical_rag_guard/clinical_rag_ledger/service.py` | `tests/test_clinical_rag_ledger.py` |

## 3. 边界条件与可靠性设计

下表汇总系统在数值计算、时间窗口、并发版本、数据隔离及状态同步等关键边界上的工程保护策略：

| 边界场景 | 异常风险与背景 | 工程实现方案 | 代码位置 | 验证测试 |
| --- | --- | --- | --- | --- |
| 规则优先级冲突仲裁 | 多条科室/职称/密级 ACL 规则同时命中同一临床指南；直觉处理易导致：按规则表遍历顺序覆盖，调整顺序导致越权放行或结果漂移 | 采用 `(priority_rank, DENY优先, specificity, rule_id)` 确定性全序裁决并输出冲突审计记录 | `src/clinical_rag_guard/dept_acl_prefilter/acl_adjudicator.py:78` | `tests/test_dept_acl_prefilter.py::TestDeptAclPrefilter::test_rule_order_permutations_produce_identical_deny_overrides_allow` |
| 版本生效时间窗重叠控制 | 同指南族两个活跃修订版本生效时间窗存在重叠；直觉处理易导致：数据库按任意顺序返回旧版或新版，造成临床推荐冲突 | 严格校验半开区间 `[effective_from, effective_until)`，拦截重叠候选并写入隔离表，允许首尾相接窗口 | `src/clinical_rag_guard/edition_revocation_hub/revocation_engine.py:39` | `tests/test_edition_revocation_hub.py::TestEditionRevocationHub::test_overlapping_active_edition_is_quarantined_while_abutting_is_allowed` |
| 并发更新乐观锁冲突拦截 | 并发客户端携带陈旧版本号提交指南修订或废止更新；直觉处理易导致：无条件 `UPDATE` 导致陈旧提交静默覆盖最新临床修订状态 | 在 SQLite WAL 中以 `WHERE edition_id = ? AND row_version = ?` 强制乐观锁校验，冲突返回 `STALE_VERSION_CONFLICT` | `src/clinical_rag_guard/edition_revocation_hub/service.py:195` | `tests/test_edition_revocation_hub.py::TestEditionRevocationHub::test_optimistic_lock_rejects_stale_row_version_mutation` |
| 极端得分数值溢出稳定性 | 相关性或精排 Logits 达到 `±380`、`±600` 等极端数值；直觉处理易导致：直接 `math.exp(x)` 触发上溢 `OverflowError` 或下溢 `0/0` 得 `NaN` | 先减去局部最大值 `max(x)` 计算平移 LogSumExp 与安全 Softmax，并与 60 位高精度 `Decimal` 基线对账误差 `< 1e-9` | `src/clinical_rag_guard/clinical_hybrid_search/rrf_fusion_engine.py:146` | `tests/test_clinical_hybrid_search.py::TestClinicalHybridSearch::test_extreme_logits_logsumexp_matches_high_precision_decimal` |
| 置信度校准与分布外拒识 | 未校准精排分数盲目放行分布外（OOD）或弱依据追问；直觉处理易导致：对非临床问题或跨科无依据追问给出高置信度错误回答 | 通过验证集 NLL 最小化拟合温度缩放参数降低 ECE，并叠加 OOD 距离与词项覆盖率门限显式触发 `ABSTAIN_OOD` | `src/clinical_rag_guard/evidence_cross_reranker/calibrated_reranker.py:77` | `tests/test_evidence_cross_reranker.py::TestEvidenceCrossReranker::test_temperature_scaling_reduces_ece_and_nll_on_overconfident_logits` |
| 多字节混排与偏移映射保真 | 中英混排、全角数字剂量（`２．５ｍｇ／ｄ`）、组合音标与 Emoji 切分后偏移漂移；直觉处理易导致：先做 NFKC 规范化再取索引，切回原文时字符位置整体错位 | 按字素簇逐字符维护 `norm_to_raw_spans` 映射表，确保每条切分片段与剂量实体 `raw_text[start:end]` 逐字吻合 | `src/clinical_rag_guard/guideline_clause_splitter/offset_segmenter.py:90` | `tests/test_guideline_clause_splitter.py::TestGuidelineClauseSplitter::test_unicode_fullwidth_combining_emoji_offset_alignment` |
| 多路异构分数融合与位置纠偏 | BM25 与稠密语义分数尺度和分布异构且受历史曝光位置偏置影响；直觉处理易导致：原始分直接相加时某路放大 100 倍即完全垄断排序，新版低曝光条文被埋没 | 采用尺度不变的 RRF 秩融合与有界 IPS 逆倾向曝光纠偏，任意通道正数倍放缩均不改变融合排序 | `src/clinical_rag_guard/clinical_hybrid_search/rrf_fusion_engine.py:193` | `tests/test_clinical_hybrid_search.py::TestClinicalHybridSearch::test_rrf_ranking_is_invariant_under_100x_channel_scaling` |
| 版本与参数变更缓存自动失效 | 多阶段缓存依赖成环或版本废止/超参变更后静默复用陈旧检索缓存；直觉处理易导致：指南已废止或调整检索参数后仍返回旧缓存中的失效条文 | 内置阶段图 DFS 环检测与 `code_version + edition_digest + acl_digest + config_digest` 复合失效键，上游任一变动即失效旧缓存 | `src/clinical_rag_guard/edition_revocation_hub/revocation_engine.py:146` | `tests/test_edition_revocation_hub.py::TestEditionRevocationHub::test_stage_dag_cycle_detection_and_composite_cache_invalidation` |

## 4. 核心不变式与一致性约束

- 零泄露不变量：所有落盘问答证据单中，引用集合与已废止/过期版本集合交集恒为空，与 ACL 拒绝条文集合交集恒为空。
- 偏移不变量：任意指南切分条文与剂量实体满足 `raw_body[char_start:char_end] == raw_text`。
- 尺度与数值不变量：BM25 通道放大 100 倍或缩小 0.01 倍时融合排序序列逐项相等；极端 Logits `±380` / `±600` 下 LogSumExp Softmax 相对高精度 `Decimal` 误差 `< 1e-9`。
- 缓存失效不变量：任意指南废止、ACL 策略更新或检索超参变更均立即改变复合 `cache_key`，禁止陈旧命中。

## 5. 运行边界与非目标范围

- 当前为纯 Python 3.11 标准库实现，稠密语义向量采用确定性概念簇与符号哈希投影而非外部神经网络权重推理，不包含独立 GPU 向量数据库集群部署。
