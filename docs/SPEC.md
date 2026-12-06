# Clinical RAG Guard 规格契约文档 (`docs/SPEC.md`)

## 1. 模块依赖 DAG 与跨模块状态传播

```text
M1 guideline_clause_splitter ──┐
M3 dept_acl_prefilter (WAL)  ──┼──► M4 clinical_hybrid_search ──► M6 evidence_cross_reranker ──┐
M5 edition_revocation_hub(WAL)─┘                                                                ├──► M7 clinical_rag_ledger (WAL + Atomic JSON)
M2 dialogue_coref_resolver ─────────────────────────────────────────────────────────────────────┘
```

跨模块状态与版本传播链路：
1. `edition_revocation_hub` 与 `dept_acl_prefilter` 将指南修订状态（含 `row_version` 与生效窗）和科室 ACL 规则持久化至 SQLite WAL，分别输出确定性 SHA-256 摘要 `edition_digest` 与 `acl_digest`。
2. `clinical_hybrid_search` 在任何 BM25 或稠密打分前执行双重硬裁剪（先过滤非活跃/已废止版本，再按科室/职称/密级过滤 ACL 拒绝项），并以 `SHA-256(code_version | edition_digest | acl_digest | config_digest | query_scope)` 作为缓存键；一旦发生版本废止、ACL 变更或超参修改，旧缓存立即失效。
3. `evidence_cross_reranker` 二次核验活跃版本集合，执行温度缩放概率校准与 OOD 距离拒识，并逐句校验引用摘录在原条文中的偏移有效性。
4. `clinical_rag_ledger` 对最终问答证据单执行零废止引用与零越权引用硬断言，写入 SQLite WAL（`qa_evidence_receipts`、`audit_interception_events`）并支持原子 JSON 导出。

## 2. 核心数学定义与数值容限

### 2.1 原文字符偏移映射（M1）
- 对每个基础字符及其后续组合变音符/变体选择符（Unicode 类别 `Mn/Mc/Me`、`\ufe0f`）组成字素簇 `[raw_start, raw_end)`，逐簇执行 NFKC 与变音符剥离，输出字符数组 `norm[0..L-1]` 与逐字符映射表 `span[k] = (raw_start, raw_end)`。
- 任意规范化子区间 `[a, b)` 回映原文半开区间 `[span[a][0], span[b-1][1])`，保证不变量：`raw_text[char_start:char_end] == clause.raw_text`。

### 2.2 权限裁决全序（M3）
对所有命中请求的 ACL 规则按四元组升序排序：
$$K(r) = (\text{priority\_rank},\ \mathbb{I}[\text{effect}=\text{ALLOW}],\ -\text{specificity}(r),\ \text{rule\_id})$$
最小键规则胜出，结果完全独立于规则写入或数据库扫描顺序；同优先级下 `DENY` 严格覆盖 `ALLOW`。

### 2.3 RRF 秩融合与 IPS 纠偏（M4）
- 仅在授权且活跃候选池 $\mathcal{C}_{\text{eligible}}$ 上计算 Okapi BM25（$k_1=1.5, b=0.75$）与 $d=64$ 维 L2 归一化稠密语义余弦相似度。
- 通道秩融合（对任意通道正数倍放缩严格不变）：
$$\text{RRF}(d) = \frac{w_{\text{lex}}}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k_{\text{rrf}} + \text{rank}_{\text{dense}}(d)}$$
- 历史曝光逆倾向权重（IPS）：
$$p(r) = \max\left(p_{\min}, \frac{1}{r^{\alpha}}\right),\quad w_{\text{IPS}}(r) = \min\left(2.0, p(r)^{-0.35}\right)$$

### 2.4 LogSumExp 稳定相关性归一化（M4）
对任意极端分数向量 $x_1, \dots, x_n$（包含 $\pm 380$、$\pm 600$）：
$$m = \max_i x_i,\quad \text{LSE}(x) = m + \ln \sum_{i=1}^{n} e^{x_i - m},\quad P_i = e^{x_i - \text{LSE}(x)}$$
相对 60 位高精度 `Decimal` 基线的逐元素最大绝对误差要求 `< 1e-9`，且零 `NaN`/`Inf`。

### 2.5 温度缩放概率校准与 ECE（M6）
- 校准概率：$p_i(T) = \sigma((z_i - \delta) / T)$，其中 $T > 0$ 通过验证集二元负对数似然（NLL）最小化拟合。
- 期望校准误差（10 等宽分桶）：
$$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \left| \text{acc}(B_b) - \text{conf}(B_b) \right|$$
- OOD 拒识门限：结合临床术语密度与最高条文词项覆盖率计算 `ood_distance`，当 `ood_distance >= 0.82` 时输出 `ABSTAIN_OOD`；当校准置信度 `< 0.56` 或词项覆盖率 `< 0.16` 时输出 `ABSTAIN_INSUFFICIENT_EVIDENCE`。

## 3. 退化与拦截原因码表

| 原因码 | 产生模块 | 触发条件 |
|---|---|---|
| `ACL_EXPLICIT_DENY` | M3 | 命中显式拒绝规则（含同优先级拒绝覆盖放行） |
| `ACL_NO_MATCH_DEFAULT_DENY` | M3 | 未命中任何放行规则，触发默认拒绝 |
| `ACL_CLEARANCE_NOT_GRANTED` | M3 | 医师个人授权密级不包含目标指南密级 |
| `EDITION_WINDOW_OVERLAP` | M5 | 新注册活跃版本与同指南族现有活跃版本半开区间重叠，转入隔离表 |
| `INVALID_EFFECTIVE_WINDOW` | M5 | `effective_until <= effective_from` 非法时间窗 |
| `STALE_VERSION_CONFLICT` | M5 | 乐观锁 `expected_row_version` 与 WAL 当前 `row_version` 不一致 |
| `EDITION_REVOKED_PREFILTER` | M4 | 检索前裁剪已废止版本条文 |
| `EDITION_OUT_OF_WINDOW` | M4 | 检索前裁剪不在 `[effective_from, effective_until)` 内的过期/未生效条文 |
| `ABSTAIN_OOD` | M6 | 分布外非临床或无领域覆盖问题触发拒答 |
| `ABSTAIN_INSUFFICIENT_EVIDENCE` | M6 | 校准置信度或词项证据覆盖度低于安全门限 |
| `ABSTAIN_NO_AUTHORIZED_EVIDENCE` | M6 | 经权限与版本前置过滤后无可用有效条文 |
