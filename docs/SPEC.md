# Clinical RAG Guard 规格契约文档 (`docs/SPEC.md`)

## 1. 模块依赖 DAG 与跨模块状态传播

```text
M1 guideline_clause_splitter ──┐
M3 dept_acl_prefilter (WAL)  ──┼──► M4 clinical_hybrid_search ──► M6 evidence_cross_reranker ──┐
M5 edition_revocation_hub(WAL)─┘                                                                ├──► M7 clinical_rag_ledger (WAL + Atomic JSON)
M2 dialogue_coref_resolver ─────────────────────────────────────────────────────────────────────┘
M8 change_receipts (WAL) ◄── 同事务写入 ── M3 科室权限入口版本变更 / M5 换代接替 / 隔离转正
```

M8 `change_receipts` 为跨模块治理横切层（仅依赖 `core`），定义统一的 `ChangeReceipt` 契约、接替/隔离转正确定性裁定纯函数与 `version_change_receipts` WAL 持久化；M3/M5 在**同一个 SQLite 事务**内完成状态变更与回执写入。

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
| `STALE_VERSION_CONFLICT` | M5/M3 | 乐观锁 `expected_row_version`（指南版本或科室权限入口 `entry_version`/规则 `row_version`）与 WAL 当前版本不一致，旧提交被拦 |
| `EDITION_REVOKED_PREFILTER` | M4 | 检索前裁剪已废止版本条文 |
| `EDITION_QUARANTINED_PREFILTER` | M4 | 检索前硬裁剪 `QUARANTINED` 隔离版本条文（先于 ACL，隔离内容无论授权与否均不进候选池） |
| `EDITION_OUT_OF_WINDOW` | M4 | 检索前裁剪不在 `[effective_from, effective_until)` 内的过期/未生效条文 |
| `EDITION_SUCCESSION_COMMITTED` | M5/M8 | 提前接替原子提交：旧版窗口截断至 cutover 并置 `SUPERSEDED`，接替版自 cutover 立切 `ACTIVE` |
| `EDITION_SCHEDULED_SUCCESSION_COMMITTED` | M5/M8 | 到期接替原子提交：cutover 对齐旧版 `effective_until`，窗口首尾相接不截断 |
| `QUARANTINE_PROMOTION_COMMITTED` | M5/M8 | 隔离转正原子提交：隔离候选激活与冲突旧版关闭同事务完成，冲突记录核销并产出回执 |
| `ACL_PERMISSION_CHANGE_COMMITTED` | M3/M8 | 科室权限入口携带 `expected_entry_version` 的整表版本化替换提交，入口版本 +1 并产出回执 |
| `SUCCESSION_CUTOVER_BEFORE_OLD_EFFECTIVE_FROM` | M8 | 裁定的切换点早于旧版 `effective_from`，拒绝接替且不产生任何变更 |
| `SUCCESSION_SUCCESSOR_NOT_FOUND` | M5 | 未提供接替版记录或已持久化接替版 id，切换在写入前中止 |
| `ABSTAIN_OOD` | M6 | 分布外非临床或无领域覆盖问题触发拒答 |
| `ABSTAIN_INSUFFICIENT_EVIDENCE` | M6 | 校准置信度或词项证据覆盖度低于安全门限 |
| `ABSTAIN_NO_AUTHORIZED_EVIDENCE` | M6 | 经权限与版本前置过滤后无可用有效条文 |

### 3.1 接替与隔离转正裁定口径（M8）

系统对“提前接替骤然换口径”与“等旧版到期延误新规”的两难给出确定性裁定，纯函数 `adjudicate_succession_window` 不访问时钟/数据库，输入旧版与接替版半开窗、请求切换点与模式，输出唯一 `SuccessionRuling`：

| 模式 | 裁定规则 | cutover | 旧版窗口处理 |
|---|---|---|---|
| `AUTO`（默认，系统裁定） | 解析切换点 = 显式 `cutover_at` 或接替版 `effective_from`；若落在旧版窗内 → 提前接替；若不早于旧版 `effective_until` → 裁定为到期首尾相接 | 窗内请求点 / 旧版 `effective_until` | 提前时截断为 `[old_from, cutover)` 并置 `SUPERSEDED`；到期时窗口不变 |
| `EARLY_CUTOVER` | 强制提前接替；切换点必须满足 `old_from <= cutover < old_until` 且接替版 `effective_until > cutover` | 请求点 | 截断 |
| `SCHEDULED_EXPIRY` | 强制等待旧版自然到期 | `old_until` | 不截断，仅置 `SUPERSEDED` 标记接替关系 |

跨班次口径连续性的系统裁定：**cutover 是唯一口径边界，所有追问按自身 `query_timestamp` 落入半开窗口判定**。被截断的 `SUPERSEDED` 旧版在截断窗 `[old_from, cutover)` 内仍分类为 `ACTIVE`（`classify_edition_at_timestamp`），因此切换前发起、跨班次延续的追问保持旧口径；cutover 边界按半开语义归接替版；cutover 之后的新追问一律新口径。`REVOKED` 安全废止仍为全局绝对失效，不受时间戳影响。裁定理由、窗口前后值与口径告知文本写入变更回执 `adjudication` 与 `basis_notice`。

### 3.2 变更结果回执与同成同退原子性

`version_change_receipts` 表为每次换代/转正/权限变更持久化 `ChangeReceipt`（`receipt_id=CHG-…`、`change_kind`、`target_key`、`verdict∈{COMMITTED, REJECTED, ROLLED_BACK, QUARANTINED}`、`status_code`、调用方版本令牌 `expected_versions`、before/after 状态快照、裁定全文、SHA-256 `receipt_digest`、`created_at`）。

- 提前接替/隔离转正的**旧版条件更新（`WHERE edition_id=? AND row_version=?`）、接替版条件写入、隔离冲突核销、回执插入在同一个 SQLite WAL 事务**内提交；任一步失败（含接替侧版本号陈旧导致条件更新 0 行）整体回滚，完整旧版（状态、有效期、`row_version`、原因）原样保留，并落一条 `REJECTED` 回执。
- 科室权限入口 `dept_acl_entry_state.entry_version` 为整表并发令牌：首次提交要求 `expected_entry_version=0`（入口不存在）并提交为 1；之后必须携带当前版本，陈旧提交返回 `STALE_VERSION_CONFLICT` 且规则表不变，同时落 `REJECTED` 回执。单条规则另有 `dept_acl_rules.row_version` 乐观锁（`upsert_rule_versioned`）。
- 回执可经 `GET /api/change-receipts`、CLI `change-receipts`（含原子 JSON 导出）与 `ChangeReceiptService.list_receipts/export_receipts_json` 查询。
