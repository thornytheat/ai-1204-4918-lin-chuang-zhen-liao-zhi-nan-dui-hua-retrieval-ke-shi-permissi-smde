> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Clinical RAG Guard (`clinical_rag_guard`)

面向医院临床诊疗指南多轮对话检索的纯后端检索与权限-版本治理引擎（Python 3.11 纯标准库、SQLite WAL 持久化、CLI + `ThreadingHTTPServer` HTTP API）。

核心输入为医生多轮诊疗追问、临床指南多版本修订本以及科室/职称/密级访问控制（ACL）策略；核心产物为**权限前置过滤、零引用废止指南、带逐句原文字符偏移引用与可追溯摘要链的问答证据单**。

## 架构与模块边界

项目下设 8 个物理隔离的领域子包，严格满足有向无环依赖（DAG），跨模块仅通过公开契约（`contracts.py` / `service.py` / `__init__.py`）交互：

1. `guideline_clause_splitter`（M1）：中英混排、全角剂量单位、组合变音符与医学缩写的原文字符级 `[start, end)` Offset 保形切分。
2. `dialogue_coref_resolver`（M2）：医生多轮追问的药物/病症指代消解、省略继承与受控医学术语扩展。
3. `dept_acl_prefilter`（M3）：基于 SQLite WAL 的科室/职称/密级 ACL 规则持久化、检索前硬裁剪与确定性优先级裁决（同优先级拒绝优先于放行）；科室权限入口 `entry_version` 与规则 `row_version` 双乐观锁拦截陈旧提交并产出变更回执。
4. `clinical_hybrid_search`（M4）：仅在有效且授权池内执行的 BM25 + 稠密语义 RRF 秩融合、IPS 曝光偏置纠偏、LogSumExp 稳定相关性归一化与上游摘要联动缓存失效；`QUARANTINED` 隔离版本在版本门禁层独立硬裁剪。
5. `edition_revocation_hub`（M5）：基于 SQLite WAL 的临床指南半开生效窗 `[effective_from, effective_until)` 管理、重叠版本隔离、乐观锁版本切换与复合缓存失效键生成；提供同事务原子的新旧换代接替（截断旧版有效期 + 立切新版）与隔离转正，切换失败整体回滚、完整旧版保留。
6. `evidence_cross_reranker`（M6）：跨段落证据精排、温度缩放校准（ECE 降低）、OOD 分布外拒识与逐句原文引用核验。
7. `clinical_rag_ledger`（M7）：跨模块权限拦截与废止剔除审计、零泄露不变量断言、SQLite WAL 证据单落盘与原子 JSON 导出。
8. `change_receipts`（M8，跨模块治理横切层）：统一 `ChangeReceipt` 变更结果回执（换代/隔离转正/隔离入库/科室权限变更）、接替与隔离转正口径的确定性裁定（`AUTO/EARLY_CUTOVER/SCHEDULED_EXPIRY` + 跨班次半开窗边界）、`version_change_receipts` WAL 持久化与原子 JSON 导出。

## 快速运行

### 1. 运行完整单元测试与端到端测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. CLI 命令

```bash
# 运行标准多轮临床诊疗对话演示（心内科/内分泌科/肿瘤科）
PYTHONPATH=src python3 -m clinical_rag_guard.cli demo

# 运行退化与安全边界验证（越权访问、废止旧版诱导、OOD拒答、Unicode偏移、极端Logits、100x缩放、重叠版本、乐观锁、热废止缓存失效）
PYTHONPATH=src python3 -m clinical_rag_guard.cli degraded

# 执行单次医生追问并返回可溯源问答证据单
PYTHONPATH=src python3 -m clinical_rag_guard.cli ask \
  --department CARDIOLOGY \
  --rank ATTENDING \
  --query "非瓣膜性房颤患者CrCl 38 mL/min时利伐沙班怎么减量？"

# 通过乐观锁废止指定指南版本
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 revoke \
  --edition-id GL-CARD-AF-2025-V2 \
  --expected-version 1 \
  --reason "药监安全更新废止旧版"

# 新旧指南换代：系统裁定提前接替——同一事务截断旧版有效期并立切接替版（同成同退）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 succeed \
  --old-edition-id GL-CARD-AF-2025-V2 \
  --expected-old-version 1 \
  --successor-file ./new_edition.json \
  --cutover-at 2026-07-01T00:00:00Z \
  --mode AUTO --reason "2026版规范提前接替"

# 隔离转正：将重叠隔离候选激活为正式版，同时原子关闭冲突旧版并核销隔离冲突
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 promote \
  --candidate-edition-id GL-CARD-AF-2026-DRAFT \
  --expected-old-version 1 \
  --expected-candidate-version 1 \
  --cutover-at 2026-07-01T00:00:00Z

# 并发改科室权限：凭入口版本号拦截旧提交（expected-version 不匹配返回 STALE_VERSION_CONFLICT）
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 acl-change \
  --entry-id DEPT-CARDIOLOGY-PORTAL \
  --expected-version 1 \
  --rules-file ./department_acl_policies.json

# 查看换代/隔离转正/权限变更的变更结果回执并原子导出
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 change-receipts \
  --kind QUARANTINE_PROMOTION \
  --export-json ./exports/change_receipts.json

# 一键运行换代/隔离转正/ACL 版本并发治理演示（内存库）
PYTHONPATH=src python3 -m clinical_rag_guard.cli governance-demo

# 查看并原子导出问答证据单台账
PYTHONPATH=src python3 -m clinical_rag_guard.cli --db ./clinical_rag.sqlite3 ledger \
  --export-json ./exports/clinical_rag_ledger.json
```

换代/转正与权限变更的 HTTP 入口：`POST /api/editions/succession`、`POST /api/editions/promote-quarantine`、`POST /api/acl/permissions/change`、`GET /api/acl/entry`、`GET /api/change-receipts`（见 `GET /routes`）。每次提交返回结构化 `ChangeReceipt`（含裁定口径、cutover、前后状态与 SHA-256 摘要）；陈旧版本返回 HTTP 409 `STALE_VERSION_CONFLICT`，原子切换失败时旧版完整保留并落 `REJECTED` 回执。

### 3. 启动 HTTP API 服务

```bash
PYTHONPATH=src CLINICAL_RAG_HOST=0.0.0.0 CLINICAL_RAG_PORT=8000 python3 -m clinical_rag_guard.api
```

Docker Compose 一键部署（容器端口 `8000`，宿主机映射端口 `18218`）：

```bash
docker compose up --build -d
curl http://127.0.0.1:18218/healthz
curl http://127.0.0.1:18218/routes
```

## 规格与深度文档

- 数据契约、数学公式与原因码清单见 [docs/SPEC.md](docs/SPEC.md)
- `docs/ARCHITECTURE.md`：子系统边界、关键工程约束与回归测试索引。
