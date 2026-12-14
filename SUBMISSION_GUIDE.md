# Team Chaotic Era — PLE Competition Execution & Submission Playbook (v3.0)

本指南已根据冲金红队复审（AEGIS v3.0）全面升级，包含**异地候选隔离验证**、**省额度诊断实验策略**与**防 `manifest.json` 哈希失配的冻结提交流程**。

---

## 0. 项目目录位置

下文假设两个仓库位于同一工作目录下。在同一个终端中设置路径，凭据只保存在提交仓库外。

```bash
export PLE_WORKSPACE="$PWD"
export AEGIS="$PLE_WORKSPACE/chaotic-era-aegis"
export PLE="$PLE_WORKSPACE/chaotic-era-ple/ple"
```

[赛事提交要求](https://www.kaggle.com/competitions/physical-engineerings-last-exam/overview)允许本地模型和评审生成公开 Dev 结果。使用本地路线时，复制干净仓库，只在副本的 `submission.yaml` 将 `model_api` 改为 `openai-compatible/qwen3:8b` 并添加 `model_base_url: https://llm.example.org/v1`。本地服务需鉴权，评测前先配置专用的 `MODEL_API_KEY` 和数据集访问凭据，清除第三方代理及评审环境变量。在官方 `kit check` 和 `eval/run.py` 命令中使用副本路径并追加 `--model-base-url http://localhost:8090/v1`，此时默认用同一本地模型评审。以下示例展示另一条使用自有代理的路线，可能产生费用。

本地评测后，使用官方 `kit artifacts <entry> --from <run>` 原样导入结果。正式仓库模型保留 `google-cloud/gemini-4-argon`。记录两个配置、提交哈希、评审模型和数据版本。检查 kit 的差异警告是否仅涉及模型声明，保留原始清单，在 Writeup 如实披露。

## 1. 本地验证与单测（\$0 零额度必过门槛）

在跑任何付费真题之前，先确保全套 P0/P1 回归测试与官方 `kit check --cancel-test` 全绿：

```bash
# 1. 跑 AEGIS v3.0 全套回归测试（含阶段截止点、异地候选隔离、4态预检、原子轮次压缩、白名单脱敏、取消竞态等）
cd "$AEGIS"
uv run --python 3.12 --with openai==2.15.0 --with websockets==15.0.1 \
  --with pytest --with pytest-asyncio --with pyyaml --with matplotlib --with numpy \
  pytest -v tests/test_aegis_suite.py

# 2. 用官方 kit 校验配置、密钥扫描与构建
cd "$PLE"
uv run python -m kit validate "$AEGIS"
```

---

### 官方采集回归（合成任务，零模型额度）

本地 Docker 需已有 `python:3.11-slim`。此回归使用官方 Relay 与 capture，测试会启动断网任务容器和本地 SSE 替身。覆盖候选写坏后取消、终止 400、新快照失败、目标劣化、正常发布和发布回执丢失。

```bash
cd "$AEGIS"
PYTHONPATH=../chaotic-era-ple/ple uv run --python 3.12 \
  --with openai==2.15.0 --with websockets==15.0.1 --with pytest \
  --with pyyaml --with matplotlib --with numpy python tests/test_official_capture.py
```

## 2. 最省额度的科学实验顺序（先小样本诊断，再冻结全量导出！）

### 2.1 第一步：4 题跨题型诊断组（`--no-export`，验证真实网关与 4 类交付物）
使用当前赛事指南列出的 `google-cloud/gemini-4-argon`。配好 `ple/local.env`（`MODEL_PROXY_URL`、`MODEL_PROXY_KEY`、所需的 Hugging Face 与 Judge 访问配置）后，先挑覆盖 **IFC 路由、ZIP 计算书、Checks-Judge、MCP Rubric** 的 4 道代表题跑一次：

```bash
cd "$PLE"
uv run python -m kit check "$AEGIS" \
  --env-file local.env --cancel-test

uv run python eval/run.py "$AEGIS" \
  --env-file local.env --no-export \
  --tasks data-hall-mep-routing,wind-diaphragm-shear,lv-cable-sizing,solar-supplemental-review
```

检查 4 题是否都有可采集交付物和预期的应用操作收据。任何门槛隔离不可用、网关请求错误或发布结果待确认都要先解释并复验。

### 2.2 第二步：跨模型与消融对比运行（全部加 `--no-export`！）
在相同数据集 revision 与相同 Judge 下，对比第 2 个模型（如 `google-cloud/gemini-3.8-flash` 或 `google-cloud/claude-opus-5-5`）及消融开关（结果均保存在 `ple/runs/<run>/`，**不要覆盖主仓库文件**）。

### 2.3 第三步：【关键防呆】先冻结 Git 仓库代码，再跑最终 29 题正式导出！
> **为什么必须先冻结代码？**  
> 官方 `artifacts/manifest.json` 会计算仓库内除 `artifacts/` 和 `.env` 外**所有文件的 `harness.tree` 哈希**！如果你跑完 29 题之后又去修改仓库里的代码、`figures/` 或 `.md` 文件（除纯 README/LICENSE/CHANGELOG 只有提示外），会导致 `manifest.json` 与提交 commit 的 `harness.tree` 不一致而产生警告！

标准冻结与导出工序：
```bash
# 1. 确认 submission.yaml 指向最终提交模型（如 google-cloud/gemini-4-argon），提交所有代码改动，工作树完全干净
cd "$AEGIS"
git status -s   # 必须为空！

# 2. 跑完整 29 道公开 Dev 题，由 eval/run.py 原样导出 artifacts/ 和 manifest.json
cd "$PLE"
uv run python eval/run.py "$AEGIS" \
  --env-file local.env

# 3. 如有个别 Judge 超时，离线重评并同步导入（不重跑 Harness）
# uv run python eval/run.py --regrade runs/<run> --env-file local.env
# uv run python -m kit artifacts "$AEGIS" --from runs/<run>

# 4. 立刻将原样导出的 artifacts/ 提交进 Git（此后不要再改仓库内任何文件！）
cd "$AEGIS"
git add -- artifacts/ && git commit -m "AEGIS v3.0 harness and official 29-task dev artifacts"
```

---

## 3. 在仓库外部生成真实图表与最终 Kaggle Writeup（零污染冻结树！）

将分析 JSON、图 2、图 3 和填好真实数据的最终版 Writeup 输出到**仓库外部目录** `../chaotic-era-writeup-out/`，既方便上传到 Kaggle 网页编辑器，又保证提交的 Git Commit 与 `manifest.json` **100% 字节级吻合**！

```bash
mkdir -p "$PLE_WORKSPACE/chaotic-era-writeup-out"
cd "$AEGIS"

# 1. 解析官方 results.json（精确按获选 trial 关联遥测，统计覆盖率、成本与耗时）
uv run --python 3.12 --with pyyaml python tools/analyze_runs.py \
  --dev-set ../chaotic-era-ple/ple/eval/dev_set.yaml \
  --run "AEGIS v3 (Gemini 4 Argon)=../chaotic-era-ple/ple/runs/<primary_run>" \
  --run "AEGIS v3 (Gemini 3.8 Flash)=../chaotic-era-ple/ple/runs/<second_model_run>" \
  --run "AEGIS v3 w/o QA Audit=../chaotic-era-ple/ple/runs/<ablation_run>" \
  --out ../chaotic-era-writeup-out/analysis_summary.json

# 2. 一键生成全部 3 张必选图（含真实 Pareto 曲线与 Grader 分层图）+ 封面图到外部目录
uv run --python 3.12 --with matplotlib --with numpy --with pyyaml python tools/generate_figures.py \
  --out-dir ../chaotic-era-writeup-out \
  --analysis ../chaotic-era-writeup-out/analysis_summary.json
```

复制 `WRITEUP_TEMPLATE.md` 到 `../chaotic-era-writeup-out/FINAL_KAGGLE_WRITEUP.md`，填入真实数值与案例并确认 `wc -w < 2000`。

---

## 4. 最终提交前核验（必须看到 `ready to submit`！）

```bash
# 1. 运行一键预检（单测 + 仓库体积 + kit artifacts + kit check --cancel-test）
bash "$AEGIS"/scripts/preflight_submit.sh

# 2. 离线容器重评已提交的 artifacts/，核对最终 Dev 分数
cd "$PLE"
uv run python eval/run.py --artifacts "$AEGIS" \
  --env-file local.env

# 3. Push 到公开 GitHub 仓库并复制 40 位 Commit SHA
cd "$AEGIS"
git remote -v
git push -u origin main
git rev-parse HEAD
```
