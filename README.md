# Simple Deep Research - Stage 2 Agents

这是一个同步多 agent 研究写作助手骨架。

它不是直接复刻 open_deep_research 的异步 supervisor/researcher 结构，而是先做一个更可控的同步版本：

```text
ClarifierAgent
  -> BriefAgent
  -> PlannerAgent
  -> SearchAgent
  -> EvidenceAgent
  -> VerifierAgent
  -> SynthesizerAgent
  -> WriterAgent
  -> CriticAgent
  -> optional revision
```

## 设计原则

1. 每个 agent 只负责一个阶段。
2. 每个 agent 的输出都用 Pydantic schema 固定。
3. 所有中间状态都进入 `ResearchState`，方便调试和未来迁移到 LangGraph。
4. Search provider 独立抽象，后面可以替换 Tavily / DuckDuckGo / Exa / arxiv。
5. 默认使用 mock LLM + mock search，先保证控制流稳定。
6. 仍然是同步执行，不使用 async / await。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## 运行 mock pipeline

```bash
python main.py "Compare LangGraph and AutoGen for building research agents"
```

## 运行测试

```bash
pytest
```

## 切换真实模型

`.env`:

```bash
RESEARCH_AGENT_MOCK_LLM=0
OPENAI_API_KEY=your_key
RESEARCH_MODEL=openai:gpt-4.1-mini
```

## 目录

```text
src/research_agent/
├── config.py
├── state.py
├── llm.py
├── prompts.py
├── tools.py
├── orchestrator.py
└── agents/
    ├── base.py
    ├── clarifier.py
    ├── brief.py
    ├── planner.py
    ├── searcher.py
    ├── evidence.py
    ├── verifier.py
    ├── synthesizer.py
    ├── writer.py
    └── critic.py
```
