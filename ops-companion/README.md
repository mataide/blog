# From MLOps to LLMOps to AgentOps: Companion Code

Runnable code examples from the blog post **"From MLOps to LLMOps to AgentOps: What Actually Changed"**.

Each directory maps to a section of the post. Every script is self-contained and independently runnable.

## Quick Start

```bash
python -m venv .venv && source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
cp .env.example .env   # then add your API keys
```

## Project Structure

| Directory | What it covers | API keys needed |
|-----------|---------------|------------------|
| `01_mlops_baseline/` | Classical ML experiment tracking with MLflow | None |
| `02_llmops_evaluation/` | LLM evaluation: MLflow GenAI, LangSmith, ROUGE pitfall | OpenAI (+ LangSmith for one script) |
| `03_tooling_comparison/` | Tracing with MLflow, LangSmith, and W&B Weave | OpenAI (+ LangSmith/W&B optional) |
| `04_agentops_safety/` | Budget gates, rate limiting, loop detection | None |
| `05_agent_evaluation/` | MLflow make_judge for agent trajectory scoring | OpenAI |

## Running Examples

### No API keys required

```bash
# MLOps baseline: trains a model, logs to MLflow
python 01_mlops_baseline/mlflow_experiment_tracking.py

# Why ROUGE scores are misleading for LLM evaluation
python 02_llmops_evaluation/rouge_pitfall.py

# Agent budget gate and loop detection demos
python 04_agentops_safety/budget_gate.py
python 04_agentops_safety/action_signature.py

# Run tests for safety modules
python -m pytest 04_agentops_safety/test_budget_gate.py -v
```

### With OPENAI_API_KEY

```bash
# MLflow 3 GenAI evaluation with LLM-as-judge
python 02_llmops_evaluation/mlflow_genai_eval.py

# Tracing comparison across platforms
python 03_tooling_comparison/mlflow_tracing.py
python 03_tooling_comparison/langsmith_tracing.py   # also needs LANGSMITH_API_KEY
python 03_tooling_comparison/weave_tracing.py       # also needs WANDB_API_KEY (or runs offline)

# Tracing overhead benchmark
python 03_tooling_comparison/tracing_benchmark.py

# Agent tool usage scorer
python 05_agent_evaluation/mlflow_tool_scorer.py
```

## Dependencies

All pinned versions in `requirements.txt`. Key packages:

- `mlflow==3.10.1` for experiment tracking, GenAI evaluation, and tracing
- `langsmith==0.7.22` for LangSmith tracing and evaluation
- `weave==0.52.31` for W&B Weave tracing
- `openai==1.68.0` for LLM calls
- `scikit-learn==1.6.1` for the classical ML baseline
- `rouge-score==0.1.2` for the ROUGE pitfall demonstration

## License

Code examples released as companion material for the blog post. Use freely.
