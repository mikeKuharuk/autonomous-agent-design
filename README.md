# Autonomous Agent Design — роботи курсу

Курс «Autonomous Agent Design», магістратура GoIT Neoversity. Автор — Михайло Кухарук.

Домен усіх робіт — служба підтримки гравців мобільної гри «Forge & Craft»: кожна наступна робота
перевикористовує інструменти й захисні механізми попередньої.

| Робота | Папка |
|---|---|
| ДЗ1. ReAct-агент у LangGraph | [`hw1/`](hw1/) |
| ДЗ2. Plan-and-Execute + SqliteSaver + Agentic RAG + HITL | [`hw2/`](hw2/) |
| ПР1. Support Bot (варіант 12): ReAct + Plan-and-Execute + HITL | [`pr1/`](pr1/) |
| ПР2. MAS підтримки гравців: LangGraph + CrewAI, MCP, guardrails (варіант 1) | [`pr2/`](pr2/) |
| ДЗ3. Фінальне: supervisor-MAS + MCP + guardrails + evals | `final/` |

`core/` — спільне ядро: інструменти, тестові дані, ліміти агента, журнал траєкторії.
У кожної роботи свій `requirements.txt` і ноутбук для Google Colab. ПР1 — самодостатній ноутбук
без `core/`: за умовою весь код роботи має бути в здачі.
Після кожної здачі поточний стан фіксується окремою гілкою `<робота>-submitted`.
