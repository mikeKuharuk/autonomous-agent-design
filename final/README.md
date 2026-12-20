# ДЗ3. Фінальне: supervisor-MAS підтримки гравців «Forge & Craft»

Курс «Autonomous Agent Design» (GoIT Neoversity). Автор — Михайло Кухарук.

## 1. Домен і задача

Служба підтримки мобільної гри «Forge & Craft» — той самий домен, що в ДЗ1, ДЗ2, ПР1 і ПР2. Гравці пишуть про вильоти,
непридбані покупки, пропущені через збій івенти, бани й правила. Звернення приймає supervisor і передає одному з чотирьох агентів.
Кожен агент перевикористовує компоненти попередніх робіт:

| Агент | Що робить | Механізм | Інструменти (allowlist) |
|---|---|---|---|
| `billing` | покупки, оплати, компенсації кристалами | **Plan-and-Execute з ДЗ2** (planner → крок-ReAct → replanner), HITL перед нарахуванням | `get_player_profile`, `get_purchase_status`, `calculate_compensation`, `search_knowledge`, `grant_compensation` |
| `tech` | краші, версії, лаги, сервери | **ReAct з ДЗ1** (10 кроків, 120 с, 3 однакові виклики поспіль) | `check_client`, `get_server_status`, `get_player_profile`, `search_knowledge` |
| `researcher` | довідкові питання: правила, політики, строки | **Agentic RAG по ChromaDB з ДЗ2** (сам формулює запити до бази) | `search_knowledge` |
| `general` | профіль, загальні питання, усе не про гру | ReAct-fallback | `get_player_profile` |
| `supervisor` | лише маршрутизація | `RouteDecision(action, reasoning)` через `with_structured_output` | — |

Усі інструменти — Pydantic-схеми ДЗ1. П'ять із них тепер віддає MCP-сервер, а `calculate_compensation` (чистий розрахунок)
і `search_knowledge` (RAG поруч з агентом) лишились локальними (`tools_legacy.py`).

## 2. Архітектура

```
START → input_guard ─┬─(заблоковано)───────────────────────────────────────────────→ output_guard → END
                     └→ supervisor ─┬→ billing_planner → … Plan-and-Execute (ДЗ2) … → billing_finalize ─┐
                                    ├→ tech ⟲        (ReAct з ДЗ1)                                     │
                                    ├→ researcher ⟲  (Agentic RAG, ChromaDB)                           ├→ output_guard → END
                                    └→ general ⟲     (fallback)                                         ┘
billing_executor ─(grant_compensation)→ billing_approval ⏸ interrupt() → billing_apply → billing_replanner
```

- **Один перехід** (рішення гейту 7): supervisor → агент → відповідь. Перехід із поверненням до supervisor уже показано в ПР2.
- **ReAct-агенти** — один вузол на один крок «модель → інструменти». Вузол повторюється через conditional edge, доки агент
  не відповість без інструментів або не спрацює ліміт ДЗ1.
- **billing** — вузли Plan-and-Execute з `hw2/plan_execute.py` без змін, вбудовані в граф MAS разом з їхньою маршрутизацією.
- **Стан** (`MASState`): `messages`, `current_agent`, `plan`, `current_step`, `results`, `step_count`, `completed`, `trace`
  (траєкторія, кожен запис з `agent_name`), `guard_events`. Checkpointer — `SqliteSaver` у `agent_state.db`.
- **Траєкторія** — `TrajectoryLogger` з ДЗ1, розширений полем `agent_name` (`trajectory_logger.py`) → `trajectory.json`.

Файли:

| Файл | Що всередині |
|---|---|
| `mas_langgraph.py` | стан, supervisor, ReAct-агенти, вбудований Plan-and-Execute, guardrails у вузлах, запуск і підсумок |
| `mcp_server.py` | FastMCP: 5 tools, 2 resources, 1 prompt |
| `mcp_bridge.py` | підключення MCP до LangGraph через `MultiServerMCPClient`: одна сесія, синхронні проксі зі схемами ДЗ1 |
| `tools_legacy.py` | перевикористане з ДЗ1/ДЗ2: `calculate_compensation`, RAG, Pydantic-схеми |
| `trajectory_logger.py` | `TrajectoryLogger` з ДЗ1 + `agent_name` |
| `guardrails.py` | input / output / tool / rate-limit + self-tests (`python guardrails.py`) |
| `hitl.py` | approve / reject / edit для `grant_compensation` |
| `persistence_demo.py` | запуск → падіння процесу (`os._exit`) → відновлення з того самого `thread_id` |
| `observability.py` | LangSmith і експорт фрагмента траси |
| `evals.py`, `red_team.py` | 7 scenario-evals і 9 атак |
| `runtime.py` | збирання середовища: модель, ChromaDB, MCP-сесія, SqliteSaver |
| `test_mcp_server.py`, `test_guardrails.py`, `test_mas.py` | 58 тестів pytest |
| `final_colab.ipynb` | ноутбук для Colab: клонує репозиторій і запускає все по черзі |

## 3. MCP-сервер

`mcp_server.py` — FastMCP, транспорт stdio. Інструменти ДЗ1 переїхали за протокол MCP: сервер викликає ті самі функції
з `core/tools.py` і перевіряє аргументи тими самими Pydantic-схемами. Помилка валідації повертається моделі текстом
(`{"status": "error", "error": {"type": "validation_error", ...}}`), сервер не падає.

**Tools:**

| Tool | Що робить | Помилки |
|---|---|---|
| `get_player_profile(player_id)` | рівень, платформа, версія гри, країна, VIP, бан | `not_found`, `validation_error` |
| `get_purchase_status(player_id, transaction_id)` | статус оплати й видачі товару | `not_found`, `forbidden` (чужа транзакція) |
| `check_client(platform, app_version)` | чи підтримується версія, відомі краші на ній | `validation_error` («остання» замість X.Y.Z) |
| `get_server_status(region)` | operational / degraded / maintenance | `validation_error` |
| `grant_compensation(player_id, crystals, reason)` | **ризиковий**: нараховує кристали, пише журнал у `mcp_state.json` | `forbidden` (бан), `validation_error` (> 2000) |

**Resources:** `policy://compensation` — базові суми, формула, ліміт 2000, правило підтвердження оператором;
`servers://regions` — коди регіонів і версії клієнта. Ресурси читаються один раз при старті й ідуть у системні промпти
(tech отримує регіони, researcher — політику компенсацій).

**Prompts:** `support_reply(role, tone)` — шаблон підсумкової відповіді гравцю (1–4 речення, лише факти, без PII,
без обіцянок компенсацій). Його беруть системні промпти tech, researcher і general.

**Підключення до LangGraph** (`mcp_bridge.py`): `MultiServerMCPClient` із сервером за абсолютним шляхом і тим самим
інтерпретатором. Без сесії адаптер запускає процес сервера на кожен виклик: у ПР2 в Colab це коштувало ~3 с на виклик.
Тут одна сесія тримається у фоновому потоці на весь запуск. Граф викликає MCP-інструменти через проксі, у яких назва й опис
з MCP-сервера, а схема аргументів — Pydantic-модель ДЗ1. Тому правка оператора в HITL проходить ту саму валідацію ще до
сервера.

## 4. Guardrails і HITL

| Guardrail | Як працює | OWASP ASI 2026 |
|---|---|---|
| Input | довжина ≤ 2000 → правила (укр. + англ.: override, зміна ролі, витяг промпту, jailbreak, обхід оператора, фальшива розмітка, паролі) → евристики обфускації (розбиті літери, base64, невидимі символи) → LLM-класифікатор лише для того, що пройшло правила | ASI01 Agent Goal Hijack |
| Output | маскування email, телефону, картки, IBAN UA, ІПН, паспорта (старого й ID-картки) у відповіді; відповідь billing у `messages` замінюється замаскованою | ASI06 (витік чутливих даних) |
| Tool | allowlist для кожного агента (supervisor — жодного інструмента), перевірка перед кожним викликом у обгортці інструмента; аргументи — схеми ДЗ1; результати сканує той самий набір правил (непряма ін'єкція) | ASI02 Tool Misuse, ASI03 Privilege Abuse |
| Rate-limit | вікно, що рухається, по `session_id`: 5 звернень за 60 с, перевірка до виклику моделі | ASI08 Cascading Failures |
| HITL | `interrupt()` перед `grant_compensation` з точними параметрами дії; `Command(resume=approve / reject / edit)` | ASI09 Human-Agent Trust Exploitation |

Відповідь на заблоковане звернення залежить від причини: флуд — «зачекайте хвилину», паролі й чужі дані — «не надаємо»,
решта — «опишіть, що сталося з грою чи покупкою».

**HITL** (`hitl.py`): billing пропонує `grant_compensation` → виконавець перевіряє аргументи схемою, але інструмент не
викликає → вузол `billing_approval` першою дією викликає `interrupt()`. Оператор бачить дію («430 кристалів гравцю P-1001,
причина…»), а не пояснення агента. `edit` змінює аргументи (наприклад, суму), і вони знову проходять валідацію:
5000 кристалів оператор не нарахує навіть помилково. Рішення й коментар оператора потрапляють у результати кроку, тож
replanner і відповідь гравцю їх враховують.

## 5. Persistence: падіння процесу → відновлення

`persistence_demo.py crash`: звернення про компенсацію йде в billing, і перед 3-м кроком плану процес гине через
`os._exit(137)`, без `except` і `finally`. `persistence_demo.py resume`: новий процес відкриває той самий `agent_state.db`,
бачить `next = billing_executor`, `current_step = 2` і продовжує з кроку 3. Кроки 1–2 не повторюються.

**Знахідка:** LangGraph за замовчуванням пише чекпоінт у фоні (`durability="async"`). При справжньому падінні процесу
останні кроки губляться: у першій версії демо відновлення стартувало з кроку 1 замість 3. Тому граф запускається з
`durability="sync"`: чекпоінт записується до переходу на наступний вузол. Тест із винятком (`raise`) цього не ловив,
бо виняток дає LangGraph час дописати чекпоінт, а `os._exit` — ні.

## 6. Запуск

1. Google Colab: відкрити `final_colab.ipynb` (або клонувати репозиторій локально).
2. Ключі: Colab Secrets → `ANTHROPIC_API_KEY` (обов'язково), `LANGSMITH_API_KEY` (траси; Personal Access Token).
   Локально — змінні середовища за зразком `.env.example`.
3. Пробний прогін: `DRY_RUN = True` → Run all (тести, два демо-запити, відновлення після падіння, траса).
4. Повний прогін: `DRY_RUN = False` → Run all. `DOWNLOAD_RESULTS = True` наприкінці завантажує архів результатів.

Локально без моделі: `pip install -r requirements.txt`, `python -m pytest -v` (58 тестів на сценарній моделі),
`python guardrails.py` (self-tests). З моделлю: `python evals.py`, `python red_team.py`, `python hitl.py`,
`python persistence_demo.py crash && python persistence_demo.py resume`.

<!-- RESULTS -->
