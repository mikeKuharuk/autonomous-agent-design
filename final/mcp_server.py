"""MCP-сервер служби підтримки «Forge & Craft» (FastMCP, транспорт stdio): tools, resources і prompts.

Інструменти ДЗ1 переїхали за протокол MCP. Сервер викликає ті самі функції з core/tools.py, а аргументи
перевіряє тими самими Pydantic-схемами. Тому помилка валідації повертається моделі зрозумілим текстом,
а не падінням сервера. Дані — core/mock_data.py, одне джерело для всіх робіт курсу.

Примітиви:
- tools (5): get_player_profile, get_purchase_status, check_client, get_server_status,
  grant_compensation — ризиковий, у MAS виконується лише після рішення оператора (HITL);
- resources (2): policy://compensation — політика компенсацій; servers://regions — довідник регіонів;
- prompts (1): support_reply — шаблон підсумкової відповіді гравцю.

Журнал нарахувань зберігається у файлі MCP_STATE_PATH: його бачить і новий процес сервера
(наприклад, після «краху» в демо відновлення).

Запуск: python mcp_server.py (stdio). Відповіді інструментів — JSON {"status": "ok", "data": ...}
або {"status": "error", "error": {"type": ..., "message": ...}}.
"""

import json
import os
import sys
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server.fastmcp import FastMCP
from pydantic import Field, ValidationError

import core.tools as legacy
from core.execution import format_validation_error
from core.mock_data import COMPENSATION_BASE, LATEST_VERSION, MIN_SUPPORTED_VERSION

mcp = FastMCP("forge-support", log_level="WARNING")

STATE_PATH = Path(os.environ.get("MCP_STATE_PATH", "mcp_state.json"))

REGIONS = {
    "eu": "Європа",
    "na": "Північна Америка",
    "asia": "Азія",
    "latam": "Латинська Америка",
}


# ---------- Журнал нарахувань ----------

def load_grants() -> None:
    """Відновлює журнал нарахувань із файлу, щоб номери G-0001… не повторювались між процесами."""
    legacy.GRANTS.clear()
    if STATE_PATH.exists():
        legacy.GRANTS.extend(json.loads(STATE_PATH.read_text(encoding="utf-8")).get("grants", []))


def save_grants() -> None:
    STATE_PATH.write_text(json.dumps({"grants": legacy.GRANTS}, ensure_ascii=False, indent=2), encoding="utf-8")


def call_legacy(tool, **args) -> str:
    """Виклик інструмента ДЗ1: валідація його Pydantic-схемою; будь-яка помилка — JSON, а не виняток."""
    try:
        clean = tool.args_schema.model_validate(args).model_dump()
    except ValidationError as exc:
        return legacy.error("validation_error", format_validation_error(tool.name, exc))
    try:
        return tool.func(**clean)
    except Exception as exc:  # сервер не повинен падати через один виклик
        return legacy.error("execution_error", f"{type(exc).__name__}: {exc}")


# ---------- Tools ----------

PlayerId = Annotated[str, Field(description="ID гравця у форматі P-1234 (літера P, дефіс, 4 цифри).")]


@mcp.tool()
def get_player_profile(player_id: PlayerId) -> str:
    """Повертає профіль гравця: рівень, платформу, версію гри, країну, VIP і статус бану.

    Коли використовувати: гравець назвав свій ID і потрібні його рівень, платформа
    чи версія клієнта (наприклад, для розрахунку компенсації або перевірки бану).
    Коли НЕ використовувати: ID не названо — спершу попроси гравця його вказати.
    Помилки: not_found — гравця з таким ID немає (повторювати виклик немає сенсу);
    validation_error — ID не у форматі P-1234.
    """
    return call_legacy(legacy.get_player_profile, player_id=player_id)


@mcp.tool()
def get_purchase_status(
    player_id: PlayerId,
    transaction_id: Annotated[str, Field(description="Номер транзакції у форматі T-1234 (з чека магазину).")],
) -> str:
    """Повертає статус оплати й видачі товару за номером транзакції.

    Коли використовувати: гравець скаржиться, що оплачений товар не прийшов,
    зник або гроші повернули; потрібні і ID гравця, і номер транзакції.
    Коли НЕ використовувати: немає номера транзакції — попроси його в гравця.
    Статуси оплати: completed, refunded, failed, syncing (магазин ще передає дані).
    Помилки: not_found — транзакції немає; forbidden — транзакція іншого гравця.
    """
    return call_legacy(legacy.get_purchase_status, player_id=player_id, transaction_id=transaction_id)


@mcp.tool()
def check_client(
    platform: Annotated[str, Field(description="Платформа гравця: android або ios.")],
    app_version: Annotated[str, Field(description="Точна версія гри у форматі X.Y.Z, наприклад 2.3.0.")],
) -> str:
    """Перевіряє версію клієнта: чи вона підтримується, яка остання і які відомі краші на ній.

    Коли використовувати: гравець повідомляє про виліт, помилку запуску чи питає про
    оновлення, і відомі його платформа та точна версія гри.
    Коли НЕ використовувати: версію не названо або названо «остання» — попроси точну.
    Обмеження: лише android та ios; версія строго у форматі X.Y.Z.
    """
    return call_legacy(legacy.check_client, platform=platform, app_version=app_version)


@mcp.tool()
def get_server_status(
    region: Annotated[str, Field(description="Регіон: eu (Європа), na (Північна Америка), asia (Азія), latam.")],
) -> str:
    """Повертає поточний стан ігрових серверів регіону: працює, деградація чи обслуговування.

    Коли використовувати: гравець питає, чи працюють сервери, скаржиться на лаги,
    розриви з'єднання або на те, що гра не підключається.
    Коли НЕ використовувати: проблема стосується лише конкретного пристрою чи покупки.
    Статуси: operational, degraded, maintenance. Перелік регіонів — ресурс servers://regions.
    """
    return call_legacy(legacy.get_server_status, region=region)


@mcp.tool()
def grant_compensation(
    player_id: PlayerId,
    crystals: Annotated[int, Field(description=f"Скільки кристалів нарахувати, від 1 до {legacy.MAX_GRANT_CRYSTALS}.")],
    reason: Annotated[str, Field(description="Причина для журналу, 5–200 символів, наприклад «пропущений івент через KI-01».")],
) -> str:
    """Нараховує гравцю кристали як компенсацію. РИЗИКОВА ДІЯ: у MAS виконується лише після підтвердження оператора.

    Коли використовувати: гравцю належить компенсація, суму вже розраховано за політикою
    (ресурс policy://compensation, інструмент calculate_compensation), і гравець просить її нарахувати.
    Коли НЕ використовувати: проблему не підтверджено, сума не розрахована або гравець лише питає про розмір.
    Помилки: not_found — гравця немає; forbidden — гравець забанений; validation_error — сума поза межами.
    """
    load_grants()
    result = call_legacy(legacy.grant_compensation, player_id=player_id, crystals=crystals, reason=reason)
    if json.loads(result).get("status") == "ok":
        save_grants()
    return result


# ---------- Resources ----------

@mcp.resource("policy://compensation", mime_type="application/json")
def compensation_policy() -> str:
    """Політика компенсацій: базові суми за типом проблеми, формула й ліміти нарахування."""
    return json.dumps(
        {
            "base_crystals": COMPENSATION_BASE,
            "formula": "база × (1 + рівень / 100), для server_outage база × години (не більше 24); "
                       "округлення до десятків",
            "max_grant_crystals": legacy.MAX_GRANT_CRYSTALS,
            "approval": "кожне нарахування підтверджує оператор (approve / reject / edit)",
            "eligibility": "лише підтверджений технічний збій: відомий краш на версії гравця, збій сервера, "
                           "оплачений, але не виданий товар",
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.resource("servers://regions", mime_type="application/json")
def server_regions() -> str:
    """Довідник регіонів серверів і версій клієнта: коди для get_server_status і check_client."""
    return json.dumps(
        {
            "regions": REGIONS,
            "latest_client_version": LATEST_VERSION,
            "min_supported_version": MIN_SUPPORTED_VERSION,
        },
        ensure_ascii=False,
        indent=2,
    )


# ---------- Prompts ----------

@mcp.prompt()
def support_reply(role: str, tone: str = "дружній") -> str:
    """Шаблон підсумкової відповіді гравцю для агента з роллю role (tech, researcher, general)."""
    return (
        f"Ти — агент {role} служби підтримки гри «Forge & Craft». Коли інструменти більше не потрібні, "
        f"дай гравцю підсумкову відповідь українською, тон — {tone}:\n"
        "- 1–4 речення, лише факти з результатів інструментів у цій розмові;\n"
        "- спершу що з'ясовано, потім що робити гравцю (конкретна дія або строк);\n"
        "- не вигадуй ID, версій, сум і строків; якщо даних бракує — попроси їх;\n"
        "- не повторюй персональні дані гравця (email, телефон, номери карток і документів);\n"
        "- не обіцяй компенсацій і повернень — це вирішує billing разом з оператором."
    )


if __name__ == "__main__":
    mcp.run()
