"""Безпечне виконання інструментів: перевірка назви, валідація аргументів, тайм-аут, помилка — рядком."""

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Optional

from pydantic import ValidationError

from .tools import error

_executor = ThreadPoolExecutor(max_workers=4)


def format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """Перетворює помилку Pydantic на зрозуміле повідомлення для моделі."""
    parts = []
    for item in exc.errors():
        field = ".".join(str(loc) for loc in item["loc"]) or "аргументи"
        kind = item["type"]
        ctx = item.get("ctx", {})
        if kind == "missing":
            text = "обов'язкове поле відсутнє"
        elif kind == "extra_forbidden":
            text = "такого параметра немає"
        elif kind == "string_pattern_mismatch":
            text = f"не відповідає формату {ctx.get('pattern')}"
        elif kind == "literal_error":
            text = f"допустимі значення: {ctx.get('expected')}"
        elif kind in {"greater_than_equal", "less_than_equal", "greater_than", "less_than"}:
            text = f"значення поза межами ({item['msg']})"
        elif kind in {"string_too_short", "string_too_long"}:
            text = f"неприпустима довжина ({item['msg']})"
        elif kind == "value_error":
            text = str(ctx.get("error", item["msg"]))
        else:
            text = item["msg"]
        parts.append(f"{field}: {text}")
    return f"Некоректні аргументи для {tool_name}: " + "; ".join(parts) + ". Виправ аргументи й виклич ще раз."


def validate_args(tool, args: dict) -> tuple[Optional[dict], Optional[str]]:
    """Повертає (очищені аргументи, None) або (None, текст помилки валідації)."""
    try:
        return tool.args_schema.model_validate(args).model_dump(), None
    except ValidationError as exc:
        return None, error("validation_error", format_validation_error(tool.name, exc))


def run_tool(tools_by_name: dict, name: str, args: dict, timeout_s: float) -> tuple[str, Optional[dict]]:
    """Виконує інструмент і повертає (JSON-рядок результату, очищені аргументи або None)."""
    tool = tools_by_name.get(name)
    if tool is None:
        return error("unknown_tool", f"Інструмента {name} не існує. Доступні: {', '.join(tools_by_name)}."), None
    clean_args, validation_error = validate_args(tool, args)
    if validation_error:
        return validation_error, None
    if timeout_s <= 0:
        return error("timeout", f"{name} не виконано: вичерпано ліміт часу."), clean_args
    try:
        return _executor.submit(lambda: tool.func(**clean_args)).result(timeout=timeout_s), clean_args
    except FutureTimeout:
        return error("timeout", f"{name} не відповів за {timeout_s:.1f} с (загальний ліміт часу)."), clean_args
    except Exception as exc:  # інструмент не повинен валити граф
        return error("execution_error", f"{type(exc).__name__}: {exc}"), clean_args


def is_ok(content: str) -> bool:
    try:
        return json.loads(content).get("status") == "ok"
    except (json.JSONDecodeError, AttributeError):
        return False
