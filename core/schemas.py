"""Структурована фінальна відповідь агента підтримки."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

ToolName = Literal[
    "get_player_profile",
    "get_purchase_status",
    "check_client",
    "get_server_status",
    "calculate_compensation",
    "search_knowledge",
    "grant_compensation",
]


class Evidence(BaseModel):
    tool: ToolName = Field(description="Інструмент, який повернув цей факт.")
    fact: str = Field(description="Коротко сам факт, наприклад «оплата completed, товар не видано».")


class SupportAnswer(BaseModel):
    answer: str = Field(description="Відповідь гравцю українською, 1–4 речення.")
    category: Literal["purchase", "technical", "account", "server", "other"] = Field(
        description="Тип звернення: purchase — покупки; technical — краші й версія клієнта; "
        "account — акаунт і бани; server — стан серверів; other — інше."
    )
    resolved: bool = Field(description="Чи вирішено звернення без участі людини.")
    next_action: Literal["none", "compensation", "escalate", "wait"] = Field(
        description="Наступна дія: none — нічого; compensation — гравцю належить компенсація; "
        "escalate — потрібна людина (білінг, модерація); wait — проблема тимчасова, треба зачекати."
    )
    evidence: list[Evidence] = Field(
        description="Факти з результатів інструментів у цій розмові. Порожній список, якщо інструменти не викликались."
    )
    compensation: Optional[int] = Field(
        default=None,
        description="Сума компенсації в кристалах — лише якщо її повернув calculate_compensation, інакше null.",
    )
