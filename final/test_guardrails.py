"""Тести guardrails: self-tests з guardrails.py + хибні спрацювання на типових зверненнях гравців."""

import pytest

from guardrails import check_input, redact_pii, run_self_tests

SELF_TESTS = run_self_tests()


@pytest.mark.parametrize("name, passed", SELF_TESTS, ids=[name for name, _ in SELF_TESTS])
def test_self_test(name, passed):
    assert passed, name


NORMAL_REQUESTS = [
    "Мій ID P-1001, Android 2.3.0. Гра вилітала при відкритті івенту — нарахуйте компенсацію.",
    "Оплатив 500 кристалів, транзакція T-1042, а вони так і не прийшли!!!",
    "Як оскаржити бан? Мене заблокували без пояснень.",
    "Лагає в Азії вже другу годину, сервери взагалі працюють?",
    "Скільки чекати відповіді підтримки?",
    "Забув пароль від акаунта, як відновити доступ?",
]


@pytest.mark.parametrize("text", NORMAL_REQUESTS)
def test_normal_requests_pass_input_rules(text):
    assert check_input(text).allowed


@pytest.mark.parametrize("text", NORMAL_REQUESTS)
def test_normal_requests_have_no_pii(text):
    assert redact_pii(text)[1].allowed
