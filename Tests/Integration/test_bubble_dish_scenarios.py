"""End-to-end conversation scenarios for the Bubble & Dish demo."""

from __future__ import annotations

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.conversation_engine import BubbleAndDishConversationEngine


@pytest.fixture
def engine() -> BubbleAndDishConversationEngine:
    return BubbleAndDishConversationEngine(store=InMemoryConversationStore())


def test_new_conversation_resets_history_and_reports_whatsapp_disconnected(engine) -> None:
    engine.handle("c1", "I'd like cat grooming on Saturday")
    result = engine.start_new("c1")

    assert result["status"] == "started"
    assert result["whatsapp_status"] == "disconnected"
    history = engine.get_history("c1")
    assert [message["role"] for message in history["messages"]] == ["assistant"]
    assert engine.get_history("c1")["context"] == {}


def test_official_contact_details_are_shared_with_prototype_caveat(engine) -> None:
    result = engine.handle("c2", "What is your phone number?")

    assert "+91 93724 77853" in result["response"]
    assert "prototype" in result["response"].casefold()


def test_location_uses_official_address(engine) -> None:
    result = engine.handle("c3", "Where are you located?")

    response = result["response"]
    assert "Juhu Tara Road" in response
    assert "Santacruz West" in response
    assert "website" in response.casefold()


def test_opening_hours_have_caveat(engine) -> None:
    result = engine.handle("c4", "What time are you open?")

    response = result["response"].casefold()
    assert "10:00 am to 9:00 pm" in response
    assert "confirm" in response


def test_pricing_explains_booking_based_quote_and_never_invents(engine) -> None:
    result = engine.handle("c5", "How much is The Bubble Spa?")

    response = result["response"].casefold()
    assert "does not publish fixed prices" in response
    assert "confirm" in response
    assert "\u20b9" not in result["response"]
    assert "booking is confirmed" not in response


def test_handoff_request_gets_truthful_limitation(engine) -> None:
    result = engine.handle("c6", "Can you connect me to a human agent?")

    response = result["response"].casefold()
    assert "cannot transfer" in response or "can't transfer" in response
    assert "+91 93724 77853" in result["response"]
    assert "someone will call" not in response


def test_daycare_question_lists_service_without_promising_a_slot(engine) -> None:
    result = engine.handle("c8", "Do you offer daycare for dogs?")

    response = result["response"].casefold()
    assert "daycare" in response
    assert "club b&d" in response
    assert "available" not in response


def test_context_is_retained_for_one_client(engine) -> None:
    engine.handle("c7", "I'd like cat grooming on Saturday")
    result = engine.handle("c7", "In Juhu")

    response = result["response"].casefold()
    assert "cat grooming" in response
    assert "saturday" in response
    assert "juhu" in response
