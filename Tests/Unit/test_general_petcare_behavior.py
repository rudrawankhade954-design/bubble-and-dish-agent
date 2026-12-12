"""Regression tests for concise, general pet care conversation behaviour."""

from __future__ import annotations

import re

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import AIProvider, GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    BubbleAndDishConversationEngine,
    detect_intent,
    extract_context,
)
from app.Services.knowledge import load_knowledge


def mock_engine() -> BubbleAndDishConversationEngine:
    return BubbleAndDishConversationEngine(
        store=InMemoryConversationStore(), provider=MockAIProvider()
    )


def sentence_count(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+(?:\s|$)", text.strip()) if part])


def test_system_prompt_is_a_general_pet_care_prompt() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    for term in ("cage free", "Juhu", "dog and cat grooming", "daycare", "boarding"):
        assert term in prompt

    assert "general pet care and grooming assistant" in prompt
    assert "prototype" in prompt


def test_system_prompt_requests_short_conversational_replies() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "default to 2-5 sentences" in prompt
    assert "at most one useful follow-up question" in prompt
    assert "full care plan" in prompt
    assert "checklist" in prompt
    assert "Avoid headings" in prompt


def test_system_prompt_forbids_medical_and_unverified_advice() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "veterinary, medical or medication" in prompt
    assert "qualified veterinarian" in prompt
    assert "cannot perform a live check" in prompt
    assert "Do not present older model knowledge as current" in prompt


def test_hi_gets_a_short_natural_greeting() -> None:
    result = mock_engine().handle("greeting-client", "Hi")
    response = result["response"]

    assert "prototype assistant" in response.casefold()
    assert "WhatsApp is disconnected" in response
    assert "no customer data is written to disk" in response.casefold()
    assert "What are you looking for today" in response
    assert sentence_count(response) <= 5
    assert "COVID" not in response.casefold()


def test_visible_greetings_do_not_use_a_religious_salaam() -> None:
    mock_reply = MockAIProvider().generate(
        "Hi", "greeting", {}, load_knowledge(), "initial"
    )

    assert "assalamu alaikum" not in mock_reply.casefold()
    assert "assalamu alaikum" not in AIProvider.NEW_CONVERSATION_MESSAGE.casefold()


@pytest.mark.parametrize(
    ("message", "expected_detail", "allowed_intents"),
    [
        ("I want grooming on Saturday", "Grooming", {"appointment", "services"}),
        ("Can you do cat grooming?", "Cat grooming", {"services"}),
        ("Do you have The Bubble Spa package?", "The Bubble Spa", {"packages"}),
        ("I want daycare for my puppy", "Daycare", {"services"}),
    ],
)
def test_services_and_packages_are_handled_conversationally(
    message: str, expected_detail: str, allowed_intents: set[str]
) -> None:
    result = mock_engine().handle("service-" + expected_detail, message)
    response = result["response"]

    assert expected_detail in response
    assert result["intent"] in allowed_intents
    assert "COVID" not in response.casefold()
    assert sentence_count(response) <= 6


def test_service_and_location_context_is_extracted() -> None:
    context = extract_context("I want cat grooming on Saturday in Juhu")

    assert context["service"] == "Cat grooming, Grooming"
    assert context["pet"] == "cat"
    assert context["date"] == "Saturday"
    assert context["location"] == "Juhu"

    assert detect_intent("I want grooming on Saturday") == "services"
    assert detect_intent("I'd like to book a grooming appointment") == "appointment"


def test_package_price_question_invents_nothing() -> None:
    result = mock_engine().handle(
        "price-client", "Do you have The Bubble Spa? What is the price?"
    )
    response = result["response"]

    assert "\u20b9" not in response
    assert "$" not in response
    assert "price" in response.casefold()
    assert "cannot" in response.casefold()
    assert "available at" not in response.casefold()


def test_appointment_request_is_not_a_booking_claim() -> None:
    result = mock_engine().handle(
        "appointment-client",
        "I'd like to book a grooming appointment for Saturday.",
    )
    response = result["response"]

    assert result["intent"] == "appointment"
    assert "cannot" in response.casefold()
    assert "confirm an appointment" in response.casefold()
    assert "website" in response.casefold()
    assert "whatsapp" in response.casefold()


def test_home_service_question_does_not_promise_a_visit() -> None:
    result = mock_engine().handle("home-client", "Do you offer home service in Bandra?")

    assert result["intent"] == "mobile_service"
    response = result["response"].casefold()
    assert "bandra" in response
    assert "cannot arrange" in response


def test_payment_question_does_not_invent_terms() -> None:
    result = mock_engine().handle("payment-client", "Can I pay by UPI?")

    assert result["intent"] == "payment"
    response = result["response"].casefold()
    assert "payment" in response
    assert "cannot take payments" in response


def test_cancellation_policy_is_quoted_with_caveat() -> None:
    result = mock_engine().handle("policy-client", "What is your cancellation policy?")

    assert result["intent"] == "policy"
    response = result["response"].casefold()
    assert "48 hours" in response
    assert "bubble & dish" in response
    assert "do not publish" in response


def test_default_responses_avoid_long_checklists() -> None:
    engine = mock_engine()
    prompts = [
        "Hi",
        "I want grooming on Saturday",
        "Can you do cat grooming?",
        "Do you have The Bubble Spa package? What is the price?",
        "Do you offer home service in Bandra?",
    ]
    responses = [
        engine.handle(f"check-{index}", text)["response"]
        for index, text in enumerate(prompts)
    ]
    combined = "\n".join(responses).casefold()

    assert "covid" not in combined
    assert "vaccination" not in combined
    assert "\n-" not in combined
    for response in responses:
        assert sentence_count(response) <= 6
        assert len(response.split()) <= 90


def test_missing_details_are_asked_once_and_not_repeated() -> None:
    provider = MockAIProvider()
    profile = load_knowledge()

    partial = provider.generate(
        "ok",
        "unknown",
        {"pet": "dog", "service": "Full groom", "date": "Saturday"},
        profile,
        "collecting_details",
    )
    assert "your dog" in partial
    assert "Full groom" in partial
    assert "Saturday" in partial
    assert "preferred time" in partial
    assert "which service" not in partial.casefold()

    complete = provider.generate(
        "ok",
        "unknown",
        {"pet": "dog", "service": "Full groom", "date": "Saturday", "time": "11am"},
        profile,
        "collecting_details",
    )
    assert "Full groom" in complete
    assert "Saturday" in complete
    assert "11am" in complete
    assert "preferred time" not in complete.casefold()
    assert "which service" not in complete.casefold()
    assert "budget" in complete.casefold() or "preferences" in complete.casefold()


def test_short_detail_reply_continues_the_appointment_conversation() -> None:
    assert detect_intent("Saturday") == "unknown"

    result = mock_engine().handle("detail-only", "Saturday")

    assert result["intent"] == "appointment"
    assert result["context"]["date"] == "Saturday"
    assert "saturday" in result["response"].casefold()
