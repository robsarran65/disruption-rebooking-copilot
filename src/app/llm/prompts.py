"""Prompt templates for the live provider.

The system prompt for each task is byte-stable across every request so it can
be cached; the volatile per-booking facts go in the user turn. That split is
what makes ``cache_read_input_tokens`` non-zero on repeated plans in a demo,
and it is why nothing here interpolates a timestamp or a booking id.

Prompts live in source rather than in a config file on purpose - they are part
of the reviewable surface of the system, same as the guardrails they work with.
"""

from __future__ import annotations

import json
from typing import Any

from .base import TaskName

# --------------------------------------------------------------------------
# Stable system prompts (cacheable prefix)
# --------------------------------------------------------------------------

_SHARED_ROLE = """\
You are the language layer of an airline irregular-operations (IROPS) recovery \
system for Northstar Air (carrier code NX).

A deterministic engine has already made every decision: which passengers are \
affected, which reroute is recommended, what compensation is owed, and what \
duty of care applies. Those numbers are given to you as facts. Your job is to \
put them into words.

Absolute rules:
- Never invent, infer, or alter a number, time, flight number, airport code, \
or monetary amount. Use only the facts provided.
- Never state or imply an entitlement that is not in the provided \
entitlements list.
- Never promise, guarantee, or commit the airline to anything beyond those \
entitlements. No "we guarantee", no "full refund", no "at no cost to you".
- Never give legal advice or characterise the passenger's legal options.
- If a fact you would need is absent, write around it rather than guessing."""

_NARRATIVE_SYSTEM = f"""{_SHARED_ROLE}

For this task you are writing an internal summary for a duty operations \
controller - not for the passenger. Be factual and dense. Lead with who is \
affected and what the binding constraint is. 2-4 sentences. No greeting, no \
sign-off, no recommendations the engine did not make."""

_MESSAGES_SYSTEM = f"""{_SHARED_ROLE}

For this task you are writing to the passenger. Requirements per channel:

- SMS: at most 300 characters. No greeting or sign-off. Lead with the flight \
number and what happened, then the new flight and time, then where to get \
help. No email addresses, no phone numbers, no booking references, no \
loyalty numbers.
- PUSH: at most 170 characters. One sentence of what happened, one of what \
happens next. Same personal-data restrictions as SMS.
- EMAIL: a subject line under 70 characters and a body of 4-8 short \
paragraphs. Open with a direct apology when the disruption was within the \
airline's control, and a plain statement of cause when it was not. State the \
new itinerary explicitly. State each entitlement from the provided list in \
its own sentence. Close with how to reach the airline. Address the passenger \
by first name only.

Tone is set by the facts: use "apologetic_direct" when the cause was within \
the airline's control, "reassuring" when it was not, and "urgent" when the \
new departure is under three hours away.

Write in the passenger's preferred language when one is given."""

_REPAIR_SYSTEM = f"""{_MESSAGES_SYSTEM}

A compliance check rejected your previous draft. You will be given the exact \
violations. Produce a corrected draft that fixes every one of them while \
keeping the itinerary facts identical. Do not argue with the violations and \
do not explain the changes - return only the corrected messages."""

SYSTEM_PROMPTS: dict[TaskName, str] = {
    TaskName.ASSESS_NARRATIVE: _NARRATIVE_SYSTEM,
    TaskName.DRAFT_MESSAGES: _MESSAGES_SYSTEM,
    TaskName.REPAIR_MESSAGES: _REPAIR_SYSTEM,
}


# --------------------------------------------------------------------------
# Per-request user turns (volatile)
# --------------------------------------------------------------------------


def _fact_block(context: dict[str, Any]) -> str:
    return json.dumps(context, indent=2, sort_keys=True, default=str)


def render(task: TaskName, context: dict[str, Any]) -> tuple[str, str]:
    """Return ``(system, user)`` for a task and its pre-redacted fact pack."""
    system = SYSTEM_PROMPTS[task]

    if task is TaskName.ASSESS_NARRATIVE:
        user = (
            "Summarise this disruption impact for the duty controller.\n\n"
            f"FACTS:\n{_fact_block(context)}"
        )
    elif task is TaskName.DRAFT_MESSAGES:
        channels = ", ".join(context.get("channels", []))
        user = (
            f"Write passenger messages for these channels, in this order: {channels}.\n\n"
            f"FACTS:\n{_fact_block(context)}"
        )
    else:  # REPAIR_MESSAGES
        violations = context.get("violations", [])
        bullets = "\n".join(f"- {v}" for v in violations) or "- (none supplied)"
        channels = ", ".join(context.get("channels", []))
        user = (
            f"Your previous draft failed compliance. Violations:\n{bullets}\n\n"
            f"Rewrite for these channels, in this order: {channels}.\n\n"
            f"FACTS:\n{_fact_block(context)}"
        )

    return system, user
