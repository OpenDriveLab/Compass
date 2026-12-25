"""Unified prompt: Information + Guide + Questions + Answer Format.

QA and VA share Information + Guide. QA asks only the supervised fields and answers one line
per field; VA asks all six questions and answers with future video + actions.
``previous_plan`` is an input independent of the sampled QA fields.

Stages are a list of descriptions; stage IDs are 1-based positions.
"""

from __future__ import annotations

from collections.abc import Sequence

from Compass.compass.data.qa_targets import (
    DEFAULT_KF_HERE_RADIUS_M,
    EXPLORED_AREA_VALUES,
    GROUNDING_QA_FIELDS,
    KF_DIRECTION_VALUES,
    MAX_HISTORY_IDS,
    Q6_QUESTION,
    validate_here_radius,
)

INFORMATION_MAP = (
    "Keyframe map:\nPast supplied keyframe camera poses in the current body frame; C/red arrow is current position/heading, blue markers/arrows are historical positions/headings. "
    "Blue labels are history IDs; ranges and comma-separated labels preserve every ID even when markers overlap. "
    "The drawing may rotate: use the +x/+y axes and current red heading, not screen orientation. Coordinates/ticks are metres; nearby poses may share a marker but are not necessarily the same position."
)

GUIDE = (
    "Guide:\nUse historical camera views for landmarks and progress, "
    "the map as an auxiliary spatial reference, "
    "and the current view for present progress and immediate motion. Use only supplied past/current observations; history IDs refer to camera frames, not map markers.\n"
    "When the instruction or supplied observations support a likely target direction, make progress toward it along a feasible route. When the direction is uncertain, inspect plausible target cues or promising routes, using supplied history to reduce repeated nearby views and back-and-forth scans. Allow turns needed for navigation or new evidence; past camera headings do not prove that a target or an unobstructed area was seen."
)

# Answer order; stop is always asked and target_kf / target_kf_direction come as a pair.
QA_FIELD_ORDER = ("stop", "stage", "plan", *GROUNDING_QA_FIELDS, "explored_area")
# Question order differs from answer order.
QUESTION_ORDER = ("stage", "stop", "plan", *GROUNDING_QA_FIELDS, "explored_area")
VA_FIELDS = QA_FIELD_ORDER
PLAN_VALUES = ("front", "left", "right")

_QA_FORMAT_LINES = {
    "stop": "stop: <true|false>",
    "stage": "stage: <stage id>",
    "plan": "plan: <front|left|right>",
    "target_kf": "target_kf: <0-based history id|none>",
    "target_kf_direction": "target_kf_direction: <" + "|".join(KF_DIRECTION_VALUES) + ">",
    "explored_area": "explored_area: <none or checked directions in left;right;back order>",
}


def canonical_qa_fields(fields: Sequence[str]) -> tuple[str, ...]:
    requested = set(fields)
    unknown = requested - set(QA_FIELD_ORDER)
    if unknown:
        raise ValueError(f"unknown QA fields {sorted(unknown)!r}")
    if "stop" not in requested:
        raise ValueError("QA fields must contain 'stop'")
    if ("target_kf" in requested) != ("target_kf_direction" in requested):
        raise ValueError("target_kf and target_kf_direction must be requested together")
    return tuple(field for field in QA_FIELD_ORDER if field in requested)


def build_information(instruction: str, stages: Sequence[str], *, previous_plan: str | None = None) -> str:
    """Reasoner images are ``[history..., map, current]``."""
    instruction = instruction.strip()
    if not instruction or not stages:
        raise ValueError("instruction and stages must be non-empty")
    plan = "\n".join(f"{i}. {description.strip()}" for i, description in enumerate(stages, 1))
    parts = [
        f"Navigation instruction:\n{instruction}",
        f"Stage plan:\n{plan}",
        ("Visual history:\nHistorical camera frames are chronological and have local 0-based IDs. "
        "The last two input frames are map, then current; neither has a history ID."),
        INFORMATION_MAP,
        "Current observation:\nThe final camera frame is the current view.",
    ]
    if previous_plan is not None:
        if previous_plan not in PLAN_VALUES:
            raise ValueError(f"previous_plan must be one of {PLAN_VALUES}, got {previous_plan!r}")
        parts.append(f"previous plan: {previous_plan}")
    return "\n\n".join(parts)


def build_questions(
    fields: Sequence[str],
    *,
    grounding_stage_id: int | None = None,
    grounding_here_radius_m: float = DEFAULT_KF_HERE_RADIUS_M,
) -> str:
    """``grounding_stage_id=None`` asks about the current stage, otherwise names an earlier stage."""
    here_radius = validate_here_radius(grounding_here_radius_m)
    if grounding_stage_id is not None and (type(grounding_stage_id) is not int or grounding_stage_id < 1):
        raise ValueError("grounding_stage_id must be a positive stage ID or None")
    fields = set(canonical_qa_fields(fields))
    grounding_stage = (
        "the currently executed stage" if grounding_stage_id is None else f"stage {grounding_stage_id} in the stage plan"
    )
    questions = {
        "stage": "Which stage is currently being executed?",
        "stop": "Should the agent stop now?",
        "plan": "What is the current intended motion: front, left, or right?",
        "target_kf": f"Which supplied historical keyframe most recently shows a target of {grounding_stage}? Answer its local 0-based history ID, or none. A revisited target can serve multiple stages; exclude the map and current view.",
        "target_kf_direction": "Relative to the current position and heading, where is that keyframe's camera position? Choose front, front_left, left, back_left, back, back_right, right, or front_right (45-degree sectors; front is +/-22.5 degrees). "
        f"Answer here within {here_radius:g} metres regardless of historical heading, or none if target_kf is none. Judge the camera position, not the object position, historical heading, next motion, or screen orientation; use images jointly with the map when supplied. Shared map markers do not imply here.",
        "explored_area": Q6_QUESTION,
    }
    ordered = [f for f in QUESTION_ORDER if f in fields]
    return "Questions:\n" + "\n".join(f"{i}. {questions[f]}" for i, f in enumerate(ordered, 1))


def build_qa_answer_format(fields: Sequence[str]) -> str:
    lines = [_QA_FORMAT_LINES[field] for field in canonical_qa_fields(fields)]
    return "Answer format:\nAnswer only with the following lines, in this order:\n" + "\n".join(lines)


def build_va_answer_format(horizon: int) -> str:
    return f"Answer format:\nAnswer with the next {horizon} video frames and their {horizon} aligned actions."


def build_qa_prompt(
    instruction: str,
    stages: Sequence[str],
    fields: Sequence[str],
    *,
    grounding_stage_id: int | None = None,
    grounding_here_radius_m: float = DEFAULT_KF_HERE_RADIUS_M,
    previous_plan: str | None = None,
) -> str:
    return "\n\n".join((
        build_information(instruction, stages, previous_plan=previous_plan),
        GUIDE,
        build_questions(fields, grounding_stage_id=grounding_stage_id, grounding_here_radius_m=grounding_here_radius_m),
        build_qa_answer_format(fields),
    ))


def build_va_prompt(
    instruction: str, stages: Sequence[str], horizon: int, *, previous_plan: str | None = None
) -> str:
    return "\n\n".join((
        build_information(instruction, stages, previous_plan=previous_plan),
        GUIDE,
        build_questions(VA_FIELDS),
        build_va_answer_format(horizon),
    ))


def build_qa_answer(
    fields: Sequence[str],
    *,
    stop: bool,
    stage_id: int | None = None,
    plan: str | None = None,
    target_kf: int | None = None,
    target_kf_direction: str | None = None,
    explored_area: str | None = None,
) -> str:
    """Supervised answer, one line per field in answer order."""
    lines: list[str] = []
    for field in canonical_qa_fields(fields):
        if field == "stop":
            lines.append(f"stop: {'true' if stop else 'false'}")
        elif field == "stage":
            if stage_id is None:
                raise ValueError("stage requested without stage_id")
            lines.append(f"stage: {int(stage_id)}")
        elif field == "plan":
            if plan not in PLAN_VALUES:
                raise ValueError(f"plan must be one of {PLAN_VALUES}, got {plan!r}")
            lines.append(f"plan: {plan}")
        elif field == "target_kf":
            if target_kf is not None and not 0 <= target_kf < MAX_HISTORY_IDS:
                raise ValueError(f"target_kf must be in [0, {MAX_HISTORY_IDS - 1}] or None")
            lines.append(f"target_kf: {'none' if target_kf is None else target_kf}")
        elif field == "target_kf_direction":
            if target_kf_direction not in KF_DIRECTION_VALUES or (target_kf is None) != (target_kf_direction == "none"):
                raise ValueError("target_kf_direction must be valid and none iff target_kf is None")
            lines.append(f"target_kf_direction: {target_kf_direction}")
        elif field == "explored_area":
            if explored_area not in EXPLORED_AREA_VALUES:
                raise ValueError(f"explored_area must be one of {EXPLORED_AREA_VALUES}")
            lines.append(f"explored_area: {explored_area}")
    return "\n".join(lines)
