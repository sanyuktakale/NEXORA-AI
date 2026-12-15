"""Pure-Python Gemini productivity tools service for NEXORA AI (Cycle 12).

Provides six structured single-turn productivity tools built cleanly on top of
the existing `AIService` (never instantiating a separate Gemini API client and
never importing `streamlit`):

1. Text Summarizer
2. Email Generator
3. Grammar & Writing Improver
4. Action-Item Extractor
5. Meeting Notes Generator
6. Content Rewriter
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from services.ai_service import AIService
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.ai_tools")

MAX_TOOL_INPUT_CHARS: Final[int] = 12_000
MAX_SHORT_OPTION_CHARS: Final[int] = 150
DEFAULT_TOOL_MAX_OUTPUT_TOKENS: Final[int] = 1024

GENERATED_DISCLAIMER: Final[str] = (
    "AI-generated draft based only on your submitted text. Review and edit before "
    "use; generated details are not externally verified."
)

TOOL_HONESTY_RULE: Final[str] = (
    "Work strictly from the text provided inside <user_input>. Do not invent "
    "unprovided facts, statistics, names, dates, URLs, citations, or commitments, "
    "and never claim generated statements are externally verified. Only when an "
    "explicit slot or field (such as a recipient, owner, deadline, or meeting attendee) "
    "is expected and missing from <user_input>, mark that slot as `[Not specified]`, "
    "`[Unassigned]`, or `[To be confirmed]` rather than inventing it; do not add "
    "unsolicited `[Not specified]` bullets for unmentioned topics. Do not claim to "
    "send emails, access external apps, search uploaded documents, or execute "
    "autonomous actions."
)

SUMMARY_FORMAT_OPTIONS: Final[tuple[str, ...]] = (
    "Bullet Points",
    "Executive Paragraph",
    "Key Takeaways + TL;DR",
)
SUMMARY_LENGTH_OPTIONS: Final[tuple[str, ...]] = ("Brief", "Medium", "Detailed")
EMAIL_TONE_OPTIONS: Final[tuple[str, ...]] = (
    "Professional",
    "Friendly",
    "Concise",
    "Formal",
)
GRAMMAR_FOCUS_OPTIONS: Final[tuple[str, ...]] = (
    "Fix Grammar & Clarity",
    "Polish Flow & Readability",
    "Make Concise",
)
ACTION_STYLE_OPTIONS: Final[tuple[str, ...]] = (
    "Action Checklist",
    "Owner & Deadline Table",
    "Priority Grouped",
)
MEETING_STYLE_OPTIONS: Final[tuple[str, ...]] = (
    "Standard Minutes",
    "Executive Brief",
    "Project Sync Notes",
)
REWRITE_TONE_OPTIONS: Final[tuple[str, ...]] = (
    "Professional",
    "Simple & Beginner-Friendly",
    "Casual & Engaging",
    "Technical & Precise",
    "Concise",
)
REWRITE_FORMAT_OPTIONS: Final[tuple[str, ...]] = (
    "Preserve Structure",
    "Paragraphs",
    "Bullet List",
)

AI_TOOL_KEYS: Final[tuple[str, ...]] = (
    "text_summarizer",
    "email_generator",
    "grammar_improver",
    "action_item_extractor",
    "meeting_notes_generator",
    "content_rewriter",
)


class AIToolsError(Exception):
    """Base error raised by NEXORA AI productivity tools."""


class AIToolValidationError(AIToolsError):
    """Raised when tool selection, options, or input text fails validation."""


@dataclass(frozen=True)
class AIToolSpec:
    """Declarative metadata, prompt templates, and model tuning for one tool."""

    key: str
    name: str
    description: str
    input_label: str
    input_placeholder: str
    system_instruction: str
    prompt_template: str
    temperature: float
    max_output_tokens: int = DEFAULT_TOOL_MAX_OUTPUT_TOKENS


@dataclass(frozen=True)
class AIToolPrompt:
    """Validated system instruction and prompt ready for `AIService` execution."""

    tool_key: str
    tool_name: str
    system_instruction: str
    user_prompt: str
    input_char_count: int
    options_summary: dict[str, str | bool]
    temperature: float
    max_output_tokens: int


@dataclass(frozen=True)
class AIToolResult:
    """Structured output returned by `AIToolsService.run_tool()`."""

    tool_key: str
    tool_name: str
    output_text: str
    model: str
    input_char_count: int
    options_summary: dict[str, str | bool]
    disclaimer: str = GENERATED_DISCLAIMER


AI_TOOL_SPECS: Final[dict[str, AIToolSpec]] = {
    "text_summarizer": AIToolSpec(
        key="text_summarizer",
        name="Text Summarizer",
        description="Distill articles, study notes, or reports into structured summaries.",
        input_label="Source text to summarize",
        input_placeholder="Paste an article, report excerpt, or study notes here...",
        system_instruction=(
            "You are NEXORA AI's Text Summarizer. Summarize the user's text "
            "accurately and concisely using the requested format and length. "
            "Highlight only claims explicitly supported by <user_input>. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Summarize the text inside <user_input>.\n"
            "Format: __FORMAT__\n"
            "Length: __LENGTH__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.25,
    ),
    "email_generator": AIToolSpec(
        key="email_generator",
        name="Email Generator",
        description="Draft clear, ready-to-edit emails from your purpose and key points.",
        input_label="Email purpose & key points",
        input_placeholder=(
            "Describe why you are writing, main points to include, and any requested next step..."
        ),
        system_instruction=(
            "You are NEXORA AI's Email Generator. Write a well-structured email draft "
            "containing a Subject line, greeting, clear body, and sign-off placeholder. "
            "Use placeholders like `[Recipient Name]` or `[Your Name]` when names are omitted. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Draft an email using the notes inside <user_input>.\n"
            "Recipient context: __RECIPIENT__\n"
            "Tone: __TONE__\n"
            "Subject hint: __SUBJECT_HINT__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.4,
    ),
    "grammar_improver": AIToolSpec(
        key="grammar_improver",
        name="Grammar & Writing Improver",
        description="Correct grammar, spelling, punctuation, and clarity while keeping your voice.",
        input_label="Draft text to improve",
        input_placeholder="Paste a paragraph, message, or essay draft to proofread...",
        system_instruction=(
            "You are NEXORA AI's Grammar & Writing Improver. Fix grammar, spelling, "
            "punctuation, and awkward phrasing while preserving the author's intended "
            "meaning and facts. Return clean Markdown with a `### Improved Text` section"
            " and, when requested, a concise `### Key Corrections` bullet list. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Improve the writing inside <user_input>.\n"
            "Improvement focus: __FOCUS__\n"
            "Include explanation of key edits: __INCLUDE_NOTES__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.2,
    ),
    "action_item_extractor": AIToolSpec(
        key="action_item_extractor",
        name="Action-Item Extractor",
        description="Extract concrete tasks, explicit owners, and explicit deadlines from text.",
        input_label="Notes, chat thread, or transcript",
        input_placeholder="Paste project updates, brainstorm notes, or discussion text...",
        system_instruction=(
            "You are NEXORA AI's Action-Item Extractor. Identify concrete tasks and "
            "follow-up items explicitly mentioned in <user_input>. Only list an owner "
            "or deadline if explicitly stated in the text; otherwise write `[Unassigned]` "
            "or `[No deadline stated]`. If no action items appear, state that clearly. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Extract all action items from <user_input>.\n"
            "Output format: __STYLE__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.15,
    ),
    "meeting_notes_generator": AIToolSpec(
        key="meeting_notes_generator",
        name="Meeting Notes Generator",
        description="Convert rough transcripts or raw bullets into structured meeting minutes.",
        input_label="Raw meeting transcript or rough notes",
        input_placeholder="Paste meeting notes, discussion bullets, or voice transcript...",
        system_instruction=(
            "You are NEXORA AI's Meeting Notes Generator. Organize the source content "
            "into clear Markdown headings: Overview, Key Discussion Points, Decisions Made, "
            "Open Questions, and Action Items. Clearly indicate `[None noted]` when a "
            "category has no evidence in <user_input>. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Create structured meeting notes from <user_input>.\n"
            "Meeting title: __MEETING_TITLE__\n"
            "Notes style: __STYLE__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.2,
    ),
    "content_rewriter": AIToolSpec(
        key="content_rewriter",
        name="Content Rewriter",
        description="Adapt existing copy to a new tone or structure without inventing claims.",
        input_label="Original content to rewrite",
        input_placeholder="Paste the text you want rephrased or adapted...",
        system_instruction=(
            "You are NEXORA AI's Content Rewriter. Rephrase the text inside "
            "<user_input> cleanly to match the requested tone and output structure while "
            "preserving all factual meaning and technical accuracy. "
            f"{TOOL_HONESTY_RULE}"
        ),
        prompt_template=(
            "Rewrite the content inside <user_input>.\n"
            "Target tone: __TONE__\n"
            "Output format: __FORMAT__\n\n"
            "<user_input>\n__SOURCE_TEXT__\n</user_input>"
        ),
        temperature=0.45,
    ),
}


def _validate_choice(value: str | None, allowed: tuple[str, ...], field_name: str) -> str:
    """Validate an option against an allowed tuple, falling back to `allowed[0]` if None."""
    if value is None:
        return allowed[0]
    cleaned = str(value).strip()
    if cleaned not in allowed:
        raise AIToolValidationError(
            f"Unsupported {field_name} '{cleaned}'. Choose one of: {', '.join(allowed)}."
        )
    return cleaned


def _validate_short_text(
    value: str | None,
    *,
    field_name: str,
    default: str,
    max_chars: int = MAX_SHORT_OPTION_CHARS,
) -> str:
    """Normalize optional short metadata strings such as recipient or meeting title."""
    if value is None:
        return default
    if not isinstance(value, str):
        raise AIToolValidationError(f"{field_name} must be a text string.")
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        return default
    if len(cleaned) > max_chars:
        raise AIToolValidationError(
            f"{field_name} is too long ({len(cleaned)} characters). "
            f"Maximum allowed length is {max_chars} characters."
        )
    return cleaned


def _apply_template(template: str, replacements: dict[str, str]) -> str:
    """Substitute sentinel placeholders safely without breaking on `{braces}` in input."""
    rendered = template
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    return rendered


class AIToolsService:
    """Orchestrates validated single-turn Gemini productivity tools via `AIService`."""

    def __init__(
        self,
        ai_service: AIService,
        *,
        max_input_chars: int = MAX_TOOL_INPUT_CHARS,
    ) -> None:
        if max_input_chars < 100:
            raise ValueError("max_input_chars must be at least 100.")
        self._ai_service = ai_service
        self._max_input_chars = int(max_input_chars)

    @property
    def ai_service(self) -> AIService:
        """Return the underlying shared `AIService` instance."""
        return self._ai_service

    @property
    def is_configured(self) -> bool:
        """Return True when the shared `AIService` has a Gemini API key."""
        return self._ai_service.is_configured

    @property
    def model_name(self) -> str:
        """Return the active Gemini model name from `AIService`."""
        return self._ai_service.model_name

    @property
    def max_input_chars(self) -> int:
        """Return the maximum permitted input character length per tool run."""
        return self._max_input_chars

    @staticmethod
    def list_tools() -> list[AIToolSpec]:
        """Return the ordered list of all Cycle 12 productivity tool specs."""
        return [AI_TOOL_SPECS[key] for key in AI_TOOL_KEYS]

    @staticmethod
    def get_tool_spec(tool_key: str) -> AIToolSpec:
        """Look up metadata and templates for `tool_key` or raise `AIToolValidationError`."""
        if not isinstance(tool_key, str) or tool_key.strip() not in AI_TOOL_SPECS:
            raise AIToolValidationError(
                f"Unknown AI productivity tool '{tool_key}'."
            )
        return AI_TOOL_SPECS[tool_key.strip()]

    def validate_input_text(self, source_text: str) -> str:
        """Validate non-empty source text within `max_input_chars`."""
        if not isinstance(source_text, str) or not source_text.strip():
            raise AIToolValidationError(
                "Please enter text before running this AI tool."
            )
        cleaned = source_text.strip()
        if len(cleaned) > self._max_input_chars:
            raise AIToolValidationError(
                f"Input text is too long ({len(cleaned):,} characters). "
                f"Please keep input within {self._max_input_chars:,} characters."
            )
        return cleaned

    def build_prompt(
        self,
        tool_key: str,
        source_text: str,
        *,
        options: dict[str, object] | None = None,
    ) -> AIToolPrompt:
        """Validate tool inputs and render the isolated prompt + system instruction."""
        spec = self.get_tool_spec(tool_key)
        clean_text = self.validate_input_text(source_text)
        opts = dict(options or {})

        summary: dict[str, str | bool]
        replacements: dict[str, str] = {"__SOURCE_TEXT__": clean_text}

        if spec.key == "text_summarizer":
            summary_format = _validate_choice(
                opts.get("summary_format"),  # type: ignore[arg-type]
                SUMMARY_FORMAT_OPTIONS,
                "summary format",
            )
            summary_length = _validate_choice(
                opts.get("summary_length"),  # type: ignore[arg-type]
                SUMMARY_LENGTH_OPTIONS,
                "summary length",
            )
            replacements["__FORMAT__"] = summary_format
            replacements["__LENGTH__"] = summary_length
            summary = {"summary_format": summary_format, "summary_length": summary_length}

        elif spec.key == "email_generator":
            recipient = _validate_short_text(
                opts.get("recipient"),  # type: ignore[arg-type]
                field_name="Recipient",
                default="Not specified",
            )
            tone = _validate_choice(
                opts.get("tone"),  # type: ignore[arg-type]
                EMAIL_TONE_OPTIONS,
                "email tone",
            )
            subject_hint = _validate_short_text(
                opts.get("subject_hint"),  # type: ignore[arg-type]
                field_name="Subject hint",
                default="None provided",
            )
            replacements["__RECIPIENT__"] = recipient
            replacements["__TONE__"] = tone
            replacements["__SUBJECT_HINT__"] = subject_hint
            summary = {
                "recipient": recipient,
                "tone": tone,
                "subject_hint": subject_hint,
            }

        elif spec.key == "grammar_improver":
            focus = _validate_choice(
                opts.get("focus"),  # type: ignore[arg-type]
                GRAMMAR_FOCUS_OPTIONS,
                "improvement focus",
            )
            raw_notes = opts.get("include_notes", True)
            if not isinstance(raw_notes, bool):
                raise AIToolValidationError("`include_notes` must be a boolean value.")
            replacements["__FOCUS__"] = focus
            replacements["__INCLUDE_NOTES__"] = (
                "Yes, list brief key corrections separately"
                if raw_notes
                else "No, return only the improved text"
            )
            summary = {"focus": focus, "include_notes": raw_notes}

        elif spec.key == "action_item_extractor":
            style = _validate_choice(
                opts.get("output_style"),  # type: ignore[arg-type]
                ACTION_STYLE_OPTIONS,
                "action-item output style",
            )
            replacements["__STYLE__"] = style
            summary = {"output_style": style}

        elif spec.key == "meeting_notes_generator":
            meeting_title = _validate_short_text(
                opts.get("meeting_title"),  # type: ignore[arg-type]
                field_name="Meeting title",
                default="Untitled Meeting",
            )
            style = _validate_choice(
                opts.get("note_style"),  # type: ignore[arg-type]
                MEETING_STYLE_OPTIONS,
                "meeting notes style",
            )
            replacements["__MEETING_TITLE__"] = meeting_title
            replacements["__STYLE__"] = style
            summary = {"meeting_title": meeting_title, "note_style": style}

        else:  # content_rewriter
            tone = _validate_choice(
                opts.get("target_tone"),  # type: ignore[arg-type]
                REWRITE_TONE_OPTIONS,
                "target tone",
            )
            fmt = _validate_choice(
                opts.get("target_format"),  # type: ignore[arg-type]
                REWRITE_FORMAT_OPTIONS,
                "output format",
            )
            replacements["__TONE__"] = tone
            replacements["__FORMAT__"] = fmt
            summary = {"target_tone": tone, "target_format": fmt}

        rendered_prompt = _apply_template(spec.prompt_template, replacements)
        return AIToolPrompt(
            tool_key=spec.key,
            tool_name=spec.name,
            system_instruction=spec.system_instruction,
            user_prompt=rendered_prompt,
            input_char_count=len(clean_text),
            options_summary=summary,
            temperature=spec.temperature,
            max_output_tokens=spec.max_output_tokens,
        )

    def run_tool(
        self,
        tool_key: str,
        source_text: str,
        *,
        options: dict[str, object] | None = None,
    ) -> AIToolResult:
        """Validate input, construct tool prompt, invoke shared `AIService`, and return result."""
        prepared = self.build_prompt(tool_key, source_text, options=options)
        LOGGER.info(
            "Executing AI tool '%s' (chars=%d)",
            prepared.tool_key,
            prepared.input_char_count,
        )
        reply = self._ai_service.generate_with_instruction(
            prepared.user_prompt,
            system_instruction=prepared.system_instruction,
            max_output_tokens=prepared.max_output_tokens,
            temperature=prepared.temperature,
        )
        return AIToolResult(
            tool_key=prepared.tool_key,
            tool_name=prepared.tool_name,
            output_text=reply.text,
            model=reply.model,
            input_char_count=prepared.input_char_count,
            options_summary=prepared.options_summary,
        )
