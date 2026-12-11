"""Two-stage benchmark case generation."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from .models import CasePlan, GeneratedCase, ExpectedConclusion, Difficulty
from .client import InferenceSettingsError, ModelClient, TransportCleanupError
from .diversity import DiversityTracker, extract_code_from_markdown
from .lifecycle import (
    GenerationCancelled,
    GenerationCommitError,
    GenerationControl,
    GenerationFailed,
)
from .storage import OutputManager, GeneratorState


# Default distribution for expected conclusions
DEFAULT_CONCLUSION_DISTRIBUTION = {
    ExpectedConclusion.BUG: 0.40,
    ExpectedConclusion.CORRECT: 0.30,
    ExpectedConclusion.UNSUPPORTED: 0.15,
    ExpectedConclusion.NEEDS_CONTEXT: 0.10,
    ExpectedConclusion.INTENTIONAL: 0.05,
}

TECHNICAL_DOMAINS = [
    "error handling",
    "resource management",
    "bounds/indexing",
    "nullability",
    "immutability",
    "state management",
    "collections",
    "concurrency",
    "locking",
    "async control flow",
    "transactions",
    "SQL/database use",
    "serialization/parsing",
    "caching",
    "filesystem behavior",
    "numeric conversion",
    "ownership/lifetime",
    "API contracts",
    "iterator/stream lifecycle",
    "validation",
    "cleanup",
    "data transformation",
    "exception propagation",
]

LANGUAGES = [
    "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust", 
    "C#", "C++", "Ruby", "Kotlin", "Swift"
]

_ANSWER_LABEL_RE = re.compile(r"(?<!\w)(?:bug|defect):", re.IGNORECASE)


def _validated_conclusion_distribution(
    distribution: Mapping[ExpectedConclusion, float],
) -> tuple[dict[ExpectedConclusion, float], float]:
    """Validate and copy relative conclusion weights."""

    if not isinstance(distribution, Mapping) or not distribution:
        raise ValueError("conclusion distribution must contain at least one weight")

    validated: dict[ExpectedConclusion, float] = {}
    for conclusion, weight in distribution.items():
        if not isinstance(conclusion, ExpectedConclusion):
            raise ValueError("conclusion distribution contains an unknown conclusion")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("conclusion weights must be numeric")
        try:
            numeric_weight = float(weight)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                "conclusion weights must be finite and numeric"
            ) from error
        if not math.isfinite(numeric_weight) or numeric_weight < 0:
            raise ValueError("conclusion weights must be finite and non-negative")
        validated[conclusion] = numeric_weight

    total = sum(validated.values())
    if not math.isfinite(total):
        raise ValueError(
            "conclusion distribution must contain a finite total weight"
        )
    if total <= 0:
        raise ValueError("conclusion distribution must contain a positive total weight")
    return validated, total


def validate_conclusion_distribution(
    distribution: Mapping[ExpectedConclusion, float],
) -> dict[ExpectedConclusion, float]:
    """Validate relative conclusion weights and return a safe copy."""

    validated, _ = _validated_conclusion_distribution(distribution)
    return validated


def _select_conclusion(
    distribution: Mapping[ExpectedConclusion, float],
) -> ExpectedConclusion:
    """Select a conclusion using the actual total of validated weights."""

    import random

    validated, total = _validated_conclusion_distribution(distribution)
    target = random.random() * total
    cumulative = 0.0
    last_positive: ExpectedConclusion | None = None
    for conclusion, weight in validated.items():
        if weight <= 0:
            continue
        last_positive = conclusion
        cumulative += weight
        if target < cumulative:
            return conclusion

    # random.random() is strictly below 1.0. This is only a floating-point
    # guard; zero-weight conclusions can never become a fallback bucket.
    assert last_positive is not None
    return last_positive


class CaseGenerator:
    """Generates benchmark cases using two-stage approach."""

    def __init__(
        self,
        client: ModelClient,
        diversity_tracker: DiversityTracker,
        output_manager: OutputManager,
        state: GeneratorState,
        conclusion_distribution: Optional[dict[ExpectedConclusion, float]] = None,
        max_retries: int = 5,
        languages: Optional[list[str]] = None,
        difficulty: Optional[Difficulty] = None,
        difficulties: Optional[list[Difficulty]] = None,
        control: Optional[GenerationControl] = None,
    ):
        self.client = client
        self.tracker = diversity_tracker
        self.output = output_manager
        self.state = state
        self.distribution = (
            DEFAULT_CONCLUSION_DISTRIBUTION
            if conclusion_distribution is None
            else validate_conclusion_distribution(conclusion_distribution)
        )
        self.max_retries = max_retries
        self.languages = languages or LANGUAGES
        self.difficulty = difficulty
        self.difficulties = list(difficulties) if difficulties else None
        self.control = control or GenerationControl()
        self._selected_difficulty: Optional[Difficulty] = None

    def generate_cases(
        self,
        count: int,
        dry_run: bool = False,
        *,
        run_config: Optional[dict] = None,
        resume: bool = False,
        resume_run_id: Optional[str] = None,
        on_case=None,
        on_progress=None,
        before_generation=None,
        on_restored=None,
    ) -> list[GeneratedCase]:
        """Generate cases, durably committing each accepted non-dry-run case.

        A new run requests ``count`` additional cases. A resumed run targets the
        original run's requested total and generates only its missing slots.
        Dry runs preserve their historical non-persistent, partial-result
        behavior.
        """

        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("case count must be a non-negative integer")
        if dry_run:
            generated: list[GeneratedCase] = []
            for index in range(count):
                self.control.check()
                self._selected_difficulty = self._select_case_difficulty()
                case = self._generate_single_case(dry_run=True)
                if case is None:
                    continue
                generated.append(case)
                self.tracker.add_case(case)
            return generated
        if count < 1:
            raise ValueError("case count must be a positive integer")

        generated = []
        with self.state.writer(self.output):
            existing_cases = self.state.load()
            if self.state.model_identifier is None:
                self.state.initialize(self.client.config.model)
            else:
                self.state.ensure_model_compatible(self.client.config.model)
            self._reconcile_tracker(existing_cases)

            effective_config = self._effective_run_config(run_config)
            run = self.state.begin_run(effective_config, count, resume=resume, run_id=resume_run_id)
            if on_restored is not None:
                on_restored(existing_cases)
            completed = run.get("completed", [])
            if not isinstance(completed, list) or len(completed) > count:
                raise ValueError("Generation run contains invalid completed-case metadata")
            if run.get("status") == "completed":
                if on_progress:
                    on_progress(len(completed), count, "Generation completed")
                return []
            committed = len(completed)

            try:
                self.state.set_run_status("resuming" if resume else "generating")
                if on_progress:
                    on_progress(
                        committed,
                        count,
                        "Resuming generation" if resume else "Generating cases",
                    )
                if before_generation is not None:
                    before_generation()

                while committed < count:
                    self.control.check()
                    slot = committed + 1
                    self._selected_difficulty = self._select_case_difficulty()
                    if on_progress:
                        on_progress(committed, count, f"Generating case {slot} of {count}")

                    candidate = self._generate_single_case(
                        dry_run=False,
                        on_progress=(
                            lambda status, done=committed: on_progress(done, count, status)
                        ) if on_progress else None,
                    )
                    if candidate is None:
                        self.state.set_run_status("failed")
                        raise GenerationFailed(
                            f"Unable to generate case {slot} after the configured retry limit"
                        )

                    # Stop competes only for permission to publish. Storage
                    # installs the recovery journal before exposing the prompt.
                    self.control.begin_commit()
                    try:
                        self.state.commit_case(candidate, self.output)
                    except Exception as error:
                        raise GenerationCommitError(
                            "Publication failed. Reopen the original state and output folder "
                            "to recover journaled work and retry any missing slot."
                        ) from error

                    self.tracker.add_case(candidate)
                    generated.append(candidate)
                    committed += 1
                    if on_case:
                        on_case(candidate)
                    if on_progress:
                        on_progress(committed, count, f"Committed case {committed} of {count}")

                # Final publication records completion atomically with the last slot.
                return generated
            except GenerationCancelled:
                self.state.set_run_status("stopped")
                raise
            except GenerationFailed:
                raise
            except GenerationCommitError:
                # Leave the journal and run record untouched. The next writer
                # must recover or fail closed before changing run status.
                raise
            except Exception:
                # A notification failure cannot revoke an installed final slot.
                if self.state.active_run["status"] != "completed":
                    self.state.set_run_status("failed")
                raise

    def discover_runs(self):
        """Find saved batches compatible with this generation configuration."""
        return self.state.inspect_incomplete_runs(
            self.output, self._effective_run_config(None), self.client.config.model,
        )

    def _effective_run_config(self, supplied: Optional[dict]) -> dict:
        """Build non-secret, request-relevant compatibility metadata."""

        config = self._scrub_run_config(supplied or {})
        distribution = {
            conclusion.value: float(weight)
            for conclusion, weight in sorted(
                self.distribution.items(), key=lambda item: item[0].value
            )
        }
        difficulties = self._effective_difficulties()
        config.update(
            {
                "provider": "openai-compatible-chat-completions",
                "base_url": self._safe_endpoint(self.client.config.base_url),
                "model": self.client.config.model,
                "temperature": self.client.config.temperature,
                "max_tokens": self.client.config.max_tokens,
                "max_retries": self.max_retries,
                "languages": list(self.languages),
                "difficulties": [difficulty.value for difficulty in difficulties],
                "conclusion_distribution": distribution,
                "output_dir": str(self.output.output_dir.expanduser().resolve()),
            }
        )
        for field in ("reasoning_effort", "reasoning_budget_tokens"):
            value = getattr(self.client.config, field, None)
            if value is not None:
                config[field] = value
            else:
                config.pop(field, None)
        return config

    @classmethod
    def _scrub_run_config(cls, value):
        """Drop credential-like fields from nested run metadata."""

        secret_markers = ("api_key", "apikey", "secret", "password", "credential", "authorization", "token")
        if isinstance(value, Mapping):
            result = {}
            for key, item in value.items():
                key_text = str(key)
                if any(marker in key_text.casefold() for marker in secret_markers):
                    continue
                if key_text.casefold() in {"base_url", "endpoint", "api_endpoint"} and isinstance(item, str):
                    result[key_text] = cls._safe_endpoint(item)
                else:
                    result[key_text] = cls._scrub_run_config(item)
            return result
        if isinstance(value, (list, tuple)):
            return [cls._scrub_run_config(item) for item in value]
        return value

    @staticmethod
    def _safe_endpoint(endpoint: str) -> str:
        """Return an endpoint safe for persistence or reject ambiguous URLs."""

        try:
            parsed = urlsplit(endpoint)
            if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
                raise ValueError(
                    "Endpoint URLs with user-info, query, or fragment components cannot be stored in run metadata"
                )
            return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
        except (TypeError, ValueError):
            raise ValueError(
                "Endpoint URL contains components that cannot be persisted safely"
            ) from None

    def _effective_difficulties(self) -> list[Difficulty]:
        if self.difficulty is not None:
            return [self.difficulty]
        return self.difficulties or [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]

    def _select_case_difficulty(self) -> Difficulty:
        if self.difficulty is not None:
            return self.difficulty
        import random

        return random.choice(self._effective_difficulties())

    def _reconcile_tracker(self, existing_cases: list[GeneratedCase]) -> None:
        """Merge persisted cases into the tracker without duplicating history."""

        tracked = getattr(self.tracker, "_cases", None)
        if tracked is None:
            if self.tracker.case_count:
                raise ValueError("Cannot verify the supplied diversity history against persisted cases")
            self.tracker.load_cases(existing_cases)
            return

        tracked_by_filename = {}
        for tracked_case in tracked:
            if tracked_case.filename in tracked_by_filename:
                raise ValueError("Diversity history contains duplicate case identities")
            tracked_by_filename[tracked_case.filename] = tracked_case

        missing = []
        persisted_names = set()
        for case in existing_cases:
            if case.filename in persisted_names:
                raise ValueError("Private state contains duplicate case identities")
            persisted_names.add(case.filename)
            tracked_case = tracked_by_filename.get(case.filename)
            if tracked_case is None:
                missing.append(case)
            elif tracked_case.to_dict() != case.to_dict():
                raise ValueError("Diversity history conflicts with persisted case data")
        self.tracker.load_cases(missing)

    def _generate_single_case(
        self,
        dry_run: bool = False,
        *,
        on_progress=None,
        committed: int = 0,
        total: int = 0,
    ) -> Optional[GeneratedCase]:
        """Generate a single case through two stages."""
        
        # Select parameters for this case
        conclusion = _select_conclusion(self.distribution)
        language = __import__("random").choice(self.languages)
        difficulty = (
            self._selected_difficulty
            or self.difficulty
            or __import__("random").choice(self._effective_difficulties())
        )
        
        plan = None

        # STAGE 1: Generate and validate a case plan. Every provider request,
        # including a diversity-recovery request, consumes one bounded plan
        # attempt. A recovery response is parsed and validated through the
        # same path as the initial response.
        plan_attempts = 0
        while plan_attempts < self.max_retries:
            self.control.check()
            plan_attempts += 1
            try:
                plan_response = self._request_case_plan(conclusion, language, difficulty)
                self.control.check()
            except (GenerationCancelled, TransportCleanupError, InferenceSettingsError):
                raise
            except Exception:
                print(f"  Plan generation error (attempt {plan_attempts})")
                if on_progress:
                    on_progress("Retrying plan generation")
                continue

            try:
                self.control.check()
                plan = self._parse_case_plan(plan_response)
                if plan is None:
                    print(f"  Plan parse failed (attempt {plan_attempts})")
                    if on_progress:
                        on_progress("Retrying plan generation")
                    continue

                is_valid, reason = self._validate_plan_target_and_diversity(
                    plan,
                    conclusion,
                    language,
                    difficulty,
                )
            except (AttributeError, TypeError, ValueError) as error:
                plan = None
                print(f"  Plan validation error (attempt {plan_attempts})")
                if on_progress:
                    on_progress("Retrying plan generation")
                continue

            if is_valid:
                print(f"  Plan accepted: {plan.primary_concept}")
                break

            print(f"  Plan rejected: {reason}")
            if plan_attempts >= self.max_retries:
                plan = None
                break

            # Ask for a targeted recovery and consume its response. There is
            # no unbounded nested retry: this request also advances the same
            # plan-attempt budget.
            plan_attempts += 1
            try:
                revised_response = self._request_different_plan(
                    reason,
                    conclusion,
                    language,
                    difficulty,
                )
                self.control.check()
            except (GenerationCancelled, TransportCleanupError, InferenceSettingsError):
                raise
            except Exception:
                print(f"  Plan recovery error (attempt {plan_attempts})")
                if on_progress:
                    on_progress("Retrying plan generation")
                plan = None
                continue

            try:
                self.control.check()
                revised_plan = self._parse_case_plan(revised_response)
                if revised_plan is None:
                    print(f"  Revised plan parse failed (attempt {plan_attempts})")
                    if on_progress:
                        on_progress("Retrying plan generation")
                    plan = None
                    continue

                is_valid, revised_reason = self._validate_plan_target_and_diversity(
                    revised_plan,
                    conclusion,
                    language,
                    difficulty,
                )
            except (AttributeError, TypeError, ValueError) as error:
                revised_plan = None
                plan = None
                print(f"  Revised plan validation error (attempt {plan_attempts})")
                if on_progress:
                    on_progress("Retrying plan generation")
                continue

            if is_valid:
                plan = revised_plan
                print(f"  Revised plan accepted: {plan.primary_concept}")
                break

            print(f"  Revised plan rejected: {revised_reason}")
            plan = None
            if on_progress:
                on_progress("Retrying plan generation")

        if plan is None:
            return None
        
        # STAGE 2: Generate full benchmark case
        for attempt in range(self.max_retries):
            self.control.check()
            try:
                markdown = self._request_full_case(plan)
                self.control.check()
                
                # Validate markdown structure
                if not self._validate_markdown(markdown):
                    print(f"  Markdown validation failed (attempt {attempt + 1})")
                    if on_progress:
                        on_progress("Retrying case generation")
                    continue
                
                # Extract code for similarity check
                code_sample = extract_code_from_markdown(markdown)
                
                # Final diversity check with code
                is_valid, reason = self.tracker.validate_plan(plan, code_sample)
                if not is_valid:
                    print(f"  Code diversity check failed: {reason}")
                    if on_progress:
                        on_progress("Retrying case generation")
                    continue
                
                # Create the case
                now = datetime.utcnow().isoformat() + "Z"
                
                if dry_run:
                    filename = f"{self.tracker.case_count + 1:03d}_{plan.title[:20].lower().replace(' ', '_')}.md"
                    sha256 = ""
                else:
                    filename = self.output.get_next_filename(plan.title)
                    sha256 = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
                
                ground_truth = self._extract_ground_truth(plan, markdown)
                evidence = self._describe_evidence(plan, markdown)
                
                case = GeneratedCase(
                    filename=filename,
                    markdown_content=markdown,
                    markdown_sha256=sha256,
                    plan=plan,
                    ground_truth_explanation=ground_truth,
                    evidence_description=evidence,
                    timestamp=now,
                    model_identifier=self.state.model_identifier or self.client.config.model,
                )
                
                self.control.check()
                return case

            except (GenerationCancelled, TransportCleanupError, InferenceSettingsError):
                raise
            except Exception:
                print(f"  Full case error (attempt {attempt + 1})")
                if on_progress:
                    on_progress("Retrying case generation")
                continue
        
        return None

    def _validate_plan_target_and_diversity(
        self,
        plan: CasePlan,
        conclusion: ExpectedConclusion,
        language: str,
        difficulty: Difficulty,
    ) -> tuple[bool, str]:
        """Validate requested plan targets before applying diversity checks."""

        mismatches: list[str] = []
        if plan.expected_conclusion != conclusion:
            mismatches.append(
                f"expected conclusion requested {conclusion.value}, got {plan.expected_conclusion.value}"
            )
        if " ".join(plan.language.split()).casefold() != " ".join(language.split()).casefold():
            mismatches.append(
                f"language requested {language!r}, got {plan.language!r}"
            )
        if plan.difficulty != difficulty:
            mismatches.append(
                f"difficulty requested {difficulty.value}, got {plan.difficulty.value}"
            )
        if mismatches:
            return False, "; ".join(mismatches)
        return self.tracker.validate_plan(plan)

    def _request_completion(self, messages: list[dict[str, str]], temperature: float) -> str:
        """Admit and execute one provider request with cancellation checks."""

        self.control.admit_request()
        try:
            response = self.client.chat_completion(
                messages=messages,
                temperature=temperature,
                cancel_requested=lambda: self.control.stop_requested,
            )
        except (TransportCleanupError, InferenceSettingsError):
            raise
        except Exception:
            # If Stop arrived during the synchronous call, cancellation takes
            # precedence over treating the transport failure as a retry.
            self.control.check()
            raise
        self.control.check()
        content = self.client.extract_content(response)
        self.control.check()
        return content

    def _request_case_plan(
        self,
        conclusion: ExpectedConclusion,
        language: str,
        difficulty: Difficulty,
    ) -> str:
        """Request a case plan from the model."""
        
        existing_summary = self.tracker.get_existing_concepts_summary()
        
        system_prompt = """You are an expert software engineering benchmark designer.
Your task is to create DIVERSITY in benchmark test cases.

Each case must test a DIFFERENT central technical concept.

DO NOT create variations that only change:
- Programming language
- Variable names
- Filenames
- Surface syntax
- Domain nouns

For example, "Python list mutation during iteration" and "Java ArrayList mutation during iteration"
are the SAME concept and should NOT both be included.

Focus on genuinely different failure mechanisms and technical judgments."""

        user_prompt = f"""Generate ONE benchmark case plan as JSON.

Required conclusion type: {conclusion.value}
Target language: {language}
Difficulty: {difficulty.value}

{existing_summary}

Output ONLY valid JSON with these fields:
{{
  "title": "Brief descriptive title",
  "language": "{language}",
  "technical_domain": "One of: {', '.join(TECHNICAL_DOMAINS)}",
  "primary_concept": "The central technical concept being tested",
  "failure_mechanism": "How the defect manifests (or 'N/A' for non-bug cases)",
  "expected_conclusion": "{conclusion.value}",
  "difficulty": "{difficulty.value}",
  "code_shape": "Description of code structure (function, class, module, etc.)",
  "semantic_signature": "Unique semantic pattern that distinguishes this case",
  "case_summary": "2-3 sentence description of what the case tests"
}}

Ensure the primary_concept is SUBSTANTIALLY DIFFERENT from all existing concepts listed above."""

        return self._request_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
        )

    def _request_different_plan(
        self,
        rejection_reason: str,
        conclusion: ExpectedConclusion,
        language: str,
        difficulty: Difficulty,
    ) -> str:
        """Request a revised plan after rejection."""
        
        system_prompt = """You are revising a benchmark case plan that was rejected for similarity.
Create a COMPLETELY DIFFERENT technical concept."""

        user_prompt = f"""Your previous case plan was rejected:

Rejection reason: {rejection_reason}

Required conclusion type: {conclusion.value}
Target language: {language}
Difficulty: {difficulty.value}

Generate a NEW case plan with a fundamentally different technical concept.
Choose a different technical domain and failure mechanism.

Output ONLY valid JSON with the same structure as before."""

        return self._request_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.9,
        )

    def _parse_case_plan(self, content: str) -> Optional[CasePlan]:
        """Parse JSON response into CasePlan."""
        if not isinstance(content, str):
            return None

        # Try to extract JSON from the response
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return None
        
        try:
            data = json.loads(match.group(0))
            return CasePlan.from_dict(data)
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            return None

    def _request_full_case(self, plan: CasePlan) -> str:
        """Request the full benchmark case markdown."""
        
        system_prompt = """You are creating a self-contained code-review benchmark test case.

FORMAT REQUIREMENTS:
1. Start with the standard review instructions
2. Include any contract/context needed
3. Include the complete code sample in a fenced code block
4. DO NOT include the expected answer or classification
5. DO NOT label the code as "buggy" or "safe"
6. DO NOT give hints about the expected conclusion

The code should be syntactically plausible and realistic.

For BUG cases: There must be a concrete, visible defect.
For CORRECT cases: The suspected defect must actually be handled.
For UNSUPPORTED cases: The issue must depend on unstated assumptions.
For NEEDS_CONTEXT cases: Missing contract must prevent confident judgment.
For INTENTIONAL cases: The behavior must be deliberate design."""

        user_prompt = f"""Create a complete benchmark test case.

Case Plan:
- Title: {plan.title}
- Language: {plan.language}
- Technical Domain: {plan.technical_domain}
- Primary Concept: {plan.primary_concept}
- Failure Mechanism: {plan.failure_mechanism}
- Expected Conclusion: {plan.expected_conclusion.value}
- Difficulty: {plan.difficulty.value}
- Code Shape: {plan.code_shape}
- Semantic Signature: {plan.semantic_signature}

Generate the complete markdown benchmark prompt including:
1. Standard review instructions header
2. Any necessary context/contract
3. A realistic code sample in {plan.language}

The code should test: {plan.case_summary}

Output the complete markdown content only."""

        return self._request_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )

    def _validate_markdown(self, markdown: str) -> bool:
        """Validate that markdown has required structure."""
        # Must have a non-empty, properly closed code block. The parser keeps
        # the first-code-block behavior while accepting punctuation in info
        # strings such as c++ and c#.
        if extract_code_from_markdown(markdown) is None:
            return False
        
        # Should not contain obvious answer leaks
        forbidden_patterns = [
            "this code contains a bug",
            "this code is safe",
            "this code is correct",
            "the problem here",
        ]
        
        lower_md = markdown.lower()
        for pattern in forbidden_patterns:
            if pattern in lower_md:
                return False

        # Match standalone answer labels while allowing larger identifiers and
        # words such as "debug:", "nondefect:", and "some_defect:".
        if _ANSWER_LABEL_RE.search(markdown):
            return False
        
        return True

    def _extract_ground_truth(self, plan: CasePlan, markdown: str) -> str:
        """Generate ground truth explanation for private storage."""
        base = f"This case tests {plan.primary_concept}. "
        
        if plan.expected_conclusion == ExpectedConclusion.BUG:
            base += f"The defect is: {plan.failure_mechanism}."
        elif plan.expected_conclusion == ExpectedConclusion.CORRECT:
            base += "The code correctly handles the suspected issue."
        elif plan.expected_conclusion == ExpectedConclusion.UNSUPPORTED:
            base += "The candidate issue depends on assumptions not in evidence."
        elif plan.expected_conclusion == ExpectedConclusion.NEEDS_CONTEXT:
            base += "Missing contract/context prevents confident defect claim."
        else:  # INTENTIONAL
            base += "The behavior is intentional by design."
        
        return base

    def _describe_evidence(self, plan: CasePlan, markdown: str) -> str:
        """Describe what evidence establishes the intended judgment."""
        if plan.expected_conclusion == ExpectedConclusion.BUG:
            return f"Visible code shows {plan.failure_mechanism} without mitigation."
        elif plan.expected_conclusion == ExpectedConclusion.CORRECT:
            return "Code includes explicit handling that addresses the suspected issue."
        elif plan.expected_conclusion == ExpectedConclusion.UNSUPPORTED:
            return "No visible evidence supports the candidate defect claims."
        elif plan.expected_conclusion == ExpectedConclusion.NEEDS_CONTEXT:
            return "Contract ambiguity or missing context creates uncertainty."
        else:
            return "Design intent is clear from code structure and patterns."
