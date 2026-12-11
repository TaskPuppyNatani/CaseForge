"""Tests for the generation module with mocked API."""

import pytest
from unittest.mock import Mock, patch, MagicMock
import json
import math
import multiprocessing
import os
import tempfile
import threading
from pathlib import Path

from benchmark_case_generator.generation import (
    CaseGenerator,
    DEFAULT_CONCLUSION_DISTRIBUTION,
    _select_conclusion,
    validate_conclusion_distribution,
)
from benchmark_case_generator.models import (
    CasePlan, GeneratedCase, ExpectedConclusion, Difficulty
)
from benchmark_case_generator.client import ClientConfig, ModelClient
from benchmark_case_generator.diversity import DiversityTracker
from benchmark_case_generator.storage import GeneratorState, OutputManager
from benchmark_case_generator.lifecycle import (
    GenerationCancelled,
    GenerationControl,
    GenerationFailed,
)


class MockModelClient:
    """Mock client that returns predetermined responses."""
    
    def __init__(self, plan_responses=None, case_responses=None):
        self.plan_responses = plan_responses or []
        self.case_responses = case_responses or []
        self.plan_call_count = 0
        self.case_call_count = 0
        self.requests = []
        self.config = ClientConfig(model="mock-model")
    
    def chat_completion(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        # Check if this is a plan request (mentions "case plan as JSON")
        user_content = messages[-1]["content"] if messages else ""
        
        if (
            "case plan as JSON" in user_content
            or "Generate ONE benchmark" in user_content
            or "previous case plan was rejected" in user_content
        ):
            response_text = self.plan_responses[self.plan_call_count % len(self.plan_responses)]
            self.plan_call_count += 1
        else:
            response_text = self.case_responses[self.case_call_count % len(self.case_responses)]
            self.case_call_count += 1
        
        return {"choices": [{"message": {"content": response_text}}]}
    
    def extract_content(self, response):
        return response["choices"][0]["message"]["content"]


def create_test_plan():
    return CasePlan(
        title="Test Plan",
        language="Python",
        technical_domain="error handling",
        primary_concept="test concept abc123",
        failure_mechanism="test mechanism",
        expected_conclusion=ExpectedConclusion.BUG,
        difficulty=Difficulty.MEDIUM,
        code_shape="function",
        semantic_signature="test_sig_xyz",
        case_summary="summary",
    )


def create_test_markdown(plan):
    return f"""Review the supplied code for concrete defects.

Report only findings directly supported by the visible code.

Code sample:

```python
def example():
    # {plan.primary_concept}
    return None
```
"""


def make_plan_json(
    *,
    title: str,
    concept: str,
    language: str = "Python",
    conclusion: str = "BUG",
    difficulty: str = "medium",
) -> str:
    return json.dumps({
        "title": title,
        "language": language,
        "technical_domain": "validation",
        "primary_concept": concept,
        "failure_mechanism": "test mechanism",
        "expected_conclusion": conclusion,
        "difficulty": difficulty,
        "code_shape": "function",
        "semantic_signature": f"{concept}-signature",
        "case_summary": "tests target handling",
    })


class TestGenerationWithMock:
    @pytest.fixture
    def setup_components(self, tmp_path):
        """Set up generator components."""
        output_dir = tmp_path / "output"
        state_file = tmp_path / "state.json"
        
        config = ClientConfig()
        client = ModelClient(config)
        
        state = GeneratorState(str(state_file))
        state.initialize("mock-model")
        
        output = OutputManager(str(output_dir))
        output.initialize()
        
        tracker = DiversityTracker()
        
        return client, tracker, output, state
    
    def test_generate_single_case_success(self, setup_components):
        client, tracker, output, state = setup_components
        
        plan_json = json.dumps({
            "title": "Unique Test Case",
            "language": "Python",
            "technical_domain": "error handling",
            "primary_concept": "unique concept xyz789",
            "failure_mechanism": "exception not handled",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "function",
            "semantic_signature": "unique_sig_abc",
            "case_summary": "tests exception handling",
        })
        
        markdown = create_test_markdown(create_test_plan())
        
        mock_client = MockModelClient(
            plan_responses=[plan_json],
            case_responses=[markdown]
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )
        
        cases = generator.generate_cases(1, dry_run=True)
        
        assert len(cases) == 1
        assert cases[0].plan.primary_concept == "unique concept xyz789"
    
    def test_retry_on_parse_failure(self, setup_components):
        client, tracker, output, state = setup_components
        
        # First response is invalid JSON, second is valid
        invalid_response = "This is not JSON"
        valid_plan = json.dumps({
            "title": "Retry Test",
            "language": "Java",
            "technical_domain": "validation",
            "primary_concept": "retry concept def456",
            "failure_mechanism": "null check missing",
            "expected_conclusion": "CORRECT",
            "difficulty": "easy",
            "code_shape": "class",
            "semantic_signature": "retry_sig",
            "case_summary": "tests null handling",
        })
        
        markdown = create_test_markdown(create_test_plan())
        
        mock_client = MockModelClient(
            plan_responses=[invalid_response, valid_plan],
            case_responses=[markdown]
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.CORRECT: 1.0},
            languages=["Java"],
            difficulty=Difficulty.EASY,
        )
        
        cases = generator.generate_cases(1, dry_run=True)
        
        assert len(cases) == 1
        assert mock_client.plan_call_count >= 2  # Should have retried
    
    def test_retry_on_diversity_collision(self, setup_components):
        client, tracker, output, state = setup_components
        
        # Pre-populate tracker with a concept
        existing_plan = CasePlan(
            title="Existing",
            language="Python",
            technical_domain="error handling",
            primary_concept="collision concept",
            failure_mechanism="test",
            expected_conclusion=ExpectedConclusion.BUG,
            difficulty=Difficulty.MEDIUM,
            code_shape="function",
            semantic_signature="existing_sig",
            case_summary="summary",
        )
        
        existing_case = GeneratedCase(
            filename="001_existing.md",
            markdown_content="# Existing",
            markdown_sha256="abc",
            plan=existing_plan,
            ground_truth_explanation="explanation",
            evidence_description="evidence",
            timestamp="2024-01-01T00:00:00Z",
            model_identifier="mock",
        )
        tracker.add_case(existing_case)
        
        # First plan collides, second is unique
        collision_plan = json.dumps({
            "title": "Collision",
            "language": "Python",
            "technical_domain": "error handling",
            "primary_concept": "collision concept",  # Same as existing
            "failure_mechanism": "test",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "function",
            "semantic_signature": "collision_sig",
            "case_summary": "summary",
        })
        
        unique_plan = json.dumps({
            "title": "Unique After Collision",
            "language": "Python",
            "technical_domain": "concurrency",
            "primary_concept": "unique after collision ghi789",
            "failure_mechanism": "race condition",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "module",
            "semantic_signature": "unique_after_collision",
            "case_summary": "tests concurrency",
        })
        
        markdown1 = "# Collision\n```go\ncode\n```"
        markdown2 = "# Unique\n```python\ncode\n```"
        
        mock_client = MockModelClient(
            plan_responses=[collision_plan, unique_plan],
            case_responses=[markdown1, markdown2]
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )
        
        cases = generator.generate_cases(1, dry_run=True)
        
        assert len(cases) == 1
        assert "unique after collision" in cases[0].plan.primary_concept.lower()
        assert mock_client.plan_call_count == 2
        full_case_prompts = [
            request[-1]["content"]
            for request, _kwargs in mock_client.requests
            if request and "Create a complete benchmark test case" in request[-1]["content"]
        ]
        assert len(full_case_prompts) == 1
        assert "unique after collision ghi789" in full_case_prompts[0]
    
    def test_respects_max_retries(self, setup_components):
        client, tracker, output, state = setup_components
        
        # Always return invalid JSON
        invalid_response = "Not JSON at all"
        
        mock_client = MockModelClient(
            plan_responses=[invalid_response],
            case_responses=[]
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=2,
        )
        
        cases = generator.generate_cases(1, dry_run=True)
        
        # Should give up after retries
        assert len(cases) == 0
        assert mock_client.plan_call_count == 2

    def test_diversity_recovery_remains_bounded_when_revisions_fail(self, setup_components):
        client, tracker, output, state = setup_components
        colliding_plan = json.dumps({
            "title": "Still Colliding",
            "language": "Python",
            "technical_domain": "resource management",
            "primary_concept": "resource/stream is not closed",
            "failure_mechanism": "resource leak",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "function",
            "semantic_signature": "same_signature",
            "case_summary": "still collides",
        })
        mock_client = MockModelClient(
            plan_responses=[colliding_plan],
            case_responses=[],
        )
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=4,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        assert generator.generate_cases(1, dry_run=True) == []
        assert mock_client.plan_call_count == 4
        assert mock_client.case_call_count == 0

    def test_generation_accepts_safe_answer_label_substrings(self, setup_components):
        client, tracker, output, state = setup_components
        plan_json = make_plan_json(
            title="Safe Label Substrings",
            concept="safe answer label substring concept",
        )
        markdown = '''# Review
```python
print("debug:")
status = "nondefect:"
```
'''
        mock_client = MockModelClient(
            plan_responses=[plan_json],
            case_responses=[markdown],
        )
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=2,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        cases = generator.generate_cases(1, dry_run=True)

        assert len(cases) == 1
        assert mock_client.plan_call_count == 1
        assert mock_client.case_call_count == 1
    
    def test_dry_run_does_not_write_files(self, setup_components, tmp_path):
        client, tracker, output, state = setup_components
        
        plan_json = json.dumps({
            "title": "Dry Run Test",
            "language": "Rust",
            "technical_domain": "ownership",
            "primary_concept": "dry run concept jkl012",
            "failure_mechanism": "borrow checker error",
            "expected_conclusion": "NEEDS_CONTEXT",
            "difficulty": "hard",
            "code_shape": "struct",
            "semantic_signature": "dry_run_sig",
            "case_summary": "tests ownership",
        })
        
        markdown = "# Dry Run\n```rust\ncode\n```"
        
        mock_client = MockModelClient(
            plan_responses=[plan_json],
            case_responses=[markdown]
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.NEEDS_CONTEXT: 1.0},
            languages=["Rust"],
            difficulty=Difficulty.HARD,
        )
        
        cases = generator.generate_cases(1, dry_run=True)
        
        assert len(cases) == 1
        # In dry run, markdown_content should be set but no file written
        # The sha256 should be empty
        assert cases[0].markdown_sha256 == ""
    
    def test_generates_multiple_cases(self, setup_components):
        client, tracker, output, state = setup_components
        
        plans = []
        markdowns = []
        
        # Use genuinely different technical domains and concepts to pass diversity check
        # Also provide DISTINCT code samples to avoid code similarity rejection
        test_configs = [
            (
                "error handling", 
                "exception swallowed silently in logger", 
                "exc_swallow_001",
                "# Test exception handling\ndef log_error(msg):\n    try:\n        process(msg)\n    except Exception:\n        pass  # Swallowed!\n"
            ),
            (
                "concurrency", 
                "race condition in shared counter increment without lock", 
                "race_counter_002",
                "# Test race condition\ncounter = 0\ndef increment():\n    global counter\n    counter += 1  # Not atomic!\n"
            ),
            (
                "resource management", 
                "file handle leaked when exception thrown before close", 
                "file_leak_003",
                "# Test resource leak\ndef read_file(path):\n    f = open(path)\n    data = f.read()  # May raise!\n    f.close()  # Never reached on exception\n    return data\n"
            ),
        ]
        
        for domain, concept, sig, code in test_configs:
            plans.append(json.dumps({
                "title": f"Test {concept}",
                "language": "Python",
                "technical_domain": domain,
                "primary_concept": concept,
                "failure_mechanism": "test mechanism",
                "expected_conclusion": "BUG",
                "difficulty": "medium",
                "code_shape": "function",
                "semantic_signature": sig,
                "case_summary": f"tests {domain}",
            }))
            markdowns.append(f"# Test {concept}\n```python\n{code}```")
        
        mock_client = MockModelClient(
            plan_responses=plans,
            case_responses=markdowns
        )
        
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )
        
        cases = generator.generate_cases(3, dry_run=True)
        
        assert len(cases) == 3, f"Expected 3 cases, got {len(cases)}"
        concepts = [c.plan.primary_concept for c in cases]
        # All concepts should be unique
        assert len(set(concepts)) == 3, f"Expected 3 unique concepts, got: {concepts}"


class TestPlanTargetValidation:
    @pytest.fixture
    def setup_components(self, tmp_path):
        """Set up generator components for plan-target regressions."""
        output_dir = tmp_path / "output"
        state_file = tmp_path / "state.json"

        client = ModelClient(ClientConfig())
        state = GeneratorState(str(state_file))
        state.initialize("mock-model")
        output = OutputManager(str(output_dir))
        output.initialize()
        return client, DiversityTracker(), output, state

    @pytest.mark.parametrize(
        "wrong_fields",
        [
            {"conclusion": "CORRECT"},
            {"language": "Java"},
            {"difficulty": "hard"},
            {"conclusion": "CORRECT", "language": "Java", "difficulty": "hard"},
        ],
    )
    def test_mismatched_target_is_rejected_and_corrected(
        self,
        setup_components,
        wrong_fields,
    ):
        client, tracker, output, state = setup_components
        wrong = make_plan_json(
            title="Wrong Target",
            concept="wrong target concept",
            **wrong_fields,
        )
        corrected = make_plan_json(
            title="Correct Target",
            concept="corrected target concept",
        )
        mock_client = MockModelClient(
            plan_responses=[wrong, corrected],
            case_responses=["# Case\n```python\nreturn 1\n```"],
        )
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        cases = generator.generate_cases(1, dry_run=True)

        assert len(cases) == 1
        assert cases[0].plan.primary_concept == "corrected target concept"
        assert mock_client.plan_call_count == 2
        recovery_prompt = mock_client.requests[1][0][-1]["content"]
        assert "requested" in recovery_prompt

    def test_target_mismatch_exhaustion_is_bounded(self, setup_components):
        client, tracker, output, state = setup_components
        wrong = make_plan_json(
            title="Always Wrong",
            concept="always wrong target",
            language="Java",
            conclusion="CORRECT",
            difficulty="hard",
        )
        mock_client = MockModelClient(
            plan_responses=[wrong],
            case_responses=[],
        )
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        assert generator.generate_cases(1, dry_run=True) == []
        assert mock_client.plan_call_count == 3
        assert mock_client.case_call_count == 0


    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("language", None),
            ("language", 123),
            ("difficulty", None),
            ("difficulty", {"level": "medium"}),
            ("conclusion", {"value": "BUG"}),
        ],
    )
    def test_malformed_plan_fields_recover_inside_bounded_generation(
        self,
        setup_components,
        field,
        value,
    ):
        client, tracker, output, state = setup_components
        malformed_fields = {
            "language": "Python",
            "conclusion": "BUG",
            "difficulty": "medium",
        }
        malformed_fields[field] = value
        malformed = make_plan_json(
            title="Malformed Plan",
            concept="malformed plan concept",
            **malformed_fields,
        )
        corrected = make_plan_json(
            title="Corrected Plan",
            concept="corrected malformed plan concept",
        )
        mock_client = MockModelClient(
            plan_responses=[malformed, corrected],
            case_responses=["# Case\n```python\nreturn 1\n```"],
        )
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=2,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        cases = generator.generate_cases(1, dry_run=True)

        assert len(cases) == 1
        assert cases[0].plan.primary_concept == "corrected malformed plan concept"
        assert cases[0].plan.language == "Python"
        assert cases[0].plan.difficulty is Difficulty.MEDIUM
        assert cases[0].plan.expected_conclusion is ExpectedConclusion.BUG
        assert mock_client.plan_call_count == 2
        assert mock_client.case_call_count == 1

    def test_persistent_malformed_plan_exhaustion_is_bounded(self, setup_components):
        client, tracker, output, state = setup_components
        malformed = make_plan_json(
            title="Malformed Plan",
            concept="persistent malformed plan",
            language=None,
        )
        mock_client = MockModelClient(plan_responses=[malformed], case_responses=[])
        generator = CaseGenerator(
            client=mock_client,
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=3,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        assert generator.generate_cases(1, dry_run=True) == []
        assert mock_client.plan_call_count == 3
        assert mock_client.case_call_count == 0

    def test_provider_plan_error_remains_distinct_from_malformed_content(
        self,
        setup_components,
        capsys,
    ):
        _client, tracker, output, state = setup_components

        class FailingPlanClient:
            config = ClientConfig(model="mock-model")

            def chat_completion(self, messages, **kwargs):
                raise RuntimeError("transport unavailable")

        generator = CaseGenerator(
            client=FailingPlanClient(),
            diversity_tracker=tracker,
            output_manager=output,
            state=state,
            max_retries=2,
            conclusion_distribution={ExpectedConclusion.BUG: 1.0},
            languages=["Python"],
            difficulty=Difficulty.MEDIUM,
        )

        assert generator.generate_cases(1, dry_run=True) == []
        captured = capsys.readouterr().out
        assert "Plan generation error" in captured
        assert "Plan validation error" not in captured


class TestConclusionDistribution:
    def test_rejects_all_zero_weights(self):
        distribution = {conclusion: 0 for conclusion in ExpectedConclusion}

        with pytest.raises(ValueError, match="positive total"):
            validate_conclusion_distribution(distribution)
        with pytest.raises(ValueError, match="positive total"):
            _select_conclusion(distribution)

    def test_rejects_negative_weight(self):
        with pytest.raises(ValueError, match="non-negative"):
            validate_conclusion_distribution({ExpectedConclusion.BUG: -1})

    @pytest.mark.parametrize("weight", ["not numeric", math.nan, math.inf, -math.inf])
    def test_rejects_nonnumeric_and_nonfinite_weights(self, weight):
        with pytest.raises(ValueError, match="finite|numeric"):
            validate_conclusion_distribution({ExpectedConclusion.BUG: weight})

    def test_rejects_integer_float_conversion_overflow(self):
        with pytest.raises(ValueError, match="finite|numeric"):
            validate_conclusion_distribution({ExpectedConclusion.BUG: 10**400})

    def test_rejects_nonfinite_aggregate_from_finite_weights(self):
        distribution = {
            ExpectedConclusion.BUG: 1e308,
            ExpectedConclusion.CORRECT: 1e308,
        }

        with pytest.raises(ValueError, match="finite"):
            validate_conclusion_distribution(distribution)
        with pytest.raises(ValueError, match="finite"):
            _select_conclusion(distribution)

    def test_accepts_exact_hundred_and_relative_non_hundred_weights(self):
        exact = validate_conclusion_distribution({
            ExpectedConclusion.BUG: 40,
            ExpectedConclusion.CORRECT: 30,
            ExpectedConclusion.UNSUPPORTED: 15,
            ExpectedConclusion.NEEDS_CONTEXT: 10,
            ExpectedConclusion.INTENTIONAL: 5,
        })
        relative = validate_conclusion_distribution({
            ExpectedConclusion.BUG: 1,
            ExpectedConclusion.INTENTIONAL: 3,
        })

        assert exact[ExpectedConclusion.BUG] == 40.0
        assert relative[ExpectedConclusion.INTENTIONAL] == 3.0

    def test_single_nonzero_weight_and_boundaries_do_not_fall_through(self):
        with patch("random.random", return_value=0.999999):
            assert _select_conclusion({ExpectedConclusion.BUG: 1}) is ExpectedConclusion.BUG
            assert _select_conclusion({
                ExpectedConclusion.BUG: 1,
                ExpectedConclusion.INTENTIONAL: 0,
            }) is ExpectedConclusion.BUG

        with patch("random.random", return_value=0.0):
            assert _select_conclusion({
                ExpectedConclusion.BUG: 1,
                ExpectedConclusion.INTENTIONAL: 3,
            }) is ExpectedConclusion.BUG

        with patch("random.random", return_value=0.75):
            assert _select_conclusion({
                ExpectedConclusion.BUG: 1,
                ExpectedConclusion.INTENTIONAL: 3,
            }) is ExpectedConclusion.INTENTIONAL


class TestMarkdownValidation:
    @pytest.fixture
    def generator(self):
        # The validator is pure; construct the production class without
        # substituting its implementation with a test double.
        return CaseGenerator.__new__(CaseGenerator)

    def test_validates_code_block_present(self, generator):
        assert generator._validate_markdown("# Test\n```python\ncode\n```") is True
        assert generator._validate_markdown("# Test without code") is False

    @pytest.mark.parametrize(
        "leak",
        [
            "BUG: off-by-one error",
            "Bug: off-by-one error",
            "bug: off-by-one error",
            "DEFECT: missing bounds check",
            "Defect: missing bounds check",
            "defect: missing bounds check",
            "**BUG:** off-by-one error",
            "- BUG: resource leak",
            "(DEFECT: null dereference)",
        ],
    )
    def test_rejects_answer_leaks_case_insensitively(self, generator, leak):
        markdown = f"# Test\n{leak}\n```python\ncode\n```"

        assert generator._validate_markdown(markdown) is False

    @pytest.mark.parametrize(
        "safe_content",
        [
            "debug: true",
            "Debug: enabled",
            'print("debug:")',
            "mybug:",
            "nonbug:",
            "nondefect:",
            "nodefect:",
            "some_defect:",
        ],
    )
    def test_preserves_safe_answer_label_substrings(self, generator, safe_content):
        markdown = f"# Review\n```python\n{safe_content}\n```"

        assert generator._validate_markdown(markdown) is True

    @pytest.mark.parametrize("tag", ["python", "c++", "c#", "javascript", "java", "rust", "tsx:strict"])
    def test_accepts_punctuation_bearing_fence_info_strings(self, generator, tag):
        assert generator._validate_markdown(f"# Test\n```{tag}\ncode\n```") is True

    def test_accepts_untagged_fence(self, generator):
        assert generator._validate_markdown("# Test\n```\ncode\n```") is True

    @pytest.mark.parametrize(
        "markdown",
        [
            "# Test\n```python\n\n```",
            "# Test\n```python\ncode",
            "# Test with `inline` backticks only",
        ],
    )
    def test_rejects_empty_unclosed_or_inline_backticks(self, generator, markdown):
        assert generator._validate_markdown(markdown) is False


def _durable_generator(tmp_path, client, control=None, **kwargs):
    output = OutputManager(str(tmp_path / "output"))
    state = GeneratorState(str(tmp_path / "state.json"))
    return CaseGenerator(
        client=client,
        diversity_tracker=DiversityTracker(),
        output_manager=output,
        state=state,
        conclusion_distribution={ExpectedConclusion.BUG: 1.0},
        languages=["Python"],
        difficulty=Difficulty.MEDIUM,
        control=control,
        **kwargs,
    ), state, output


def _durable_responses():
    plans = [
        json.dumps({
            "title": "Page Boundary Case",
            "language": "Python",
            "technical_domain": "bounds/indexing",
            "primary_concept": "pagination end index drops the final requested element",
            "failure_mechanism": "inclusive range endpoint is calculated as exclusive",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "function",
            "semantic_signature": "pagination_endpoint_off_by_one",
            "case_summary": "tests page slicing boundaries",
        }),
        json.dumps({
            "title": "File Handle Case",
            "language": "Python",
            "technical_domain": "resource management",
            "primary_concept": "file stream leaks when decoding fails before cleanup",
            "failure_mechanism": "exception exits before stream close",
            "expected_conclusion": "BUG",
            "difficulty": "medium",
            "code_shape": "function",
            "semantic_signature": "file_stream_exception_cleanup",
            "case_summary": "tests file cleanup after decode failure",
        }),
    ]
    markdown = [
        "# Page boundary review\n```python\ndef page(items, offset, width):\n    end = offset + width - 1\n    return [items[index] for index in range(offset, end)]\n```",
        "# File stream review\n```python\ndef read_config(path):\n    stream = open(path, encoding=\"utf-8\")\n    try:\n        text = stream.read()\n        return decode_document(text)\n    except UnicodeError as error:\n        raise ValueError(\"invalid file\") from error\n```",
    ]
    return plans, markdown


def _exit_during_second_case(root, boundary):
    """Exit without unwinding the real writer, at a selected publication step."""
    generator, state, output = _durable_generator(root, MockModelClient(*_durable_responses()))

    def crash(*args):
        os._exit(71)

    def after_first(case):
        if boundary == "validated":
            generator.control.begin_commit = crash
        elif boundary == "reserved":
            state.commit_case = crash
        elif boundary == "journal-temp":
            os.replace = crash  # synced journal temp, before atomic installation
        elif boundary == "journal":
            state._publish_pending_case = crash
        elif boundary == "linked":
            state._finalize_pending_case = crash
        elif boundary == "finalized":
            output._remove_stage = crash

    generator.generate_cases(2, on_case=after_first)


@pytest.mark.parametrize("boundary", [
    "validated", "reserved", "journal-temp", "journal", "linked", "finalized",
])
def test_process_exit_and_resume_at_publication_boundaries(tmp_path, boundary):
    child = multiprocessing.get_context("spawn").Process(
        target=_exit_during_second_case, args=(tmp_path, boundary)
    )
    child.start()
    child.join(15)
    if child.is_alive():
        child.kill()
        child.join()
    assert child.exitcode == 71
    plans, prompts = _durable_responses()
    client = MockModelClient(plans[1:], prompts[1:])
    generator, state, output = _durable_generator(tmp_path, client)
    before = json.loads(state.state_file.read_bytes())
    durable = boundary in {"journal", "linked", "finalized"}
    assert ("pending_case" in before) == (boundary in {"journal", "linked"})
    assert len(before["cases"]) == (2 if boundary == "finalized" else 1)
    assert len(list(output.output_dir.glob("*.md"))) == (2 if boundary in {"linked", "finalized"} else 1)
    first = output.output_dir / before["cases"][0]["filename"]
    identity = first.stat().st_ino
    probes = []
    progress = []
    restored = []
    generator.generate_cases(2, resume=True, before_generation=lambda: probes.append(True),
                             on_progress=lambda done, *_: progress.append(done),
                             on_restored=restored.extend)
    assert (progress[0], progress[-1]) == (2 if durable else 1, 2)
    assert len(restored) == progress[0]
    assert restored[0].filename == first.name
    if "pending_case" in before:
        assert restored[1].to_dict() == before["pending_case"]["case"]
    assert client.plan_call_count == client.case_call_count == int(not durable)
    assert len(probes) == int(not durable)
    assert first.stat().st_ino == identity
    after = json.loads(state.state_file.read_bytes())
    assert after["cases"][0] == before["cases"][0]
    if "pending_case" in before:
        assert after["cases"][1] == before["pending_case"]["case"]
    assert "pending_case" not in after
    assert state.active_run["status"] == "completed"
    names = state.active_run["completed"]
    assert len(set(names)) == len(after["cases"]) == 2
    assert [(output.output_dir / name).read_bytes() for name in names] == [
        prompt.encode() for prompt in prompts
    ]


class TestGenerationCancellation:
    def test_stop_wins_after_validation_before_reservation(self, tmp_path, monkeypatch):
        client = MockModelClient(*_durable_responses())
        generator, state, output = _durable_generator(tmp_path, client)
        reserve = generator.control.begin_commit

        def stop_first():
            generator.control.request_stop()
            reserve()

        monkeypatch.setattr(generator.control, "begin_commit", stop_first)
        with pytest.raises(GenerationCancelled):
            generator.generate_cases(1)
        assert state.active_run["status"] == "stopped"
        assert not state.case_count and not generator.tracker.case_count
        assert not list(output.output_dir.glob("*.md"))
        assert "pending_case" not in json.loads(state.state_file.read_bytes())

    @pytest.mark.parametrize("step", ["commit_case", "_publish_pending_case", "_finalize_pending_case"])
    def test_stop_after_commit_reservation_preserves_case_and_stops_batch(self, tmp_path, monkeypatch, step):
        plans, markdown = _durable_responses()
        control = GenerationControl()
        client = MockModelClient(plans, markdown)
        generator, state, output = _durable_generator(tmp_path, client, control)
        entered, release = threading.Event(), threading.Event()
        original = getattr(state, step)
        progress = []
        outcomes = []

        def held_commit(*args):
            entered.set()
            assert release.wait(3)
            return original(*args)

        monkeypatch.setattr(state, step, held_commit)

        def run():
            try:
                generator.generate_cases(2, on_progress=lambda done, *_: progress.append(done))
            except BaseException as error:
                outcomes.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        try:
            assert entered.wait(3)
            control.request_stop()
            assert max(progress) == state.case_count == generator.tracker.case_count == 0
        finally:
            release.set()
        thread.join(3)
        assert not thread.is_alive()
        assert len(outcomes) == 1 and isinstance(outcomes[0], GenerationCancelled)
        restored = GeneratorState(str(state.state_file))
        assert len(restored.load()) == 1
        assert restored.active_run["status"] == "stopped"
        assert progress[-1] == generator.tracker.case_count == 1
        assert len(list(output.output_dir.glob("*.md"))) == 1
        assert client.plan_call_count == client.case_call_count == 1

    def test_stop_before_request_admission_marks_run_stopped(self, tmp_path):
        plans, markdown = _durable_responses()
        client = MockModelClient(plans, markdown)
        control = GenerationControl()
        control.request_stop()
        generator, state, _output = _durable_generator(tmp_path, client, control)

        with pytest.raises(GenerationCancelled):
            generator.generate_cases(1)

        assert client.requests == []
        persisted = GeneratorState(str(state.state_file))
        persisted.load()
        assert persisted.active_run["status"] == "stopped"
        assert persisted.case_count == 0

    def test_stop_during_blocked_provider_request_discards_late_response(self, tmp_path):
        plans, markdown = _durable_responses()
        entered = threading.Event()
        release = threading.Event()

        class BlockingClient:
            config = ClientConfig(model="mock-model")

            def __init__(self):
                self.calls = 0

            def chat_completion(self, messages, **kwargs):
                self.calls += 1
                entered.set()
                if not release.wait(timeout=3):
                    raise RuntimeError("controlled request timed out")
                return {"choices": [{"message": {"content": plans[0]}}]}

            def extract_content(self, response):
                return response["choices"][0]["message"]["content"]

        client = BlockingClient()
        control = GenerationControl()
        generator, state, output = _durable_generator(tmp_path, client, control)
        outcomes = []

        def run_generation():
            try:
                generator.generate_cases(1)
            except BaseException as error:
                outcomes.append(error)

        worker = threading.Thread(target=run_generation)
        worker.start()
        try:
            assert entered.wait(timeout=3)
            control.request_stop()
        finally:
            release.set()
        worker.join(timeout=3)

        assert not worker.is_alive()
        assert len(outcomes) == 1 and isinstance(outcomes[0], GenerationCancelled)
        assert client.calls == 1
        assert list(output.output_dir.glob("*.md")) == []
        persisted = GeneratorState(str(state.state_file))
        persisted.load()
        assert persisted.case_count == 0
        assert persisted.active_run["status"] == "stopped"

    def test_stop_after_first_commit_preserves_it_and_resume_generates_only_missing_slot(
        self, tmp_path
    ):
        plans, markdown = _durable_responses()
        first_client = MockModelClient(plans, markdown)
        control = GenerationControl()
        first_generator, first_state, first_output = _durable_generator(
            tmp_path, first_client, control
        )

        def stop_after_commit(_case):
            control.request_stop()

        with pytest.raises(GenerationCancelled):
            first_generator.generate_cases(2, on_case=stop_after_commit)

        persisted = GeneratorState(str(first_state.state_file))
        persisted.load()
        assert persisted.case_count == 1
        assert persisted.active_run["status"] == "stopped"
        assert len(list(first_output.output_dir.glob("*.md"))) == 1
        original_run_id = persisted.active_run["run_id"]
        with persisted.writer(first_output):
            persisted.begin_run({"model": "another batch"}, 1)
            persisted.set_run_status("stopped")

        resume_client = MockModelClient(plans[1:], markdown[1:])
        resume_client.config = ClientConfig(
            model="mock-model", provider_profile="strata", max_tokens=16384, reasoning_effort="none",
        )
        new_control = GenerationControl()
        paused, paused_state, _ = _durable_generator(tmp_path, resume_client, new_control)

        def stop_resumed_run():
            new_control.request_stop()
            new_control.check()

        with pytest.raises(GenerationCancelled):
            paused.generate_cases(2, resume=True, resume_run_id=original_run_id,
                                  before_generation=stop_resumed_run)
        assert not resume_client.requests
        assert paused_state.active_run["status"] == "stopped"
        assert paused_state.case_count == 1

        resume_generator, resume_state, resume_output = _durable_generator(
            tmp_path, resume_client
        )
        resumed = resume_generator.generate_cases(2, resume=True, resume_run_id=original_run_id)

        assert len(resumed) == 1
        assert resume_client.plan_call_count == 1
        assert resume_client.case_call_count == 1
        assert resume_state.case_count == 2
        assert len(list(resume_output.output_dir.glob("*.md"))) == 2
        assert resume_state.active_run["status"] == "completed"
        assert resume_state.active_run["execution_history"] == [
            {"start": 0, "max_tokens": 4096, "reasoning_effort": None, "reasoning_budget_tokens": None},
            {"start": 1, "max_tokens": 16384, "reasoning_effort": "none", "reasoning_budget_tokens": None},
        ]

    def test_failed_provider_error_is_not_printed_or_retried_after_stop(self, tmp_path, capsys):
        class FailingClient:
            config = ClientConfig(model="mock-model")

            def __init__(self, control):
                self.control = control
                self.calls = 0

            def chat_completion(self, messages, **kwargs):
                self.calls += 1
                self.control.request_stop()
                raise RuntimeError("provider response included secret-token-value")

            def extract_content(self, response):
                raise AssertionError("no response is expected")

        control = GenerationControl()
        client = FailingClient(control)
        generator, _state, _output = _durable_generator(tmp_path, client, control)

        with pytest.raises(GenerationCancelled):
            generator.generate_cases(1)

        assert client.calls == 1
        assert "secret-token-value" not in capsys.readouterr().out

    def test_retry_exhaustion_marks_run_failed_and_raises(self, tmp_path, capsys):
        class FailingClient:
            config = ClientConfig(model="mock-model")

            def chat_completion(self, messages, **kwargs):
                raise RuntimeError("secret-token-value")

            def extract_content(self, response):
                raise AssertionError("no response is expected")

        generator, state, _output = _durable_generator(
            tmp_path,
            FailingClient(),
            max_retries=2,
        )

        with pytest.raises(GenerationFailed):
            generator.generate_cases(1)

        persisted = GeneratorState(str(state.state_file))
        persisted.load()
        assert persisted.active_run["status"] == "failed"
        assert "secret-token-value" not in capsys.readouterr().out


class TestGenerationControl:
    def test_stop_wins_later_request_admissions_but_not_reserved_commit(self):
        control = GenerationControl()
        control.admit_request()
        control.begin_commit()
        control.request_stop()
        control.request_stop()

        with pytest.raises(GenerationCancelled):
            control.admit_request()
        with pytest.raises(GenerationCancelled):
            control.begin_commit()


def test_run_configuration_excludes_secret_fields_and_rejects_ambiguous_endpoint(tmp_path):
    plans, markdown = _durable_responses()
    client = MockModelClient(plans, markdown)
    generator, _state, _output = _durable_generator(tmp_path, client)
    safe = generator._effective_run_config(
        {
            "api_key": "secret-value",
            "nested": {"authorization": "bearer secret-value", "theme": "dark"},
        }
    )

    assert "secret-value" not in json.dumps(safe)
    assert "api_key" not in json.dumps(safe)
    assert safe["nested"] == {"theme": "dark"}
    with pytest.raises(ValueError, match="cannot be persisted safely"):
        generator._scrub_run_config({"endpoint": "https://user:pass@example.test/v1?token=hidden"})
