"""
Tests for LLM Agent optimizer.

All tests mock the Anthropic API client -- no real API calls are made.
Integration with the real API is tested manually via demo scripts.
"""

import json
import numpy as np
import pytest
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from optimizers.llm_agent import LLMAgent
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer


# ------------------------------------------------------------------ #
# Mock helpers
# ------------------------------------------------------------------ #

def _make_bridge_grid(height, width, fill_row=None):
    """Create a simple bridge grid: a beam spanning at the given row (or row 6)."""
    grid = np.zeros((height, width), dtype=np.int32)
    row = fill_row if fill_row is not None else min(6, height - 1)
    grid[row, :] = 1
    return grid


def _make_wing_grid(height, width):
    """Create a small ellipse in the center as a wing shape."""
    grid = np.zeros((height, width), dtype=np.int32)
    cy, cx = height // 2, width // 3
    for y in range(max(3, cy - 2), min(height - 3, cy + 3)):
        for x in range(max(3, cx - 4), min(width - 3, cx + 5)):
            grid[y, x] = 1
    return grid


def _grid_to_json(pixel_array, reasoning="Test design"):
    """Convert a numpy grid to the JSON response Claude would produce."""
    grid_rows = [''.join(str(int(v)) for v in row) for row in pixel_array]
    return json.dumps({"reasoning": reasoning, "grid": grid_rows})


class MockUsage:
    def __init__(self, input_tokens=100, output_tokens=200):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class MockContent:
    def __init__(self, text):
        self.text = text


class MockResponse:
    def __init__(self, text, input_tokens=100, output_tokens=200):
        self.content = [MockContent(text)]
        self.usage = MockUsage(input_tokens, output_tokens)


def _make_mock_client(responses):
    """
    Create a mock Anthropic client that returns pre-built responses.

    Args:
        responses: List of raw JSON strings Claude would return.
    """
    mock_client = MagicMock()
    side_effects = [MockResponse(text) for text in responses]
    mock_client.messages.create.side_effect = side_effects
    return mock_client


# -- OpenAI-compatible (OpenRouter) mocks: mirror the chat-completions shape -- #

class MockOpenAIMessage:
    def __init__(self, content):
        self.content = content  # may be None (e.g. a pure-reasoning turn)


class MockOpenAIChoice:
    def __init__(self, content):
        self.message = MockOpenAIMessage(content)


class MockOpenAIUsage:
    def __init__(self, prompt_tokens=100, completion_tokens=200):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class MockOpenAIResponse:
    def __init__(self, text, prompt_tokens=100, completion_tokens=200,
                 usage=True, choices=True):
        # usage/choices flags let tests exercise the defensive branches in
        # _call_openai (some proxied/error-shaped completions omit them).
        self.choices = [MockOpenAIChoice(text)] if choices else []
        self.usage = MockOpenAIUsage(prompt_tokens, completion_tokens) if usage else None


def _make_mock_openai_client(responses):
    """
    Create a mock OpenAI-compatible client returning pre-built chat completions.

    Args:
        responses: List of raw response strings (or None for a content=None turn).
    """
    mock_client = MagicMock()
    side_effects = [MockOpenAIResponse(text) for text in responses]
    mock_client.chat.completions.create.side_effect = side_effects
    return mock_client


# ------------------------------------------------------------------ #
# Tests
# ------------------------------------------------------------------ #

class TestLLMBasicFunctionality:
    """Test that LLMAgent runs without crashing for basic scenarios."""

    def test_bridge_runs(self):
        """LLMAgent with bridge simulation completes 3 iterations."""
        grid_shape = (16, 32)
        grid = _make_bridge_grid(*grid_shape)
        responses = [_grid_to_json(grid)] * 3

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0)) if np.any(pixels > 0) else float('-inf')

        solution, fitness = agent.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0
        assert len(agent.get_history()) == 3

    def test_wing_runs(self):
        """LLMAgent with wing simulation completes 3 iterations."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        responses = [_grid_to_json(grid)] * 3

        agent = LLMAgent(
            simulation_type='wing',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0)) if np.any(pixels > 0) else float('-inf')

        solution, fitness = agent.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0

    def test_missing_api_key_raises(self):
        """No API key provided raises a clear error."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove ANTHROPIC_API_KEY if it exists
            env = os.environ.copy()
            env.pop('ANTHROPIC_API_KEY', None)
            with patch.dict(os.environ, env, clear=True):
                with pytest.raises(ValueError, match="API key"):
                    LLMAgent(
                        simulation_type='bridge',
                        grid_shape=(16, 32),
                        api_key=None,
                    )

    def test_reset_clears_state(self):
        """Reset works correctly after optimization."""
        grid_shape = (16, 32)
        grid = _make_bridge_grid(*grid_shape)
        responses = [_grid_to_json(grid)] * 3

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        agent.optimize(simple_eval, max_generations=3)
        assert agent.best_solution is not None
        assert len(agent.history) > 0

        agent.reset()
        assert agent.best_solution is None
        assert len(agent.history) == 0
        assert agent.best_fitness == float('-inf')
        assert agent._messages == []


class TestResponseParsing:
    """Test JSON response parsing logic."""

    def test_parse_valid_bridge_grid(self):
        """Correctly parses well-formed bridge JSON."""
        grid_shape = (8, 16)
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[3, :] = 1
        grid[4, 5:10] = 2

        response = _grid_to_json(grid)
        parsed = agent._parse_response(response)

        assert parsed is not None
        assert np.array_equal(parsed, grid)

    def test_parse_valid_wing_grid(self):
        """Correctly parses well-formed wing JSON."""
        grid_shape = (8, 16)
        agent = LLMAgent(
            simulation_type='wing',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[3:5, 4:12] = 1

        response = _grid_to_json(grid)
        parsed = agent._parse_response(response)

        assert parsed is not None
        assert np.array_equal(parsed, grid)

    def test_parse_invalid_json(self):
        """Handles malformed JSON gracefully."""
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=(8, 16),
            api_key='test-key',
        )
        assert agent._parse_response("not json at all") is None
        assert agent._parse_response("{invalid json}") is None

    def test_parse_wrong_dimensions(self):
        """Grid with wrong row count or row length returns None."""
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=(8, 16),
            api_key='test-key',
        )
        # Wrong number of rows
        bad_rows = json.dumps({"grid": ["0" * 16] * 5})
        assert agent._parse_response(bad_rows) is None

        # Wrong row length
        bad_width = json.dumps({"grid": ["0" * 10] * 8})
        assert agent._parse_response(bad_width) is None

    def test_parse_invalid_values(self):
        """Characters other than '0','1','2' for bridge or '0','1' for wing."""
        # Bridge: '3' is invalid
        agent_bridge = LLMAgent(
            simulation_type='bridge',
            grid_shape=(4, 8),
            api_key='test-key',
        )
        bad_char = json.dumps({"grid": ["00003000"] * 4})
        assert agent_bridge._parse_response(bad_char) is None

        # Wing: '2' is invalid
        agent_wing = LLMAgent(
            simulation_type='wing',
            grid_shape=(4, 8),
            api_key='test-key',
        )
        bad_wing = json.dumps({"grid": ["00020000"] * 4})
        assert agent_wing._parse_response(bad_wing) is None

    def test_parse_valid_bridge_shapes(self):
        """Correctly parses shapes (filled rectangles) format for bridge."""
        grid_shape = (8, 16)
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        shapes = [
            {"x1": 0, "y1": 3, "x2": 15, "y2": 3, "material": 1},
            {"x1": 5, "y1": 0, "x2": 6, "y2": 3, "material": 2},
        ]
        response = json.dumps({"reasoning": "test", "shapes": shapes})
        parsed = agent._parse_response(response)

        assert parsed is not None
        assert parsed.shape == grid_shape
        assert parsed[3, 0] == 1   # beam material A
        assert parsed[3, 15] == 1  # beam extends full width
        assert parsed[0, 5] == 2   # pier material B
        assert parsed[0, 0] == 0   # empty space

    def test_parse_shapes_overlap_and_clamping(self):
        """Later shapes overwrite earlier; out-of-bounds coordinates are clamped."""
        grid_shape = (8, 16)
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        # Second shape overwrites part of first
        shapes = [
            {"x1": 0, "y1": 3, "x2": 15, "y2": 3, "material": 1},
            {"x1": 5, "y1": 3, "x2": 10, "y2": 3, "material": 2},
        ]
        parsed = agent._parse_response(json.dumps({"shapes": shapes}))
        assert parsed is not None

        assert parsed[3, 0] == 1   # original
        assert parsed[3, 5] == 2   # overwritten
        assert parsed[3, 11] == 1  # original after overwrite region

        # Out-of-bounds coordinates clamped to grid
        shapes_oob = [{"x1": -5, "y1": -3, "x2": 100, "y2": 100, "material": 1}]
        parsed_oob = agent._parse_response(json.dumps({"shapes": shapes_oob}))

        assert parsed_oob is not None
        assert np.all(parsed_oob == 1)

    def test_parse_shapes_rejects_invalid(self):
        """Shapes format rejects empty list, missing keys, and invalid material."""
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=(8, 16),
            api_key='test-key',
        )
        # Empty list
        assert agent._parse_response(json.dumps({"shapes": []})) is None
        # Missing y2 key
        assert agent._parse_response(json.dumps({
            "shapes": [{"x1": 0, "y1": 0, "x2": 5}]
        })) is None
        # Invalid material value
        assert agent._parse_response(json.dumps({
            "shapes": [{"x1": 0, "y1": 0, "x2": 5, "y2": 5, "material": 3}]
        })) is None

    def test_design_mask_enforced(self):
        """Design mask clears material from forbidden platform regions."""
        grid_shape = (16, 32)
        gap_start, gap_end, platform_height = 10, 22, 4

        # Shape fills entire bottom strip including forbidden platform regions
        shapes = [{"x1": 0, "y1": 0, "x2": 31, "y2": 3, "material": 1}]
        response = json.dumps({"reasoning": "test", "shapes": shapes})

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
            simulation_config={
                'gap_start': gap_start,
                'gap_end': gap_end,
                'platform_height': platform_height,
            },
        )
        agent._client = _make_mock_client([response])

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        solution, _ = agent.optimize(simple_eval, max_generations=1)

        # Gap region keeps material
        assert solution[0, gap_start] == 1
        assert solution[0, gap_end - 1] == 1
        # Platform regions cleared by mask
        assert solution[0, 0] == 0
        assert solution[0, gap_end] == 0


class TestPromptGeneration:
    """Test system prompt and feedback message generation."""

    def test_bridge_system_prompt_contains_geometry(self):
        """System prompt includes gap, platform, material info for bridge."""
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=(32, 64),
            api_key='test-key',
            simulation_config={
                'gap_start': 20,
                'gap_end': 44,
                'platform_height': 6,
                'deck_level': 5,
                'max_budget': 150.0,
            }
        )
        prompt = agent._build_system_prompt()

        assert '64 columns' in prompt
        assert '32 rows' in prompt
        assert '20' in prompt  # gap_start
        assert '44' in prompt  # gap_end
        assert '150' in prompt  # budget
        assert 'Material A' in prompt
        assert 'Material B' in prompt

    def test_include_hints_switch_removes_only_the_tips_block(self):
        """include_hints=False drops the domain-hint block and nothing else."""
        cfg = {'gap_start': 20, 'gap_end': 44, 'platform_height': 6,
               'deck_level': 5, 'max_budget': 150.0}
        hinted = LLMAgent(simulation_type='bridge', grid_shape=(32, 64),
                          api_key='test-key', simulation_config=cfg)
        bare = LLMAgent(simulation_type='bridge', grid_shape=(32, 64),
                        api_key='test-key', simulation_config=cfg, include_hints=False)
        p_hinted, p_bare = hinted._build_system_prompt(), bare._build_system_prompt()
        assert 'STRUCTURAL TIPS' in p_hinted
        assert 'STRUCTURAL TIPS' not in p_bare
        assert 'EVALUATION' in p_bare and 'OUTPUT FORMAT' in p_bare
        assert p_bare in p_hinted.replace(
            p_hinted[p_hinted.index('STRUCTURAL TIPS'):p_hinted.index('EVALUATION')], '')
        wing = LLMAgent(simulation_type='wing', grid_shape=(32, 64), api_key='test-key',
                        simulation_config={'max_material_pixels': 500, 'boundary_buffer': 2,
                                           'reynolds_number': 100.0}, include_hints=False)
        assert 'PHYSICS TIPS' not in wing._build_system_prompt()
        assert bare.get_run_config()['include_hints'] is False

    def test_wing_system_prompt_contains_constraints(self):
        """System prompt includes boundary, material budget for wing."""
        agent = LLMAgent(
            simulation_type='wing',
            grid_shape=(32, 64),
            api_key='test-key',
            simulation_config={
                'max_material_pixels': 500,
                'boundary_buffer': 2,
                'reynolds_number': 100.0,
            }
        )
        prompt = agent._build_system_prompt()

        assert '500' in prompt
        assert 'boundary' in prompt.lower()
        assert '100' in prompt  # Reynolds number
        assert 'lift' in prompt.lower()

    def test_feedback_includes_fitness_and_grid(self):
        """Feedback message has score, ASCII visualization."""
        grid_shape = (4, 8)
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
            simulation_config={'max_budget': 100.0},
        )
        agent.best_fitness = 5.0

        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[1, :] = 1

        feedback = agent._build_feedback_message(
            fitness=5.0, metrics=None, pixel_array=grid,
            iteration=1, max_iterations=10, best_iteration=1
        )

        assert 'ITERATION 1 of 10' in feedback
        assert '5.0' in feedback
        assert '#' in feedback  # ASCII viz for material

    def test_feedback_includes_bridge_metrics(self):
        """Feedback message includes bridge-specific metrics when provided."""
        grid_shape = (4, 8)
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
            simulation_config={'max_budget': 100.0},
        )
        agent.best_fitness = 5.0

        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[1, :] = 1

        metrics = {
            'valid': True,
            'critical_position': 4,
            'stress_ratio': 0.75,
            'total_cost': 50.0,
        }

        feedback = agent._build_feedback_message(
            fitness=5.0, metrics=metrics, pixel_array=grid,
            iteration=1, max_iterations=10, best_iteration=1
        )

        assert 'column 4' in feedback   # critical position
        assert '0.75' in feedback        # stress ratio
        assert '50.0' in feedback        # material cost

    def test_wing_negative_ld_is_valid_not_invalid(self):
        """A structurally valid wing with negative L/D (negative lift) is a
        poor-but-valid score, not an INVALID design. Regression guard for the
        single-objective L/D switch: validity must come from the metrics flag,
        not the sign/magnitude of the fitness."""
        agent = LLMAgent(
            simulation_type='wing', grid_shape=(6, 12), api_key='test-key',
            simulation_config={'max_material_pixels': 20},
        )
        agent.best_fitness = 1.0
        grid = np.zeros((6, 12), dtype=np.int32)
        grid[2, 2:8] = 1
        # No 'valid' key -> treated as valid (matches FluidDynamicsSimulation).
        metrics = {'lift_force': -0.5, 'drag_force': 0.2,
                   'lift_to_drag_ratio': -2.5, 'obstacle_pixels': 6}
        feedback = agent._build_feedback_message(
            fitness=-2.5, metrics=metrics, pixel_array=grid,
            iteration=1, max_iterations=10, best_iteration=1)
        assert 'INVALID DESIGN' not in feedback
        assert 'L/D: -2.50' in feedback   # metrics still shown for a valid design
        assert '-2.5' in feedback          # the (negative) score is reported

    def test_wing_structurally_invalid_is_reported_invalid(self):
        """A structurally invalid wing (metrics valid=False) is reported as
        INVALID with its reason, even though fitness is the -inf sentinel."""
        agent = LLMAgent(
            simulation_type='wing', grid_shape=(6, 12), api_key='test-key',
            simulation_config={'max_material_pixels': 20},
        )
        agent.best_fitness = 1.0
        grid = np.zeros((6, 12), dtype=np.int32)
        metrics = {'valid': False, 'reason': 'No material present'}
        feedback = agent._build_feedback_message(
            fitness=float('-inf'), metrics=metrics, pixel_array=grid,
            iteration=1, max_iterations=10, best_iteration=1)
        assert 'INVALID DESIGN: No material present' in feedback

    def test_wing_lift_drag_nonpositive_lift_invalid_has_reason(self):
        """In lift+drag Pareto mode, a structurally VALID wing with non-positive
        lift is excluded from the front (WingLiftDragEvaluator -> INVALID), but
        its metrics carry no 'valid' key. The multi-objective feedback must give
        a concrete reason (the measured lift) instead of 'INVALID DESIGN: Unknown'."""
        from optimizers.multi_objective import INVALID_OBJECTIVES
        agent = LLMAgent(
            simulation_type='wing', grid_shape=(6, 12), api_key='test-key',
            multi_objective=True, objective_pair='lift_drag',
        )
        # Structurally valid wing (no 'valid' key) that produced negative lift.
        metrics = {'lift_force': -0.30, 'drag_force': 0.42, 'lift_to_drag_ratio': -0.714}
        feedback = agent._build_feedback_multi_objective(
            [], INVALID_OBJECTIVES.copy(), None, metrics)
        assert 'INVALID DESIGN' in feedback
        assert 'non-positive lift' in feedback
        assert '-0.3000' in feedback
        assert 'Unknown' not in feedback


class TestOptimizationBehavior:
    """Test optimization tracking and convergence."""

    def test_best_fitness_monotonic(self):
        """Best fitness never decreases across iterations."""
        grid_shape = (8, 16)

        # Create grids with increasing material (increasing fitness)
        grids = []
        for i in range(1, 6):
            g = np.zeros(grid_shape, dtype=np.int32)
            g[:i, :] = 1
            grids.append(g)

        responses = [_grid_to_json(g) for g in grids]

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        agent.optimize(simple_eval, max_generations=5)

        history = agent.get_history()
        best_values = [h['best_fitness'] for h in history]
        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i - 1]

    def test_history_has_correct_fields(self):
        """All expected fields present in history entries."""
        grid_shape = (8, 16)
        grid = _make_bridge_grid(*grid_shape, fill_row=3)
        responses = [_grid_to_json(grid)] * 2

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        agent.optimize(simple_eval, max_generations=2)

        expected_fields = {
            'generation', 'best_fitness', 'current_fitness',
            'model', 'input_tokens', 'output_tokens',
            'parse_success', 'agent_satisfied', 'time_elapsed',
        }
        for entry in agent.get_history():
            assert expected_fields.issubset(entry.keys())

    def test_invalid_design_reported_as_negative(self):
        """Invalid designs scored as -inf (the structural sentinel)."""
        grid_shape = (8, 16)
        # Empty grid -- evaluator returns -inf
        empty = np.zeros(grid_shape, dtype=np.int32)
        responses = [_grid_to_json(empty)] * 2

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def strict_eval(pixels):
            if np.sum(pixels > 0) == 0:
                return float('-inf')
            return float(np.sum(pixels > 0))

        _, fitness = agent.optimize(strict_eval, max_generations=2)

        assert np.isneginf(fitness)

    def test_convergence_threshold_early_stop(self):
        """Optimization stops early when convergence threshold is reached."""
        grid_shape = (8, 16)
        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[:, :] = 1  # Fill entire grid -- high fitness
        responses = [_grid_to_json(grid)] * 10

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        agent.optimize(simple_eval, max_generations=10, convergence_threshold=10.0)

        history = agent.get_history()
        assert len(history) == 1  # Fitness 128 >= threshold 10 on first iteration


class TestReproducibility:
    """Test deterministic behavior with identical mocks."""

    def test_same_mock_same_results(self):
        """With identical mocks, output is deterministic."""
        grid_shape = (8, 16)
        grid = _make_bridge_grid(*grid_shape, fill_row=3)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        results = []
        for _ in range(2):
            responses = [_grid_to_json(grid)] * 3
            agent = LLMAgent(
                simulation_type='bridge',
                grid_shape=grid_shape,
                api_key='test-key',
            )
            agent._client = _make_mock_client(responses)
            _, fitness = agent.optimize(simple_eval, max_generations=3)
            results.append(fitness)

        assert results[0] == results[1]


class TestErrorRecovery:
    """Test parse failure and correction retry logic."""

    def test_parse_failure_triggers_retry(self):
        """Bad response followed by good response succeeds."""
        grid_shape = (8, 16)
        grid = _make_bridge_grid(*grid_shape, fill_row=3)

        # First call returns garbage, second returns valid grid
        responses = [
            "This is not valid JSON",
            _grid_to_json(grid),
        ]

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        _, fitness = agent.optimize(simple_eval, max_generations=1)

        assert fitness > 0
        history = agent.get_history()
        assert history[0]['parse_success'] is True

    def test_all_parse_failures_records_none(self):
        """When all retries fail, iteration records None fitness."""
        grid_shape = (8, 16)

        # 3 bad responses per iteration (initial + 2 retries), need enough for
        # 2 iterations plus the feedback-triggered correction messages
        responses = ["bad json"] * 12

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        agent._client = _make_mock_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        _, fitness = agent.optimize(simple_eval, max_generations=2)

        assert fitness == float('-inf')
        history = agent.get_history()
        for entry in history:
            assert entry['parse_success'] is False
            assert entry['current_fitness'] is None

    def test_code_fence_json_parsed(self):
        """JSON wrapped in markdown code fences is parsed correctly."""
        grid_shape = (4, 8)
        grid = np.zeros(grid_shape, dtype=np.int32)
        grid[1, :] = 1

        grid_rows = [''.join(str(int(v)) for v in row) for row in grid]
        response = f'```json\n{{"reasoning": "test", "grid": {json.dumps(grid_rows)}}}\n```'

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
        )
        parsed = agent._parse_response(response)

        assert parsed is not None
        assert np.array_equal(parsed, grid)


class TestIntegrationWithSimulations:
    """Integration tests with real simulation evaluators (mocked API)."""

    def test_bridge_optimizer_integration(self):
        """Mock returns a valid bridge grid, evaluates through real BridgeOptimizer."""
        grid_shape = (32, 64)

        bridge_opt = BridgeOptimizer(
            grid_width=64, grid_height=32,
            max_material_fraction=0.5
        )

        # Build a thick beam with piers for structural support
        grid = np.zeros(grid_shape, dtype=np.int32)
        deck_level = bridge_opt.simulation.platform_height - 1
        gap_start = bridge_opt.simulation.gap_start_x
        gap_end = bridge_opt.simulation.gap_end_x

        # Thick deck beam
        for row in range(deck_level, min(deck_level + 6, grid_shape[0])):
            grid[row, :] = 1
        # Vertical piers at gap edges and center
        mid = (gap_start + gap_end) // 2
        for row in range(0, deck_level):
            for col in [gap_start, gap_start + 1, gap_end - 2, gap_end - 1, mid, mid + 1]:
                grid[row, col] = 1
        # Clear platform regions
        mask = bridge_opt.design_mask
        grid[~mask] = 0

        responses = [_grid_to_json(grid)] * 3

        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=grid_shape,
            api_key='test-key',
            simulation_config={
                'gap_start': gap_start,
                'gap_end': gap_end,
                'platform_height': bridge_opt.simulation.platform_height,
                'deck_level': deck_level,
                'max_budget': bridge_opt.max_budget,
            },
            metrics_fn=bridge_opt.get_metrics,
        )
        agent._client = _make_mock_client(responses)

        solution, fitness = agent.optimize(bridge_opt.evaluate, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        # The beam should be a valid bridge with positive fitness
        assert fitness > 0

    def test_wing_optimizer_integration(self):
        """Mock returns a valid wing grid, evaluates through real WingOptimizer."""
        grid_shape = (32, 64)

        wing_opt = WingOptimizer(
            grid_width=64, grid_height=32,
            max_material_fraction=0.3,
            max_iterations=500
        )

        grid = _make_wing_grid(*grid_shape)
        responses = [_grid_to_json(grid)] * 2

        agent = LLMAgent(
            simulation_type='wing',
            grid_shape=grid_shape,
            api_key='test-key',
            simulation_config={
                'max_material_pixels': wing_opt.max_material_pixels,
                'boundary_buffer': 2,
                'reynolds_number': 100.0,
            },
            metrics_fn=wing_opt.get_metrics,
        )
        agent._client = _make_mock_client(responses)

        solution, _ = agent.optimize(wing_opt.evaluate, max_generations=2)

        assert solution is not None
        assert solution.shape == grid_shape


class TestASCIIVisualization:
    """Test ASCII grid rendering."""

    def test_grid_to_ascii_materials(self):
        """ASCII rendering uses correct characters for each material."""
        agent = LLMAgent(
            simulation_type='bridge',
            grid_shape=(3, 4),
            api_key='test-key',
        )
        grid = np.array([
            [0, 1, 2, 0],
            [1, 1, 0, 2],
            [0, 0, 0, 0],
        ], dtype=np.int32)

        ascii_art = agent._grid_to_ascii(grid)
        lines = ascii_art.split('\n')

        # Top-to-bottom display (row 2 first, row 0 last)
        assert lines[0] == '....'   # row 2
        assert lines[1] == '##.@'   # row 1
        assert lines[2] == '.#@.'   # row 0


class TestOpenAIProvider:
    """Test the OpenAI-compatible (OpenRouter / gpt-oss) backend.

    The Claude path is the default and is exercised by every other test class;
    these cover the second backend: provider resolution, the chat-completions
    request shape, usage-field mapping, and defensive None-content handling.
    All mock the client -- no real API calls.
    """

    def test_anthropic_is_default_provider(self):
        """No provider argument keeps the historical Claude defaults."""
        agent = LLMAgent(simulation_type='bridge', grid_shape=(8, 16),
                         api_key='test-key')
        assert agent.provider == 'anthropic'
        assert agent.base_url is None
        # Both providers share one ceiling so neither design is truncated.
        assert agent.max_tokens == 16000

    def test_invalid_provider_raises(self):
        """An unknown provider is rejected at construction."""
        with pytest.raises(ValueError, match="provider"):
            LLMAgent(simulation_type='bridge', grid_shape=(8, 16),
                     provider='gemini', api_key='test-key')

    def test_openai_defaults(self):
        """provider='openai' resolves to OpenRouter's base URL and the larger
        reasoning-aware token ceiling."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key')
        assert agent.base_url == 'https://openrouter.ai/api/v1'
        assert agent.max_tokens == 16000

    def test_openai_custom_base_url(self):
        """An explicit base_url (e.g. a self-hosted vLLM endpoint) is honored."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key',
                         base_url='http://bigbox:8000/v1')
        assert agent.base_url == 'http://bigbox:8000/v1'

    def test_openai_missing_api_key_raises(self):
        """provider='openai' with no key names the OpenRouter env var."""
        env = os.environ.copy()
        env.pop('OPENROUTER_API_KEY', None)
        env.pop('OPENAI_API_KEY', None)
        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key=None)

    def test_openai_provider_runs_and_maps_usage(self):
        """End-to-end run on the openai backend: usage fields map from
        prompt_tokens/completion_tokens to the history's input/output tokens."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        responses = [_grid_to_json(grid)] * 3

        agent = LLMAgent(simulation_type='wing', grid_shape=grid_shape,
                         provider='openai', model='openai/gpt-oss-120b',
                         api_key='test-key')
        agent._client = _make_mock_openai_client(responses)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0)) if np.any(pixels > 0) else float('-inf')

        solution, fitness = agent.optimize(simple_eval, max_generations=3)

        assert solution.shape == grid_shape
        assert fitness > 0
        history = agent.get_history()
        assert len(history) == 3
        # MockOpenAIUsage defaults: 100 prompt / 200 completion per call.
        assert history[0]['input_tokens'] == 100
        assert history[0]['output_tokens'] == 200
        # Model id is recorded per iteration for the Claude-vs-open-source study.
        assert history[0]['model'] == 'openai/gpt-oss-120b'
        assert history[0]['parse_success'] is True

    def test_openai_request_shape(self):
        """The system prompt is sent as the first message; reasoning_effort,
        when set, is passed via extra_body in the OpenRouter-documented form."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key',
                         reasoning_effort='high')
        agent._system_prompt = 'SYSTEM-PROMPT-TEXT'
        agent._client = _make_mock_openai_client(['{"grid": []}'])

        text, usage = agent._call_openai([{'role': 'user', 'content': 'hi'}])

        assert usage == {'input_tokens': 100, 'output_tokens': 200,
                         'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}
        kwargs = agent._client.chat.completions.create.call_args.kwargs
        msgs = kwargs['messages']
        assert msgs[0] == {'role': 'system', 'content': 'SYSTEM-PROMPT-TEXT'}
        assert msgs[1] == {'role': 'user', 'content': 'hi'}
        assert kwargs['extra_body'] == {'reasoning': {'effort': 'high'}}
        assert kwargs['max_tokens'] == 16000
        assert kwargs['temperature'] == 1.0  # pinned, shared with the Claude path

    def test_openai_no_reasoning_effort_omits_extra_body(self):
        """Without reasoning_effort, no extra_body is sent (model default)."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key')
        agent._system_prompt = 'SYS'
        agent._client = _make_mock_openai_client(['{"grid": []}'])

        agent._call_openai([{'role': 'user', 'content': 'hi'}])

        kwargs = agent._client.chat.completions.create.call_args.kwargs
        assert 'extra_body' not in kwargs

    def test_openai_none_content_is_parse_failure(self):
        """A None message.content (pure-reasoning turn) is treated as an empty
        response and routed through the parse-failure path, not a crash."""
        grid_shape = (8, 16)
        # 3 None responses: initial attempt + 2 correction retries.
        agent = LLMAgent(simulation_type='wing', grid_shape=grid_shape,
                         provider='openai', api_key='test-key')
        agent._client = _make_mock_openai_client([None, None, None])

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        _, fitness = agent.optimize(simple_eval, max_generations=1)

        assert fitness == float('-inf')
        record = agent.get_history()[0]
        assert record['parse_success'] is False
        # The failure cause is recorded so a truncation/empty-budget artifact is
        # distinguishable from a genuine model error in the comparison.
        assert record['parse_failure_cause'] is not None

    def test_openai_usage_none_maps_to_zero_tokens(self):
        """A response with usage=None yields zero token counts, not a crash."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key')
        agent._system_prompt = 'SYS'
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MockOpenAIResponse(
            '{"grid": []}', usage=False)
        agent._client = mock_client

        _, usage = agent._call_openai([{'role': 'user', 'content': 'hi'}])
        assert usage == {'input_tokens': 0, 'output_tokens': 0,
                         'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}

    def test_openai_empty_choices_returns_empty_text(self):
        """A response with no choices yields empty text (routed to parse failure)."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', api_key='test-key')
        agent._system_prompt = 'SYS'
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MockOpenAIResponse(
            None, choices=False)
        agent._client = mock_client

        text, usage = agent._call_openai([{'role': 'user', 'content': 'hi'}])
        assert text == ''
        assert usage == {'input_tokens': 100, 'output_tokens': 200,
                         'cache_read_input_tokens': 0, 'cache_creation_input_tokens': 0}

    def test_get_run_config_is_self_describing(self):
        """get_run_config() exposes the resolved generation params for the run
        record (used by the UI to make run_metadata self-describing), with no
        secret leakage."""
        agent = LLMAgent(simulation_type='wing', grid_shape=(8, 16),
                         provider='openai', model='openai/gpt-oss-120b',
                         api_key='test-key', reasoning_effort='low')
        cfg = agent.get_run_config()
        assert cfg['provider'] == 'openai'
        assert cfg['model'] == 'openai/gpt-oss-120b'
        assert cfg['reasoning_effort'] == 'low'
        assert cfg['max_tokens'] == 16000
        assert cfg['temperature'] == 1.0
        assert cfg['base_url'] == 'https://openrouter.ai/api/v1'
        assert 'api_key' not in cfg


class TestSatisfiedSignal:
    """The optional 'satisfied' self-assessment is LOGGED but never terminates
    the run (log-but-don't-terminate): the fixed iteration budget is preserved
    so the LLM stays comparable to the fixed-budget metaheuristics, while the
    history records when the agent judged its design essentially final."""

    @staticmethod
    def _wing_json(pixel_array, satisfied=None, reasoning="Test"):
        grid_rows = [''.join(str(int(v)) for v in row) for row in pixel_array]
        obj = {"reasoning": reasoning, "grid": grid_rows}
        if satisfied is not None:
            obj["satisfied"] = satisfied
        return json.dumps(obj)

    def _agent(self, grid_shape, responses):
        agent = LLMAgent(simulation_type='wing', grid_shape=grid_shape,
                         api_key='test-key')
        agent._client = _make_mock_client(responses)
        return agent

    def test_satisfied_true_recorded(self):
        """A boolean satisfied=true is recorded as agent_satisfied=True."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        agent = self._agent(grid_shape, [self._wing_json(grid, satisfied=True)] * 2)
        agent.optimize(lambda p: float(np.sum(p > 0)), max_generations=2)
        for entry in agent.get_history():
            assert entry['agent_satisfied'] is True

    def test_satisfied_absent_records_none(self):
        """When the field is omitted, agent_satisfied is None (not False), and
        a missing field never breaks parsing."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        agent = self._agent(grid_shape, [self._wing_json(grid)] * 2)  # no key
        agent.optimize(lambda p: float(np.sum(p > 0)), max_generations=2)
        for entry in agent.get_history():
            assert entry['parse_success'] is True
            assert entry['agent_satisfied'] is None

    def test_satisfied_does_not_terminate_run(self):
        """satisfied=true on the first turn does NOT end the run early; the full
        fixed budget of iterations still executes."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        agent = self._agent(grid_shape, [self._wing_json(grid, satisfied=True)] * 4)
        agent.optimize(lambda p: float(np.sum(p > 0)), max_generations=4)
        assert len(agent.get_history()) == 4
        assert all(e['agent_satisfied'] is True for e in agent.get_history())

    def test_satisfied_lenient_parsing(self):
        """String/numeric truthy values are coerced; uninterpretable -> None."""
        grid_shape = (16, 32)
        grid = _make_wing_grid(*grid_shape)
        responses = [
            self._wing_json(grid, satisfied="true"),
            self._wing_json(grid, satisfied="no"),
            self._wing_json(grid, satisfied=1),
            self._wing_json(grid, satisfied="maybe"),
        ]
        agent = self._agent(grid_shape, responses)
        agent.optimize(lambda p: float(np.sum(p > 0)), max_generations=4)
        got = [e['agent_satisfied'] for e in agent.get_history()]
        assert got == [True, False, True, None]

    def test_parse_failure_records_none_satisfied(self):
        """On a parse failure (no design), agent_satisfied stays None."""
        grid_shape = (16, 32)
        agent = self._agent(grid_shape, ["not json"] * 3)  # 3 attempts, all fail
        agent.optimize(lambda p: float(np.sum(p > 0)), max_generations=1)
        entry = agent.get_history()[0]
        assert entry['parse_success'] is False
        assert entry['agent_satisfied'] is None
