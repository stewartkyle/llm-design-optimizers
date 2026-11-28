"""
LLM Agent optimizer for iterative design refinement.

Two backends are supported through a single conversational loop:
- 'anthropic': Claude via the Anthropic SDK (default).
- 'openai': any OpenAI-compatible chat-completions endpoint via the OpenAI SDK,
  defaulting to OpenRouter (e.g. the open-weight gpt-oss models). This lets the
  thesis compare Claude against an open-source model on the identical harness --
  same prompts, parsing, feedback loop, and Pareto machinery; only the backend
  call differs. The same code path also reaches a self-hosted vLLM/Ollama server
  by pointing base_url at it.

The LLM agent operates in unrestricted mode -- for bridge it outputs filled
rectangles (coordinate-based shapes), for wing it outputs row strings.
The research hypothesis is that the model's domain knowledge lets it navigate
the search space without the hand-crafted parametric restrictions that GA
and SA need to perform well.
"""

import json
import os
import time
import numpy as np
from typing import Tuple, List, Dict, Any, Callable, Optional

from .base_optimizer import BaseOptimizer
from . import multi_objective as mo


class LLMAgent(BaseOptimizer):
    """
    LLM-based optimizer that uses an LLM (Claude, or an OpenAI-compatible model
    such as gpt-oss via OpenRouter) to iteratively design and refine solutions
    for physics simulations.

    For bridge: Claude outputs designs as JSON with filled rectangles
    (x1, y1, x2, y2, material). This avoids character-counting errors
    that LLMs make with long row strings.

    For wing: Claude outputs designs as JSON with row strings (one per
    row, each character is a pixel value).

    The agent receives evaluation feedback including fitness, detailed
    metrics, and ASCII visualization, then generates an improved version.
    """

    def __init__(self, simulation_type: str, grid_shape: Tuple[int, int],
                 model: str = 'claude-sonnet-4-6',
                 api_key: Optional[str] = None,
                 provider: str = 'anthropic',
                 base_url: Optional[str] = None,
                 reasoning_effort: Optional[str] = None,
                 max_tokens: Optional[int] = None,
                 temperature: float = 1.0,
                 simulation_config: Optional[Dict[str, Any]] = None,
                 metrics_fn: Optional[Callable[[], Dict[str, Any]]] = None,
                 multi_objective: bool = False,
                 objective_pair: str = 'load_cost',
                 archive_max_size: int = 100,
                 include_hints: bool = True,
                 random_seed: Optional[int] = None):
        """
        Initialize LLM Agent optimizer.

        Args:
            simulation_type: 'bridge' or 'wing'
            grid_shape: (height, width) tuple
            model: Model ID. For provider='anthropic' a Claude id (e.g.
                'claude-sonnet-4-6'); for provider='openai' an OpenRouter id
                (e.g. 'openai/gpt-oss-120b').
            api_key: API key. Falls back to ANTHROPIC_API_KEY (anthropic) or
                OPENROUTER_API_KEY / OPENAI_API_KEY (openai).
            provider: 'anthropic' (Claude via the Anthropic SDK) or 'openai'
                (any OpenAI-compatible endpoint via the OpenAI SDK; OpenRouter
                by default).
            base_url: OpenAI-compatible endpoint URL (openai provider only).
                Falls back to OPENROUTER_BASE_URL env var, then OpenRouter. Point
                this at a self-hosted vLLM/Ollama server to run a local model.
            reasoning_effort: 'low' | 'medium' | 'high' for reasoning models such
                as gpt-oss (openai provider only). None uses the model default.
            max_tokens: Completion token ceiling, applied to BOTH providers so
                neither model's visible JSON design is truncated. Defaults to
                16000. For reasoning models (gpt-oss) this budget is shared with
                the hidden reasoning tokens, so very large grids may need more.
            temperature: Sampling temperature, applied identically to both
                backends (default 1.0) so the comparison uses one pinned setting
                rather than each provider's own default.
            simulation_config: Problem geometry dict for prompts.
                Bridge: gap_start, gap_end, platform_height, deck_level, max_budget
                Wing: max_material_pixels, boundary_buffer, reynolds_number
            metrics_fn: Callable returning detailed metrics dict after each evaluation
            multi_objective: If True, evaluator returns a 2-element vector and
                the agent maintains a Pareto archive across iterations.
            objective_pair: 'load_cost' or 'load_wind' (bridge) or 'lift_drag'
                (wing) — used in the system prompt and feedback to describe the
                two objectives.
            archive_max_size: Maximum size of the Pareto archive in multi-objective mode.
            include_hints: If False, the system prompt omits its domain-hint block
                (STRUCTURAL TIPS for the bridge, PHYSICS TIPS for the wing). The
                prompt ablation of the thesis runs with this off.
            random_seed: Optional seed for reproducibility (not used by LLM, kept for interface)
        """
        super().__init__(simulation_type, grid_shape, random_seed)

        if provider not in ('anthropic', 'openai'):
            raise ValueError(
                f"provider must be 'anthropic' or 'openai', got '{provider}'")
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort

        if provider == 'anthropic':
            self.api_key = api_key or os.environ.get('ANTHROPIC_API_KEY')
            self.base_url: Optional[str] = None
            key_env = 'ANTHROPIC_API_KEY'
        else:  # OpenAI-compatible; OpenRouter by default
            self.api_key = (api_key or os.environ.get('OPENROUTER_API_KEY')
                            or os.environ.get('OPENAI_API_KEY'))
            self.base_url = (base_url or os.environ.get('OPENROUTER_BASE_URL')
                             or 'https://openrouter.ai/api/v1')
            key_env = 'OPENROUTER_API_KEY'

        if not self.api_key:
            raise ValueError(
                f"API key required: pass api_key or set {key_env} env var")

        # Same completion ceiling for BOTH providers so neither model's visible
        # JSON design is truncated -- an asymmetric cap would silently handicap
        # one model (e.g. a 4096 cap truncates Claude's full-grid wing output)
        # and bias the Claude-vs-open-source comparison. For reasoning models
        # (gpt-oss) this budget is SHARED with the hidden reasoning tokens, so
        # very large grids or high reasoning effort may need a larger value
        # passed explicitly; 16000 comfortably covers the Small/Medium grids the
        # LLM agent operates on.
        self.max_tokens = max_tokens or 16000
        # Sampling temperature, applied identically to both backends so the
        # comparison uses one pinned nominal setting rather than each provider's
        # default. Neither backend is bit-deterministic (MoE routing / batched
        # inference) and the API honors no seed -- random_seed is interface-only.
        self.temperature = temperature

        self.simulation_config = simulation_config or {}
        self.metrics_fn = metrics_fn

        # Build design mask for bridge to enforce forbidden platform regions.
        # Claude's shapes (or grid rows in the fallback format) can overlap the
        # left/right platforms; we zero those pixels before evaluation.
        self._design_mask = self._build_design_mask()

        # Lazy-init the client so import doesn't require the anthropic package
        self._client = None
        self._last_reasoning: Optional[str] = None  # gpt-oss chain-of-thought (set in _call_openai)
        self._last_finish_reason: Optional[str] = None  # per-call stop reason ('length'/'max_tokens' => truncation)

        # Conversation state -- grows unboundedly across iterations. For long
        # runs this could exceed the model's context window; consider pruning
        # or summarizing older turns if that becomes an issue.
        self._messages: List[Dict[str, str]] = []
        self._system_prompt: str = ''
        self._total_input_tokens = 0
        self._total_output_tokens = 0

        # Multi-objective state
        self.multi_objective = multi_objective
        self.objective_pair = objective_pair
        self.archive_max_size = archive_max_size
        self.include_hints = include_hints
        self.pareto_front: List[Tuple[np.ndarray, np.ndarray]] = []
        # Hypervolume reference point, frozen at first non-empty front so HV
        # values are comparable across iterations.
        self._hv_ref: Optional[np.ndarray] = None

    def _get_client(self):
        """Lazy-initialize the provider client (import deferred so neither SDK
        is required unless its backend is actually used).

        A bounded per-request ``timeout`` is set on both backends so a stalled
        call fails fast (then ``_retry`` retries it) instead of hanging. The
        OpenAI-compatible backend also gets ``max_retries=0``: OpenRouter can
        stall a gpt-oss request, and the SDK's own retry loop otherwise COMPOUNDS
        with ``_retry`` -- (3 _retry attempts) x (~3 SDK attempts) x (600s SDK
        default) is ~90 min of hang. With ``max_retries=0`` ``_retry`` is the
        single retry layer, bounding a persistent stall to ~3 x 300s. The
        Anthropic client keeps its default retries (they cover 529 overloads that
        ``_retry`` does not) but gains the same per-request timeout as insurance."""
        if self._client is None:
            if self.provider == 'anthropic':
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key,
                                                   timeout=300.0)
            else:
                import openai
                self._client = openai.OpenAI(api_key=self.api_key,
                                             base_url=self.base_url,
                                             timeout=300.0, max_retries=0)
        return self._client

    def optimize(self, evaluator: Callable[[np.ndarray], Any],
                 max_generations: int,
                 convergence_threshold: Optional[float] = None) -> Tuple[np.ndarray, float]:
        """
        Run LLM-based iterative optimization.

        Args:
            evaluator: Function that takes pixel array, returns fitness (-inf if invalid)
            max_generations: Maximum number of LLM iterations
            convergence_threshold: Stop if best fitness exceeds this value

        Returns:
            best_solution: Best pixel array found
            best_fitness: Fitness of best solution
        """
        start_time = time.time()
        height, width = self.grid_shape

        self._system_prompt = self._build_system_prompt()
        self._messages = []

        # Initial request
        self._messages.append({
            'role': 'user',
            'content': 'Generate your first design. Respond with JSON only.'
        })

        best_iteration: Optional[int] = None
        self.stopped_early_reason: Optional[str] = None
        self._transcript = []  # per-iteration prompts + raw responses + reasoning

        for iteration in range(1, max_generations + 1):
            self.generation = iteration

            # Call API with retry on parse failure
            pixel_array = None
            parse_success = False
            agent_satisfied: Optional[bool] = None
            iter_input_tokens = 0
            iter_output_tokens = 0
            iter_cache_read = 0
            iter_cache_creation = 0
            attempt_failure_causes = []
            attempt_finish_reasons = []
            iter_prompt = self._messages[-1]['content'] if self._messages else ''
            iter_responses = []

            for attempt in range(3):  # 1 initial + 2 correction retries
                try:
                    text, usage = self._call_api(self._messages)
                except Exception as e:
                    if not self._is_fatal_request_error(e):
                        raise
                    # A non-retryable request error -- e.g. the conversation grew
                    # past the model's context window (haiku's 200K window on the
                    # token-heavy wing grid). Retrying is futile and the
                    # conversation cannot continue, so end the run gracefully with
                    # the best design found so far instead of crashing the run.
                    self.stopped_early_reason = (
                        f"fatal API request error at iteration {iteration} "
                        f"(HTTP {getattr(e, 'status_code', '?')}): {type(e).__name__}"
                    )
                    print(f"[LLMAgent] stopping early -- {self.stopped_early_reason}",
                          flush=True)
                    break
                iter_input_tokens += usage.get('input_tokens', 0)
                iter_output_tokens += usage.get('output_tokens', 0)
                iter_cache_read += usage.get('cache_read_input_tokens', 0)
                iter_cache_creation += usage.get('cache_creation_input_tokens', 0)
                attempt_finish_reasons.append(self._last_finish_reason)
                iter_responses.append({'attempt': attempt + 1, 'response': text,
                                       'reasoning': self._last_reasoning,
                                       'finish_reason': self._last_finish_reason})

                parsed = self._parse_response(text)
                if parsed is not None:
                    pixel_array = parsed
                    parse_success = True
                    # Read the agent's optional self-assessment flag. Logged
                    # but never acted on -- the run always continues to its
                    # fixed budget, so this records WHEN the agent thinks it is
                    # done without changing what the experiment measures.
                    agent_satisfied = self._extract_satisfied(text)
                    # Record the successful assistant response
                    self._messages.append({'role': 'assistant', 'content': text})
                    break
                else:
                    # Append failed response
                    self._messages.append({'role': 'assistant', 'content': text})
                    # Record every failed attempt's cause (not only terminal
                    # failures) so retry depth and the full failure-mode
                    # breakdown are recoverable for the parse-reliability study.
                    error_reason = self._get_parse_error(text)
                    attempt_failure_causes.append(error_reason)
                    if attempt < 2:  # Only append correction if there's a next retry
                        if self.simulation_type == 'bridge':
                            fmt_hint = (
                                "Please output valid JSON with a 'shapes' array of rectangles, "
                                "each with x1, y1, x2, y2 (integers), and material (1 or 2)."
                            )
                        else:
                            fmt_hint = (
                                f"Please output valid JSON with a 'grid' field containing "
                                f"{height} strings of {width} characters each (only '0' or '1')."
                            )
                        correction = (
                            f"Your response could not be parsed. Error: {error_reason}. "
                            f"{fmt_hint}"
                        )
                        self._messages.append({'role': 'user', 'content': correction})

            self._transcript.append({'generation': iteration, 'prompt': iter_prompt,
                                     'responses': iter_responses})

            # A fatal request error ended the conversation this iteration: stop the
            # run here and return the best design so far (finalized normally by the
            # caller, so the run is recorded complete rather than crashed).
            if self.stopped_early_reason is not None:
                break

            n_attempts = attempt + 1
            self._total_input_tokens += iter_input_tokens
            self._total_output_tokens += iter_output_tokens

            # Apply design mask to clean up off-by-one character counting errors
            if parse_success and pixel_array is not None and self._design_mask is not None:
                pixel_array[~self._design_mask] = 0

            # Evaluate
            current_fitness = None
            current_objectives = None
            metrics = None
            if parse_success and pixel_array is not None:
                eval_result = evaluator(pixel_array)
                if self.multi_objective:
                    current_objectives = np.array(eval_result, dtype=float)
                    current_fitness = float(current_objectives[0])
                else:
                    current_fitness = float(eval_result)
                if self.metrics_fn is not None:
                    metrics = self.metrics_fn()

                # Update best (and Pareto archive in MO mode)
                if self.multi_objective:
                    self.pareto_front = mo.update_archive(
                        self.pareto_front, pixel_array, current_objectives,
                        max_size=self.archive_max_size)
                    # Track best-f1 as the scalar best for backwards compat
                    if not mo.is_invalid(current_objectives) and current_fitness > self.best_fitness:
                        self.best_fitness = current_fitness
                        self.best_solution = pixel_array.copy()
                        best_iteration = iteration
                else:
                    if current_fitness > self.best_fitness:
                        self.best_fitness = current_fitness
                        self.best_solution = pixel_array.copy()
                        best_iteration = iteration

            # On parse failure, classify the cause from the last attempt's text
            # (reusing _get_parse_error) so the comparison can tell apart a
            # truncation/empty-budget artifact -- "No valid JSON object found"
            # on an empty or cut-off response -- from a genuine model error like
            # wrong dimensions or invalid characters. Same for both providers.
            # Reuse the last failed attempt's cause (already computed in the
            # retry loop) so the scalar field and parse_failure_causes agree and
            # the JSON is not re-parsed; fall back defensively if the list is empty.
            parse_failure_cause = None if parse_success else (
                attempt_failure_causes[-1] if attempt_failure_causes
                else self._get_parse_error(text))

            # Record history
            record = {
                'generation': iteration,
                'best_fitness': float(self.best_fitness),
                'current_fitness': float(current_fitness) if current_fitness is not None else None,
                'model': self.model,
                'input_tokens': iter_input_tokens,
                'output_tokens': iter_output_tokens,
                'cache_read_input_tokens': iter_cache_read,
                'cache_creation_input_tokens': iter_cache_creation,
                'n_attempts': n_attempts,
                'parse_failure_causes': attempt_failure_causes,
                'finish_reasons': attempt_finish_reasons,
                'parse_success': parse_success,
                'parse_failure_cause': parse_failure_cause,
                'agent_satisfied': agent_satisfied,
                'time_elapsed': time.time() - start_time,
            }
            if self.multi_objective:
                front_F = np.array([obj for _, obj in self.pareto_front]) if self.pareto_front else np.empty((0, 2))
                # Freeze the hypervolume reference at the first non-empty
                # front so HV values are comparable across iterations.
                if self._hv_ref is None and len(front_F):
                    self._hv_ref = np.array([0.0, float(front_F[:, 1].min()) - 1.0])
                ref = self._hv_ref if self._hv_ref is not None else np.array([0.0, -1.0])
                record['pareto_size'] = len(self.pareto_front)
                record['hypervolume_2d'] = mo.hypervolume_2d(front_F, ref)
                record['pareto_front'] = [obj.tolist() for _, obj in self.pareto_front]
                if current_objectives is not None:
                    record['current_objectives'] = current_objectives.tolist()
            self.history.append(record)

            # Build and append feedback for next iteration
            if iteration < max_generations:
                feedback = self._build_feedback_message(
                    current_fitness, metrics, pixel_array,
                    iteration, max_generations, best_iteration,
                    current_objectives=current_objectives,
                )
                self._messages.append({'role': 'user', 'content': feedback})

            # Check convergence (single-objective only)
            if (not self.multi_objective and convergence_threshold is not None
                    and self.best_fitness >= convergence_threshold):
                break

        if self.best_solution is not None:
            return self.best_solution.copy(), self.best_fitness
        # No valid design was ever produced
        return np.zeros(self.grid_shape, dtype=np.int32), self.best_fitness

    def get_pareto_front(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return a copy of the current Pareto archive."""
        return [(sol.copy(), obj.copy()) for sol, obj in self.pareto_front]

    def get_run_config(self) -> Dict[str, Any]:
        """Resolved generation config for the run record (no API key).

        The UI merges this into run_metadata so the archive is self-describing:
        the actual provider, model, reasoning effort, completion ceiling, and
        sampling temperature each run used -- decision-relevant for the
        Claude-vs-open-source comparison and not otherwise recoverable from
        opt_params (max_tokens/temperature are resolved here, not in the UI).
        """
        return {
            'provider': self.provider,
            'model': self.model,
            'reasoning_effort': self.reasoning_effort,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'base_url': self.base_url,
            'include_hints': self.include_hints,
            'sampling': 'provider-default (no top_p/seed set; API honors no seed)',
        }

    # ------------------------------------------------------------------ #
    # System prompt
    # ------------------------------------------------------------------ #

    def _build_system_prompt(self) -> str:
        """Generate simulation-specific system prompt."""
        height, width = self.grid_shape
        if self.simulation_type == 'bridge':
            base = self._bridge_system_prompt(height, width)
        else:
            base = self._wing_system_prompt(height, width)
        if self.multi_objective:
            return base + '\n' + self._multi_objective_preamble()
        return base

    def _multi_objective_preamble(self) -> str:
        if self.objective_pair == 'load_cost':
            return (
                "MULTI-OBJECTIVE MODE (load + cost):\n"
                "You are optimizing TWO competing objectives:\n"
                "1. MAXIMIZE load capacity (the bridge's static traffic-load rating)\n"
                "2. MINIMIZE material cost (Material A=1, Material B=3 per pixel)\n"
                "Your goal is to explore the Pareto front: a heavy bridge that holds a lot, "
                "a light bridge that holds less, and points in between. Don't just push one objective.\n"
                "Each turn the feedback will show your current design's (load, cost) and the "
                "current Pareto archive's extremes so you can target specific regions of the front."
            )
        if self.objective_pair == 'lift_drag':
            return (
                "MULTI-OBJECTIVE MODE (lift + drag):\n"
                "You are optimizing TWO competing objectives:\n"
                "1. MAXIMIZE lift force (the vertical force, perpendicular to the flow)\n"
                "2. MINIMIZE drag force (the streamwise force, parallel to the flow)\n"
                "These conflict: a large, strongly-cambered wing at a high angle of attack makes "
                "lots of lift but also lots of drag, while a thin, streamlined wing has little drag "
                "but little lift. Explore the Pareto front -- high-lift designs, low-drag designs, "
                "and efficient points in between -- rather than pushing one objective. The "
                "lift-to-drag ratio (L/D) of each design is reported for reference.\n"
                "A wing that produces zero or negative lift is scored INVALID, so keep lift positive.\n"
                "Each turn the feedback will show your current design's (lift, drag) and the current "
                "Pareto archive's extremes so you can target specific regions of the front."
            )
        return (
            "MULTI-OBJECTIVE MODE (load + wind safety):\n"
            "You are optimizing TWO competing objectives:\n"
            "1. MAXIMIZE load capacity (static traffic-load rating)\n"
            "2. MAXIMIZE wind safety margin (1 - max_stress_ratio under wind loading; 0 = at yield, 1 = no stress)\n"
            "These often conflict: a tall slender bridge may carry traffic well but has lots of wind exposure.\n"
            "A squat thick bridge may dodge wind but waste material on load capacity.\n"
            "Explore the Pareto front rather than pushing one objective."
        )

    def _bridge_system_prompt(self, height: int, width: int) -> str:
        cfg = self.simulation_config
        gap_start = cfg.get('gap_start', int(width * 0.3))
        gap_end = cfg.get('gap_end', int(width * 0.7))
        platform_height = cfg.get('platform_height', int(height * 0.2))
        deck_level = cfg.get('deck_level', platform_height - 1)
        max_budget = cfg.get('max_budget', 200.0)

        # Domain hints (the prompt ablation runs without them).
        tips = (
            "STRUCTURAL TIPS:\n"
            "- Members must be at least 2-3 pixels thick to carry load (single-pixel-thick\n"
            "  spans have zero vertical stiffness and will score 0)\n"
            f"- A thick beam at deck level (row {deck_level}) spanning the full gap is a good baseline\n"
            "  -- add arch or truss elements below for reinforcement\n"
            "- Piers to ground (row 0) provide additional support\n"
            "\n"
        ) if self.include_hints else ""
        return (
            "You are an engineering optimizer designing a bridge to maximize load capacity.\n"
            "\n"
            f"GRID: {width} columns x {height} rows. Row 0 = bottom, row {height - 1} = top.\n"
            "\n"
            "GEOMETRY:\n"
            f"- Left platform (FORBIDDEN): columns 0 to {gap_start - 1}, rows 0 to {platform_height - 1}\n"
            f"- Right platform (FORBIDDEN): columns {gap_end} to {width - 1}, rows 0 to {platform_height - 1}\n"
            f"- Gap: columns {gap_start} to {gap_end - 1} (all rows available)\n"
            f"- Above platforms: rows {platform_height} to {height - 1} (all columns available)\n"
            f"- Deck level: row {deck_level} (flush with platform tops)\n"
            "- Ground: row 0 (available for pier foundations in gap)\n"
            "\n"
            "MATERIALS:\n"
            "- '0': Empty\n"
            "- '1': Material A (E=1.0, yield=1.0, cost=1.0)\n"
            "- '2': Material B (E=2.0, yield=2.0, cost=3.0)\n"
            "\n"
            "CONSTRAINTS:\n"
            f"- DO NOT place any material in the platform regions listed above as FORBIDDEN\n"
            f"- Bridge must connect both platforms: material must exist at column {gap_start}\n"
            f"  AND at column {gap_end - 1}, both within rows 0 to {platform_height - 1}\n"
            f"- Total material cost must not exceed {max_budget}\n"
            "\n"
            f"{tips}"
            "EVALUATION: A load travels across the bridge at deck level. Your score is the\n"
            "MINIMUM load capacity at any position. Higher is better. Invalid designs are\n"
            "rejected (they receive the worst possible score).\n"
            "\n"
            "OUTPUT FORMAT: Respond with JSON only, no other text.\n"
            "{\n"
            '  "reasoning": "Brief explanation of your design choices",\n'
            '  "satisfied": false,\n'
            '  "shapes": [\n'
            '    {"x1": col_start, "y1": row_start, "x2": col_end, "y2": row_end, "material": 1_or_2},\n'
            "    ...\n"
            "  ]\n"
            "}\n"
            "Each shape is a filled rectangle. x1,y1 = bottom-left corner, x2,y2 = top-right corner (inclusive).\n"
            f"Columns range from 0 to {width - 1}, rows from 0 to {height - 1}.\n"
            "Later shapes overwrite earlier ones. Use as many shapes as needed.\n"
            'The "satisfied" field is your own assessment: set it to true when you believe the '
            "current design is essentially final and further refinement is unlikely to improve "
            "its score, otherwise false."
        )

    def _wing_system_prompt(self, height: int, width: int) -> str:
        cfg = self.simulation_config
        max_material = cfg.get('max_material_pixels', int(0.3 * width * height))
        boundary_buffer = cfg.get('boundary_buffer', 2)
        reynolds = cfg.get('reynolds_number', 100.0)

        # Domain hints (the prompt ablation runs without them).
        tips = (
            "PHYSICS TIPS:\n"
            "- Lift comes from camber and/or angle of attack, not thickness: a symmetric\n"
            "  section at zero incidence produces essentially zero lift. Curve the section\n"
            "  upward (camber) and/or add a small nose-up incidence for positive lift\n"
            "- Place the wing roughly centered vertically, in the left-center of the grid\n"
            "- A rounded leading edge and tapered trailing edge, and streamlined (not blunt)\n"
            "  surfaces, reduce drag by limiting flow separation and narrowing the wake --\n"
            "  at this Reynolds number that dominates drag more than pixel-scale smoothness\n"
            "\n"
        ) if self.include_hints else ""
        return (
            "You are an aerodynamics optimizer designing a wing cross-section to maximize the\n"
            "lift-to-drag ratio (L/D) -- generating lift efficiently, with as little drag as possible.\n"
            "\n"
            f"GRID: {width} columns x {height} rows. Row 0 = bottom, row {height - 1} = top.\n"
            "\n"
            "FLOW: Uniform flow enters from the LEFT at a fixed velocity.\n"
            f"Reynolds number: {reynolds}\n"
            "\n"
            "MATERIALS:\n"
            "- '0': Air (empty)\n"
            "- '1': Solid material (wing body)\n"
            "\n"
            "CONSTRAINTS:\n"
            f"- Maximum material pixels: {max_material}\n"
            f"- Boundary buffer: no material within {boundary_buffer} pixels of any grid edge\n"
            "- Wing must be a single connected region (no disconnected pieces)\n"
            "\n"
            "EVALUATION: Fluid simulation measures lift and drag on the wing. Your score is the\n"
            "lift-to-drag ratio (L/D = lift / drag). Higher is better. A valid wing can still\n"
            "score negative (negative lift is downforce) -- that is a poor but valid design, not\n"
            "an invalid one. Structurally invalid designs (disconnected, too much material,\n"
            "boundary violation) are reported as INVALID.\n"
            "\n"
            f"{tips}"
            "OUTPUT FORMAT: Respond with JSON only, no other text.\n"
            "{\n"
            '  "reasoning": "Brief explanation of your design choices",\n'
            '  "satisfied": false,\n'
            '  "grid": ["row0_string", "row1_string", ...]\n'
            "}\n"
            f"Each row string must be exactly {width} characters of '0' or '1'.\n"
            f"The array must contain exactly {height} rows. Row 0 (first element) = bottom of grid.\n"
            'The "satisfied" field is your own assessment: set it to true when you believe the '
            "current design is essentially final and further refinement is unlikely to improve "
            "its score, otherwise false."
        )

    # ------------------------------------------------------------------ #
    # Feedback message
    # ------------------------------------------------------------------ #

    def _build_feedback_message(self, fitness, metrics, pixel_array,
                                iteration, max_iterations, best_iteration,
                                current_objectives=None) -> str:
        """Format evaluation results as a feedback message for the next turn."""
        parts = [f"ITERATION {iteration} of {max_iterations}\n"]

        if self.multi_objective:
            return self._build_feedback_multi_objective(
                parts, current_objectives, pixel_array, metrics)

        # Validity is authoritative from the metrics ('valid': False with a
        # reason); fall back to the non-finite invalid sentinel (-inf) only when
        # no metrics are available. This matters for the wing L/D objective: a
        # structurally VALID wing can score a negative fitness (negative lift ->
        # negative L/D), which is a poor-but-valid score, not an invalid design,
        # and must not be mislabeled "INVALID". (For the lift+drag Pareto pair,
        # by contrast, non-positive lift IS treated as invalid -- a deliberate
        # asymmetry: the scalar landscape stays smooth, the Pareto front stays
        # clean. See WingLiftDragEvaluator.)
        if metrics is not None:
            design_invalid = not metrics.get('valid', True)
        else:
            design_invalid = fitness is not None and not np.isfinite(fitness)

        if fitness is None:
            parts.append("PARSE FAILURE: Could not evaluate your design.\n")
        elif design_invalid:
            reason = metrics.get('reason', 'Unknown') if metrics else 'Unknown'
            best_str = "none yet" if best_iteration is None else f"{self.best_fitness:.4f} (iteration {best_iteration})"
            parts.append(f"YOUR SCORE: {fitness:.4f}  |  BEST SO FAR: {best_str}")
            parts.append(f"INVALID DESIGN: {reason}\n")
        else:
            best_str = "none yet" if best_iteration is None else f"{self.best_fitness:.4f} (iteration {best_iteration})"
            parts.append(f"YOUR SCORE: {fitness:.4f}  |  BEST SO FAR: {best_str}")

            if metrics and metrics.get('valid', True):
                if self.simulation_type == 'bridge':
                    crit = metrics.get('critical_position')
                    ratio = metrics.get('stress_ratio', 0)
                    cost = metrics.get('total_cost', 0)
                    budget = self.simulation_config.get('max_budget', 0)
                    parts.append(f"Critical position: column {crit} (weakest point)")
                    parts.append(f"Max stress ratio: {ratio:.2f} (1.0 = failure)")
                    parts.append(f"Material cost: {cost:.1f} / {budget:.1f}")
                else:
                    lift = metrics.get('lift_force', 0)
                    drag = metrics.get('drag_force', 0)
                    ld = metrics.get('lift_to_drag_ratio', 0)
                    pixels = metrics.get('obstacle_pixels', 0)
                    parts.append(f"Lift: {lift:.4f}  Drag: {drag:.4f}  L/D: {ld:.2f}")
                    parts.append(f"Material pixels: {pixels}")

        if pixel_array is not None:
            parts.append(f"\nYOUR DESIGN:\n{self._grid_to_ascii(pixel_array)}")

        parts.append("\nGenerate an improved design. Respond with JSON only.")
        return '\n'.join(parts)

    def _build_feedback_multi_objective(self, parts, current_objectives,
                                        pixel_array, metrics) -> str:
        """Multi-objective feedback: include both objective values and a
        Pareto-archive summary so Claude can target the front."""
        # Per-pair display config: axis labels, and whether the second axis is
        # stored negated (maximize-all convention) so we flip its sign for the
        # human-facing value. load_cost: -cost; lift_drag: -drag; load_wind: raw.
        if self.objective_pair == 'load_cost':
            labels, f2_negated = ('load', 'cost'), True
        elif self.objective_pair == 'lift_drag':
            labels, f2_negated = ('lift', 'drag'), True
        else:  # load_wind
            labels, f2_negated = ('load', 'wind_safety'), False

        # Order matters: mo.is_invalid indexes objectives[0] and would crash on None.
        if current_objectives is None:
            parts.append("PARSE FAILURE: Could not evaluate your design.")
        elif mo.is_invalid(current_objectives):
            if metrics and not metrics.get('valid', True):
                reason = metrics.get('reason', 'Unknown')
            elif self.objective_pair == 'lift_drag' and metrics:
                # Structurally VALID wing, but non-positive lift -> excluded from
                # the lift-maximizing front (WingLiftDragEvaluator). Surface the
                # measured lift and the cause so the agent gets a corrective
                # signal instead of a bare "Unknown".
                reason = (f"non-positive lift ({metrics.get('lift_force', 0.0):.4f}); "
                          f"generate positive lift to enter the front")
            else:
                reason = 'non-positive primary objective (no load/lift generated)'
            parts.append(f"INVALID DESIGN: {reason}")
        else:
            f1, f2 = float(current_objectives[0]), float(current_objectives[1])
            f2_display = -f2 if f2_negated else f2
            parts.append(f"This iteration: {labels[0]}={f1:.3f}, {labels[1]}={f2_display:.3f}")

        # Archive summary
        ext = mo.archive_extremes(self.pareto_front)
        if ext['size'] == 0:
            parts.append("Pareto archive: empty so far.")
        else:
            max_f1 = ext['max_f1']
            max_f2 = ext['max_f2']
            # When f2 is stored negated, the archive's max_f2 is the least raw
            # value (e.g. least cost / least drag); report it as a minimum.
            f2_summary = (f"min {labels[1]}={-max_f2:.3f}" if f2_negated
                          else f"max {labels[1]}={max_f2:.3f}")
            parts.append(
                f"Pareto archive size {ext['size']}. Extremes: "
                f"max {labels[0]}={max_f1:.3f}, {f2_summary}."
            )

        parts.append("Goal: explore trade-offs and push the Pareto front, not just one corner.")

        if pixel_array is not None:
            parts.append(f"\nYOUR DESIGN:\n{self._grid_to_ascii(pixel_array)}")
        parts.append("\nGenerate an improved design. Respond with JSON only.")
        return '\n'.join(parts)

    # ------------------------------------------------------------------ #
    # Response parsing
    # ------------------------------------------------------------------ #

    def _parse_response(self, response_text: str) -> Optional[np.ndarray]:
        """
        Extract grid from Claude's JSON response.

        Supports two formats:
        - "shapes": list of filled rectangles (preferred for bridge)
        - "grid": list of row strings (used for wing)

        Returns numpy array or None if parsing fails.
        """
        data = self._extract_json(response_text)
        if data is None:
            return None

        # Try shapes format first (bridge), then grid format (wing/fallback)
        if 'shapes' in data:
            return self._parse_shapes(data['shapes'])
        elif 'grid' in data:
            return self._parse_grid(data['grid'])
        return None

    def _extract_satisfied(self, response_text: str) -> Optional[bool]:
        """Read the agent's optional self-assessment flag from its JSON response.

        Returns True/False when the model included a boolean (or boolean-like)
        'satisfied' field, else None (field absent or uninterpretable). This is
        the "log-but-don't-terminate" signal: it records when the agent judges
        its design essentially final, but is never used to end the run early --
        the fixed iteration budget is preserved so the LLM stays comparable to
        the fixed-budget metaheuristics. A missing field never affects parsing.
        """
        data = self._extract_json(response_text)
        if not isinstance(data, dict) or 'satisfied' not in data:
            return None
        val = data['satisfied']
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ('true', 'yes', '1'):
                return True
            if s in ('false', 'no', '0'):
                return False
        return None

    def _extract_json(self, response_text: str) -> Optional[dict]:
        """Extract JSON object from response text, handling code fences."""
        text = response_text.strip()
        if '```' in text:
            parts = text.split('```')
            for part in parts[1::2]:
                part = part.strip()
                if part.startswith('json'):
                    part = part[4:].strip()
                if '{' in part:
                    text = part
                    break

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find('{')
            end = text.rfind('}')
            if start == -1 or end == -1:
                return None
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None

    def _parse_shapes(self, shapes) -> Optional[np.ndarray]:
        """Parse list of filled rectangles into pixel array."""
        height, width = self.grid_shape
        if not isinstance(shapes, list) or len(shapes) == 0:
            return None

        valid_materials = {1, 2} if self.simulation_type == 'bridge' else {1}
        grid = np.zeros((height, width), dtype=np.int32)

        for shape in shapes:
            if not isinstance(shape, dict):
                return None
            try:
                x1 = int(shape['x1'])
                y1 = int(shape['y1'])
                x2 = int(shape['x2'])
                y2 = int(shape['y2'])
                material = int(shape.get('material', 1))
            except (KeyError, TypeError, ValueError):
                return None

            if material not in valid_materials:
                return None

            # Clamp to grid bounds
            x1 = max(0, min(width - 1, x1))
            x2 = max(0, min(width - 1, x2))
            y1 = max(0, min(height - 1, y1))
            y2 = max(0, min(height - 1, y2))

            # Accept either corner ordering: an LLM that swaps bottom-left
            # and top-right should still get the rectangle drawn.
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)

            grid[y1:y2 + 1, x1:x2 + 1] = material

        return grid

    def _parse_grid(self, grid_rows) -> Optional[np.ndarray]:
        """Parse list of row strings into pixel array."""
        height, width = self.grid_shape
        if not isinstance(grid_rows, list) or len(grid_rows) != height:
            return None

        valid_chars = {'0', '1', '2'} if self.simulation_type == 'bridge' else {'0', '1'}

        try:
            rows = []
            for row_str in grid_rows:
                if not isinstance(row_str, str) or len(row_str) != width:
                    return None
                if not all(c in valid_chars for c in row_str):
                    return None
                rows.append([int(c) for c in row_str])
            return np.array(rows, dtype=np.int32)
        except (ValueError, TypeError):
            return None

    def _get_parse_error(self, response_text: str) -> str:
        """Describe why parsing failed (for correction messages)."""
        height, width = self.grid_shape

        data = self._extract_json(response_text)
        if data is None:
            return "No valid JSON object found in response"

        if 'shapes' in data:
            shapes = data['shapes']
            if not isinstance(shapes, list) or len(shapes) == 0:
                return "'shapes' must be a non-empty array of rectangle objects"
            for i, s in enumerate(shapes):
                if not isinstance(s, dict):
                    return f"Shape {i} is not an object"
                for key in ('x1', 'y1', 'x2', 'y2'):
                    if key not in s:
                        return f"Shape {i} missing '{key}' field"
                mat = s.get('material', 1)
                if mat not in (1, 2):
                    return f"Shape {i} has invalid material {mat} (must be 1 or 2)"
            return "Unknown shapes parse error"

        if 'grid' in data:
            grid_rows = data['grid']
            if not isinstance(grid_rows, list):
                return "'grid' must be an array of strings"
            if len(grid_rows) != height:
                return f"Expected {height} rows, got {len(grid_rows)}"

            valid_chars = {'0', '1', '2'} if self.simulation_type == 'bridge' else {'0', '1'}
            for i, row_str in enumerate(grid_rows):
                if not isinstance(row_str, str):
                    return f"Row {i} is not a string"
                if len(row_str) != width:
                    return f"Row {i} has {len(row_str)} chars, expected {width}"
                bad = set(row_str) - valid_chars
                if bad:
                    return f"Row {i} contains invalid characters: {bad}"
            return "Unknown grid parse error"

        return "JSON must contain either 'shapes' or 'grid' field"

    # ------------------------------------------------------------------ #
    # ASCII visualization
    # ------------------------------------------------------------------ #

    def _grid_to_ascii(self, pixel_array: np.ndarray) -> str:
        """
        Convert pixel array to ASCII art for feedback.

        '.' = empty, '#' = material A (or wing material), '@' = material B
        Rows are printed top-to-bottom (last row first) so the visual
        orientation matches the coordinate system (y-up).
        """
        char_map = {0: '.', 1: '#', 2: '@'}
        lines = []
        # Iterate from top row to bottom for visual display
        for y in range(pixel_array.shape[0] - 1, -1, -1):
            line = ''.join(char_map.get(int(v), '?') for v in pixel_array[y])
            lines.append(line)
        return '\n'.join(lines)

    # ------------------------------------------------------------------ #
    # API call
    # ------------------------------------------------------------------ #

    def write_conversation(self, path) -> None:
        """Persist the full per-iteration transcript to a JSON file: for each
        iteration, the prompt the model saw and every attempt's raw response (which
        carries the JSON 'reasoning' field) plus the gpt-oss chain-of-thought
        (message.reasoning) where present. Kept OUT of run_metadata.json so the Run
        Browser stays light -- this is the retained record of the LLM's reasoning on
        an (expensive) run."""
        with open(path, 'w') as f:
            json.dump({
                'provider': self.provider, 'model': self.model,
                'reasoning_effort': self.reasoning_effort,
                'system_prompt': getattr(self, '_system_prompt', None),
                'stopped_early_reason': getattr(self, 'stopped_early_reason', None),
                'iterations': getattr(self, '_transcript', []),
            }, f, indent=1)

    def _call_api(self, messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
        """
        Call the configured provider and return (response_text, usage_dict).

        Dispatches to the Anthropic or OpenAI-compatible backend. The signature
        is stable -- the demo's RateLimitedLLMAgent subclass wraps this method.
        """
        if self.provider == 'anthropic':
            return self._call_anthropic(messages)
        return self._call_openai(messages)

    @staticmethod
    def _is_fatal_request_error(e: Exception) -> bool:
        """True for a non-retryable request-level API error (HTTP 400/413/422): the
        conversation exceeded the model's context window, or the request is too
        large. Both the Anthropic and OpenAI SDKs expose ``status_code`` on their
        APIStatusError subclasses, so this is provider-agnostic. Such errors never
        succeed on retry and mean the conversation cannot continue, so the optimize
        loop ends gracefully rather than propagating an uncaught crash."""
        return getattr(e, 'status_code', None) in (400, 413, 422)

    def _retry(self, fn: Callable[[], Any], retryable: Tuple[type, ...]) -> Any:
        """Call fn() with up to 3 attempts and exponential backoff on the given
        retryable (transient) exception types. Shared by both backends; only the
        retryable exception set differs between them."""
        last_error: Optional[Exception] = None
        for attempt in range(3):  # up to 3 attempts
            try:
                return fn()
            except retryable as e:
                last_error = e
                if attempt < 2:
                    time.sleep(2 ** attempt)
        if last_error is None:
            raise RuntimeError('API retry loop exited without success or error')
        raise last_error

    def _call_anthropic(self, messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
        """
        Call the Anthropic API with retry logic for transient errors.

        Uses prompt caching: the static system prompt and the conversation
        prefix (up through the last user message) are marked as cache
        breakpoints so subsequent iterations within an optimize() run
        re-use the cached context instead of paying for it each turn.
        """
        import anthropic

        client = self._get_client()

        # System prompt is static for an optimize() run -- cache it.
        system_blocks = [{
            'type': 'text',
            'text': self._system_prompt,
            'cache_control': {'type': 'ephemeral'},
        }]

        # Mark the last message as a cache breakpoint. The last message at
        # call sites is always a user message (initial / correction / feedback);
        # marking it caches the entire prefix and the breakpoint moves
        # forward as the conversation grows.
        api_messages: List[Dict[str, Any]] = list(messages)
        if api_messages:
            last = api_messages[-1]
            api_messages[-1] = {
                'role': last['role'],
                'content': [{
                    'type': 'text',
                    'text': last['content'],
                    'cache_control': {'type': 'ephemeral'},
                }],
            }

        response = self._retry(
            lambda: client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                # temperature is intentionally NOT sent: newer Claude models
                # (Opus 4.8/4.7, Sonnet 5, Fable 5) reject an explicit temperature
                # with a 400. 1.0 is the API default, so omitting it preserves the
                # pinned value (self.temperature is still recorded in get_run_config)
                # while staying compatible across all Claude model generations.
                # Run Claude WITHOUT extended thinking -- a fair-comparison
                # condition vs the no-thinking baseline (see optimizers/CLAUDE.md).
                # Newer models (e.g. Sonnet 5) otherwise default to ADAPTIVE
                # thinking when 'thinking' is omitted, which prepends a thinking
                # block (so the answer is no longer content[0]) and bills thinking
                # as output tokens (~8x cost, plus parse-retry churn).
                thinking={'type': 'disabled'},
                system=system_blocks,  # type: ignore[arg-type]
                messages=api_messages,  # type: ignore[arg-type]
            ),
            (anthropic.APIConnectionError, anthropic.APITimeoutError,
             anthropic.RateLimitError, anthropic.InternalServerError),
        )

        # Concatenate the text block(s) only. A thinking (or other) block can
        # precede the answer, so content[0] is not reliable; skip any block whose
        # type is explicitly non-text and keep those carrying .text (real text
        # blocks have type='text'; simple stubs may omit type entirely).
        texts = []
        for b in (response.content or []):
            btype = getattr(b, 'type', None)
            if btype is not None and btype != 'text':
                continue
            bt = getattr(b, 'text', None)
            if bt:
                texts.append(bt)
        text = ''.join(texts)
        # stop_reason == 'max_tokens' flags a truncated completion (the full-grid
        # wing risk); recorded per attempt for the parse-reliability analysis.
        self._last_finish_reason = getattr(response, 'stop_reason', None)
        usage = {
            'input_tokens': response.usage.input_tokens,
            'output_tokens': response.usage.output_tokens,
            # Prompt caching bills/counts the cached prefix separately, so
            # input_tokens alone is just the uncached delta. Capture both cache
            # tiers (absent on a no-cache turn) for complete cross-provider
            # token and cost accounting.
            'cache_read_input_tokens': getattr(response.usage, 'cache_read_input_tokens', 0) or 0,
            'cache_creation_input_tokens': getattr(response.usage, 'cache_creation_input_tokens', 0) or 0,
        }
        return text, usage

    def _call_openai(self, messages: List[Dict[str, str]]) -> Tuple[str, Dict[str, int]]:
        """
        Call an OpenAI-compatible chat-completions endpoint (OpenRouter by
        default) with retry logic for transient errors.

        The Anthropic-only system parameter and prompt-cache blocks have no
        portable equivalent here: the system prompt becomes the first message
        and the conversation is sent as plain text. For reasoning models such
        as gpt-oss the chain-of-thought is returned in a separate
        message.reasoning field, so message.content holds only the final JSON.
        """
        import openai

        client = self._get_client()

        api_messages: List[Dict[str, Any]] = [
            {'role': 'system', 'content': self._system_prompt}
        ]
        api_messages.extend(messages)

        kwargs: Dict[str, Any] = {
            'model': self.model,
            'max_tokens': self.max_tokens,
            'temperature': self.temperature,
            'messages': api_messages,
        }
        if self.reasoning_effort:
            # OpenRouter documents the nested reasoning object passed through
            # extra_body (the top-level reasoning_effort kwarg is undocumented
            # for this path). gpt-oss honors 'low' | 'medium' | 'high'.
            kwargs['extra_body'] = {'reasoning': {'effort': self.reasoning_effort}}

        response = self._retry(
            lambda: client.chat.completions.create(**kwargs),
            (openai.APIConnectionError, openai.APITimeoutError,
             openai.RateLimitError, openai.InternalServerError),
        )

        # message.content can be None (e.g. a pure-reasoning turn); treat that
        # as an empty response so it routes through the parse-failure path.
        choice = response.choices[0] if response.choices else None
        text = (choice.message.content or '') if choice is not None else ''
        # gpt-oss returns its chain-of-thought here, separate from content; retain
        # it for the conversation log (Claude's path leaves this None -- thinking is
        # disabled, so its only reasoning is the JSON 'reasoning' field in `text`).
        self._last_reasoning = getattr(choice.message, 'reasoning', None) if choice is not None else None
        # finish_reason == 'length' flags a truncated completion (gpt-oss reasoning
        # can exhaust the shared max_tokens budget before emitting the JSON design);
        # recorded per attempt so the analysis distinguishes a real truncation from
        # an empty-content model quirk (finish_reason == 'stop', content None).
        self._last_finish_reason = getattr(choice, 'finish_reason', None) if choice is not None else None
        usage_obj = response.usage
        usage = {
            'input_tokens': (getattr(usage_obj, 'prompt_tokens', 0) or 0) if usage_obj else 0,
            'output_tokens': (getattr(usage_obj, 'completion_tokens', 0) or 0) if usage_obj else 0,
            # No prompt-cache discount on this path: the full prompt is billed as
            # prompt_tokens every turn. Keep the keys present (zero) so history
            # records share one schema across providers.
            'cache_read_input_tokens': 0,
            'cache_creation_input_tokens': 0,
        }
        return text, usage

    # ------------------------------------------------------------------ #
    # Design mask
    # ------------------------------------------------------------------ #

    def _build_design_mask(self) -> Optional[np.ndarray]:
        """
        Build a mask of valid pixel positions for bridge designs.

        Returns boolean array where True = material allowed, or None for wing
        (no forbidden regions enforced at this level).
        """
        if self.simulation_type != 'bridge':
            return None

        cfg = self.simulation_config
        gap_start = cfg.get('gap_start')
        gap_end = cfg.get('gap_end')
        platform_height = cfg.get('platform_height')
        if gap_start is None or gap_end is None or platform_height is None:
            return None

        height, width = self.grid_shape
        mask = np.ones((height, width), dtype=bool)
        mask[:platform_height, :gap_start] = False
        mask[:platform_height, gap_end:] = False
        return mask

    # ------------------------------------------------------------------ #
    # State management
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Reset optimizer to initial state."""
        super().reset()
        self._messages = []
        self._system_prompt = ''
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self.pareto_front = []
        self._hv_ref = None
