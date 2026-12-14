# OpenEnv Wordle env factory + shaped rewards (TRL examples/grpo_wordle shape).

from __future__ import annotations

import re

from textarena_env import TextArenaAction, TextArenaEnv

FEEDBACK = re.compile(r"Feedback:\n([A-Z ]+)\n([GYX ]+)")


def reward_win(environments, **kwargs) -> list[float]:
    return [1.0 + 0.5 * (1 - env.num_guesses / 6) if env.won else 0.0 for env in environments]


def reward_partial(environments, **kwargs) -> list[float]:
    return [0.0 if env.won else 0.1 * env.best_greens for env in environments]


def reward_invalid(environments, **kwargs) -> list[float]:
    return [-0.1 * env.invalid_moves for env in environments]


def make_wordle_factory(env_url: str, headers: dict[str, str] | None = None) -> type:
    """Return a no-arg WordleEnv class for TRL ``environment_factory``."""

    class WordleEnv:
        def __init__(self) -> None:
            self.client = TextArenaEnv(base_url=env_url, headers=headers).sync()

        def reset(self, **kwargs) -> str | None:
            # New client per game so Space WebSocket drops don't land mid-game.
            self.client.close()
            self.client = TextArenaEnv(base_url=env_url, headers=headers).sync()
            result = self.client.reset()
            self._last_full_feedback = result.observation.messages[0].content
            self.done = False
            self.won = False
            self.num_guesses = 0
            self.best_greens = 0
            self.invalid_moves = 0
            return self._last_full_feedback

        def guess(self, guess: str) -> str:
            """
            Make a guess in the Wordle environment.

            Args:
                guess: The guessed word, formatted as '[abcde]'

            Returns:
                The feedback message from the environment.
            """
            if self.done:
                raise ValueError("Game over.")
            result = self.client.step(TextArenaAction(message=guess))
            _full_feedback = result.observation.messages[0].content
            feedback = _full_feedback[len(self._last_full_feedback) :]
            self._last_full_feedback = _full_feedback
            if "invalid move" in feedback.lower():
                self.invalid_moves += 1
            else:
                self.num_guesses += 1
                match = FEEDBACK.search(feedback)
                if match:
                    self.best_greens = max(self.best_greens, match.group(2).count("G"))
                self.won = bool(result.done and (result.reward or 0) >= 1.0)
            self.done = bool(result.done)
            return feedback

    return WordleEnv
