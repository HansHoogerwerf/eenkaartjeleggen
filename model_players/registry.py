"""Register the model-written players as selectable web-app AI opponents.

Importing this module populates ``main.AI_PLAYER_FACTORIES`` so that the
``ai_strength`` keys offered by the web app resolve to drop-in player classes:

  * ``"opus"``   -> OpusPlayer
  * ``"neural"`` (shown as "Fable") -> PIMCNetPlayer: the neural net improved by net-rollout
    search for the early tricks (neural/pimc.py) + Mythos's endgame and
    bidder; NEURAL_SEARCH=0 gives the plain NeuralMythosBidPlayer (the net's
    own choice every trick, no search)
  * ``"opus56"`` (shown as "OpusV2") -> Opus56Player: self-taught networks +
    search; without PyTorch or its network file the ``neural`` player sits in
  * ``"mythos"`` -> MythosPlayer: no longer offered in the lobby, kept for
    tools; the ``neural`` player uses its bidder and endgame

The factories accept the keyword args that ``main.make_ai_player`` passes
(name, team, seat_idx, rng_seed, signal_profile) and adapt them to each
player's constructor.
"""

from __future__ import annotations

import logging
import os

import main
from model_players.opus_player import OpusPlayer
from model_players.mythos_player import MythosPlayer
from model_players.neural_mythos_player import NeuralMythosBidPlayer
from model_players.pimc_player import PIMCNetPlayer


def _make_opus(name, team, seat_idx, rng_seed=None, signal_profile=None):
    # OpusPlayer pins its own signal profile internally, so signal_profile is
    # accepted (for a uniform factory signature) but not forwarded.
    return OpusPlayer(name, team, seat_idx=seat_idx, rng_seed=rng_seed)


def _make_mythos(name, team, seat_idx, rng_seed=None, signal_profile="core"):
    return MythosPlayer(
        name, team, seat_idx=seat_idx, rng_seed=rng_seed,
        signal_profile=signal_profile or "core",
    )


def _neural_search_enabled() -> bool:
    return os.environ.get("NEURAL_SEARCH", "1").strip().lower() in ("1", "true", "yes", "on")


def _make_neural(name, team, seat_idx, rng_seed=None, signal_profile="core"):
    cls = PIMCNetPlayer if _neural_search_enabled() else NeuralMythosBidPlayer
    return cls(
        name, team, seat_idx=seat_idx, rng_seed=rng_seed,
        signal_profile=signal_profile or "core",
    )


def _make_opus56(name, team, seat_idx, rng_seed=None, signal_profile=None):
    try:
        from model_players.opus56_player import Opus56Player
        return Opus56Player(name, team, seat_idx=seat_idx, rng_seed=rng_seed)
    except (ImportError, OSError):  # no PyTorch, a blocked DLL, no network file
        logging.getLogger(__name__).exception("OpusV2 is unavailable; the neural player takes its seat")
        return _make_neural(name, team, seat_idx, rng_seed=rng_seed)


def preload() -> None:
    """Load the OpusV2 network ahead of the first game (best effort)."""
    _make_opus56("preload", 0, 0)


def register() -> None:
    """Idempotently register the drop-in players with the engine."""
    main.AI_PLAYER_FACTORIES["opus"] = _make_opus
    main.AI_PLAYER_FACTORIES["mythos"] = _make_mythos
    main.AI_PLAYER_FACTORIES["neural"] = _make_neural
    main.AI_PLAYER_FACTORIES["opus56"] = _make_opus56


# Register on import so a single `import model_players.registry` is enough.
register()
