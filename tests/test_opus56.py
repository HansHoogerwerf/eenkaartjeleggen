"""The Opus 5.6 simulator must agree with the real engine, card by card."""

import os
import random
import unittest
from unittest import mock

import numpy as np

import main
from klaverjas.constants import RANKS, SUITS
from model_players import registry

try:
    import torch
    from model_players import opus56_engine as E
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


class RandomPlayer(main.Player):
    log = None

    def choose_card(self, trick, trump):
        legal = self.legal_moves(trick, trump)
        card = RandomPlayer.rng.choice(legal)
        self.hand.remove(card)
        RandomPlayer.log.append((self.seat_idx, {str(c) for c in legal}, str(card)))
        return card

    def choose_trump(self, suit, forced):
        return RandomPlayer.rng.random() < 0.15

    def choose_forced_suit(self):
        return RandomPlayer.rng.choice(SUITS)


class ScriptedPlayer(RandomPlayer):
    """Plays its first legal card in the order of HANDS; South takes spades."""
    # South loses only the first trick (7-8-7-9, no points) and trumps the rest.
    HANDS = ["7♥ J♠ 9♠ A♠ 10♠ K♠ Q♠ 8♠", "8♥ 7♠ 7♦ 8♦ 10♥ J♥ Q♥ K♥",
             "7♣ 8♣ 9♣ 10♣ J♣ Q♣ K♣ A♣", "9♥ 9♦ 10♦ J♦ Q♦ K♦ A♦ A♥"]

    def choose_card(self, trick, trump):
        legal = self.legal_moves(trick, trump)
        card = min(legal, key=lambda c: self.HANDS[self.seat_idx].split().index(str(c)))
        self.hand.remove(card)
        RandomPlayer.log.append((self.seat_idx, {str(c) for c in legal}, str(card)))
        return card

    def choose_trump(self, suit, forced):
        return self.seat_idx == 0 and suit == "♠"

    def choose_forced_suit(self):
        return "♠"


@unittest.skipUnless(_TORCH_OK, "PyTorch not importable")
class SimulatorMatchesEngine(unittest.TestCase):
    def _round(self, seed, variant, player=RandomPlayer, first=None):
        rng = RandomPlayer.rng = random.Random(seed)
        RandomPlayer.log = []
        for k in ("AI_BID_DELAY", "AI_PLAY_DELAY", "TRICK_CLEAR_DELAY"):
            setattr(main, k, 0.0)
        game = main.KlaverjasGame(human_seats={}, log_fn=lambda *a, **k: None,
                                  game_seed=seed, rules_variant=variant)
        game.players = [player(str(i), i % 2, i) for i in range(4)]
        for p in game.players:
            p.rules_variant = variant
        first = rng.randrange(4) if first is None else first
        t0, t1, _, _ = game._play_round(first, seed + 1, (first + 3) % 4, 1)
        rec = game.replay_data["rounds"][-1]
        trump = SUITS.index(rec["trump"])
        order = E.suit_order(trump)
        card_id = {r + SUITS[s]: order.index(s) * 8 + i
                   for s in range(4) for i, r in enumerate(RANKS)}
        hands = torch.zeros(1, 4, 32, dtype=torch.bool)
        for s in range(4):
            for c in rec["hands"][str(s)]:
                hands[0, s, card_id[c]] = True
        t = lambda v: torch.tensor([v])
        st = E.State(hands, t(first), t(rec["declaring_player_idx"]), t(0), t(0), t(4),
                     t(variant == "amsterdam"))
        for seat, legal, card in RandomPlayer.log:
            self.assertEqual(int(st.actor[0]), seat)
            got = set(st.legal()[0].nonzero()[:, 0].tolist())
            self.assertEqual(got, {card_id[c] for c in legal}, (st.n, st.trick, st._table(), st.hands[0, seat].nonzero()[:, 0]))
            x, extra, _ = st.features()
            self.assertEqual((x.shape[1], extra.shape[1]), (E.PLAY_DIM, E.FULL_DIM - E.PLAY_DIM))
            # No inference may exclude a card that a seat really holds.
            self.assertFalse(bool((st.hands & ~st.poss).any()))
            st.step(t(card_id[card]))
        self.assertEqual(float(st.result()[0]), t0 - t1)
        return st

    def test_no_pit_after_losing_a_worthless_trick(self):
        def deal(deck, players, size):
            cards = {str(main.Card(s, r)): main.Card(s, r) for s in SUITS for r in RANKS}
            return [[cards[c] for c in hand.split()] for hand in ScriptedPlayer.HANDS]
        for variant in ("rotterdam", "amsterdam"):
            with mock.patch.object(main.Deck, "deal", deal):
                st = self._round(1, variant, ScriptedPlayer, first=0)
            self.assertEqual((st.pts[0].tolist(), st.taken[0].tolist()), ([162, 0], [7, 1]))
            # All points but no pit, and 20 roem (7-8-9) to the others.
            self.assertEqual(float(st.result()[0]), 162 - 20)

    def test_rotterdam(self):
        for seed in range(150):
            self._round(seed, "rotterdam")

    def test_amsterdam(self):
        for seed in range(150):
            self._round(seed, "amsterdam")



class LobbyPlayer(unittest.TestCase):
    def _make(self):
        return main.make_ai_player("AI", 0, 0, rng_seed=1, ai_strength="opus56")

    @unittest.skipUnless(_TORCH_OK, "PyTorch not importable")
    def test_plays_rounds_in_both_variants_off_the_main_thread(self):
        from concurrent.futures import ThreadPoolExecutor
        from model_players.opus56_player import Opus56Player
        with ThreadPoolExecutor(1) as pool, \
                mock.patch.dict(os.environ, {"OPUS56_WORLDS": "8"}), \
                mock.patch.multiple(main, AI_BID_DELAY=0.0, AI_PLAY_DELAY=0.0, TRICK_CLEAR_DELAY=0.0,
                                    _thread_offload=lambda fn: pool.submit(fn).result()):
            for variant in ("rotterdam", "amsterdam"):
                game = main.KlaverjasGame(human_seats={}, log_fn=lambda *a, **k: None, game_seed=5,
                                          ai_strength="opus56", rules_variant=variant)
                self.assertTrue(all(type(p) is Opus56Player for p in game.players))
                game._play_round(0, 5, 3, 1)
                self.assertTrue(all(not p.hand for p in game.players))

    @unittest.skipUnless(_TORCH_OK, "PyTorch not importable")
    def test_plays_on_without_a_single_valid_deal(self):
        from model_players.opus56_player import Opus56Player
        propose = Opus56Player._propose

        def none_valid(player):
            hands, logw = propose(player)
            return hands, np.full_like(logw, -np.inf)
        with mock.patch.object(Opus56Player, "_propose", none_valid), \
                mock.patch.multiple(main, AI_BID_DELAY=0.0, AI_PLAY_DELAY=0.0, TRICK_CLEAR_DELAY=0.0):
            game = main.KlaverjasGame(human_seats={}, log_fn=lambda *a, **k: None, game_seed=6,
                                      ai_strength="opus56")
            game._play_round(0, 6, 3, 1)
        self.assertTrue(all(not p.hand for p in game.players))

    def test_neural_takes_the_seat_when_the_network_is_missing(self):
        with mock.patch.dict(os.environ, {"OPUS56_MODEL_PATH": "models/no_such_file.pt"}), \
                self.assertLogs("model_players.registry", "ERROR"):
            self.assertIsInstance(self._make(), registry.NeuralMythosBidPlayer)


if __name__ == "__main__":
    unittest.main()
