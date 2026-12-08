"""Canonical thesis FHP game for the DREAM author-reference experiment.

The game parameters match the existing Deep CFR and SD-CFR FHP experiments.
They follow the released VR-Deep FHP definition. This is a deliberate game
adaptation from DREAM's bundled Flop3Holdem (whose flop increment is 200 and
whose flop permits an opening bet plus three raises).
"""
from __future__ import annotations

from types import MappingProxyType
import pyspiel

FHP_GAME_NAME = "FHP"
OPEN_SPIEL_GAME_NAME = "universal_poker"
FHP_GAME_PARAMETERS = MappingProxyType({
    "betting": "limit", "blind": "50 100", "raiseSize": "100 100",
    "firstPlayer": "1 2", "maxRaises": "3 3", "numRounds": 2,
    "numSuits": 4, "numRanks": 13, "numHoleCards": 2,
    "numBoardCards": "0 3", "numPlayers": 2,
})
VR_DEEP_FHP_SOURCE = MappingProxyType({
    "repository": "https://github.com/rpSebastian/DeepPDCFR",
    "commit": "9f156c9fcdac7f8c9bd0debf94c9432d222858d3",
    "class": "deeppdcfr.game.FHP",
})


def load_fhp_game():
    """Load the same two-player FHP rules used by the thesis comparators."""
    return pyspiel.load_game(OPEN_SPIEL_GAME_NAME, dict(FHP_GAME_PARAMETERS))


def serialisable_game_definition():
    return {"name": FHP_GAME_NAME, "open_spiel_game": OPEN_SPIEL_GAME_NAME,
            "parameters": dict(FHP_GAME_PARAMETERS), "source": dict(VR_DEEP_FHP_SOURCE)}
