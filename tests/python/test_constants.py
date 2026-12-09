"""
Test that the shared constants stay in sync with the dataclasses they name
"""

from dataclasses import fields

from atom.data.constants import TOP_TIME, TOP_MTOT, TOP_T, TOP_X, TOP_Y, TOP_Z, TOP_U, TOP_V, TOP_W
from atom.data.data_group import TopLevelDropletState

def test_top_level_names_match_fields():
    assert {TOP_TIME, TOP_MTOT, TOP_T, TOP_X, TOP_Y, TOP_Z, TOP_U, TOP_V, TOP_W} == {field.name for field in fields(TopLevelDropletState)}
