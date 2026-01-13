import pytest
from src import clean_text


def test_lowercasing():
    assert clean_text("FREE WIN") == "free win"


def test_number_normalization():
    assert clean_text("Win 1000 now") == "win <num> now"


def test_punctuation_removal():
    assert clean_text("Hello!!! Are you ok??") == "hello are you ok"


def test_whitespace_normalization():
    assert clean_text("win    now   please") == "win now please"


def test_mixed_case():
    text = "FREE entry in 2 a wkly comp"
    expected = "free entry in <num> a wkly comp"
    assert clean_text(text) == expected


def test_non_string_input():
    with pytest.raises(TypeError):
        clean_text(123)
