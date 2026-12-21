import pytest

from flute.protocol import extract_json


def test_extract_from_code_fence():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_with_prose_and_braces_in_strings():
    assert extract_json('Sure! {"a": "x}y", "b": {"c": 2}} done') == {"a": "x}y", "b": {"c": 2}}


def test_skips_invalid_object_and_finds_next():
    assert extract_json('{bad} then {"ok": true}') == {"ok": True}


def test_no_json_raises():
    with pytest.raises(ValueError):
        extract_json("no json here")
