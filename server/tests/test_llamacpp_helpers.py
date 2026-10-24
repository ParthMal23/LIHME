import math

import pytest

from lihme.runtime.base import JsonOutputError
from lihme.runtime.llamacpp import _check_schema, _normalise, _pool

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
}


def test_check_schema_ok():
    _check_schema({"answer": "yes"}, SCHEMA)


@pytest.mark.parametrize("obj", [{}, {"answer": "maybe"}, ["yes"], "yes", None])
def test_check_schema_rejects(obj):
    with pytest.raises(JsonOutputError):
        _check_schema(obj, SCHEMA)


def test_pool_flat_and_mean():
    assert _pool([1.0, 2.0]) == [1.0, 2.0]
    assert _pool([[1.0, 3.0], [3.0, 5.0]]) == [2.0, 4.0]


def test_normalise_unit_and_zero():
    v = _normalise([3.0, 4.0])
    assert math.isclose(sum(x * x for x in v), 1.0) and v == [0.6, 0.8]
    assert _normalise([0.0, 0.0]) == [0.0, 0.0]
