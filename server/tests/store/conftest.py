from functools import partial

import pytest

from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect, migrate


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    c.execute("INSERT INTO sessions(key, client) VALUES ('s1', 'test')")
    return c


@pytest.fixture
def embed():
    return partial(FakeRuntime().embed, kind="document")
