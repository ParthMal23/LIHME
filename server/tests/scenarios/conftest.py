from dataclasses import replace

import pytest

from lihme.config import load_settings
from lihme.runtime.gate import RuntimeGate
from lihme.seed import default_seed_dir
from lihme.store.db import connect, migrate

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_settings(tmp_path_factory):
    pytest.importorskip("llama_cpp")
    base = load_settings(env={})
    if not (base.chat_model_path.exists() and base.embed_model_path.exists()):
        pytest.skip("GGUF models missing; run `lihme fetch-models`")
    tmp = tmp_path_factory.mktemp("replay")
    return replace(base, data_dir=tmp, db_path=tmp / "replay.db")


@pytest.fixture(scope="module")
def runtime(real_settings):
    from lihme.runtime import make_runtime

    return make_runtime(real_settings)


@pytest.fixture(scope="module")
def replayed(real_settings, runtime):
    """(db_path, ReplayReport): one full replay shared by every scenario in the module."""
    from lihme.replay import replay_seed

    conn = connect(real_settings.db_path)
    migrate(conn, None)
    conn.close()
    report = replay_seed(real_settings.db_path, runtime, RuntimeGate(), real_settings, default_seed_dir())
    return real_settings.db_path, report


@pytest.fixture(scope="module")
def replay_report(replayed):
    return replayed[1]


@pytest.fixture
def replay_db(replayed):
    conn = connect(replayed[0])
    yield conn
    conn.close()
