from lihme.store.profile import get_profile, latest_profile, save_profile_version


def test_latest_profile_none_on_empty(conn):
    assert latest_profile(conn) is None


def test_save_and_get(conn):
    a = save_profile_version(conn, "v1", 3, [1, 2])
    b = save_profile_version(conn, "v2", 4, [])
    assert latest_profile(conn).id == b
    assert get_profile(conn, a).fact_ids == (1, 2)
