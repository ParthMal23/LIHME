from lihme.replay import match_facts

KEY = [
    {"entity": "user", "attribute": "city", "value": "Pune", "value_type": "text", "status": "active"},
    {"entity": "mother", "attribute": "name", "value": "Meera Mehta", "value_type": "text", "status": "active"},
    {"entity": "user", "attribute": "city", "value": "Indore", "value_type": "text", "status": "retired"},
]


def test_triples_canonicalized_on_both_sides():
    rep = match_facts(KEY, [("User", "City", "pune", "text"), ("Mom", "Name", "Meera Mehta", "text")])
    assert (rep.matched, rep.expected, rep.missing, rep.extra) == (2, 2, (), ())


def test_extras_do_not_count_against_score():
    rep = match_facts(KEY, [("user", "city", "Pune", "text"), ("mother", "name", "Meera Mehta", "text"),
                            ("user", "hobby", "chess", "text")])
    assert rep.score == 1.0 and rep.extra == ("user/hobby/chess",)


def test_missing_and_retired_key_facts_are_not_expected():
    rep = match_facts(KEY, [("user", "city", "Indore", "text")])  # only the retired value present
    assert rep.matched == 0 and rep.expected == 2
    assert rep.missing == ("mother/name/meera_mehta", "user/city/pune")
