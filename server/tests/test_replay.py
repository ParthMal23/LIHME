from lihme.replay import match_facts, values_match

KEY = [
    {"entity": "user", "attribute": "city", "value": "Pune", "value_type": "text", "status": "active"},
    {"entity": "mother", "attribute": "name", "value": "Meera Mehta", "value_type": "text", "status": "active"},
    {"entity": "user", "attribute": "city", "value": "Indore", "value_type": "text", "status": "retired"},
]


def test_entities_canonicalized_and_labels_free():
    rep = match_facts(KEY, [("User", "home_town", "pune", "text"), ("Mom", "Name", "Meera Mehta", "text")])
    assert (rep.matched, rep.expected, rep.label_agreement, rep.missing, rep.extra) == (2, 2, 1, (), ())


def test_extras_do_not_count_against_score():
    rep = match_facts(KEY, [("user", "city", "Pune", "text"), ("mother", "name", "Meera Mehta", "text"),
                            ("user", "hobby", "chess", "text")])
    assert rep.score == 1.0 and rep.extra == ("user/hobby/chess",)
    assert rep.label_agreement == 2


def test_missing_and_retired_key_facts_are_not_expected():
    rep = match_facts(KEY, [("user", "city", "Indore", "text")])  # only the retired value present
    assert rep.matched == 0 and rep.expected == 2
    assert rep.missing == ("mother/name/meera_mehta", "user/city/pune")


def test_entity_must_agree():
    assert match_facts(KEY, [("sister", "city", "Pune", "text")]).matched == 0


def test_each_db_fact_matches_at_most_one_key_fact():
    key = [{"entity": "user", "attribute": "hobby", "value": "reading novels", "status": "active"},
           {"entity": "user", "attribute": "hobby", "value": "reading", "status": "active"}]
    rep = match_facts(key, [("user", "pastime", "reading", "text")])
    assert rep.matched == 1 and rep.missing == ("user/hobby/reading_novels",)  # best pair wins


def test_values_match_rules():
    assert values_match("Kestrel Labs", "kestrel_labs")
    assert values_match("B.Tech in Computer Science", "computer_science")  # 2/3 content words
    assert not values_match("toy language compiler", "compiler")  # 1/3
    assert values_match("21", "21_years")  # numbers equal
    assert not values_match("8.1", "8.4")
    assert values_match("2004-08-12", "12 August 2004")  # dates normalised
    assert not values_match("Pune", "Indore")


def test_person_key_scores_by_relation():
    key = [{"entity": "friend", "attribute": "name", "value": "Kabir", "status": "active"}]
    assert match_facts(key, [("friend:kabir", "name", "kabir", "text")]).matched == 1
