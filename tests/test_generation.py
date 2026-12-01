from docchat.generation import build_messages, check_citations
from docchat.loader import Chunk
from docchat.retrieval import Hit


def test_prompt_labels_passages_with_ids_and_pages():
    messages = build_messages("Why?", [Hit(Chunk(7, 3, "alpha"), 1.0), Hit(Chunk(2, 5, "beta"), 0.5)])
    human = messages[1][1]
    assert '<passage id="S1" page="3">\nalpha' in human
    assert '<passage id="S2" page="5">\nbeta' in human
    assert human.endswith("Question: Why?")


def test_citations_are_normalised_and_listed_in_first_use_order():
    text, cited = check_citations("A [S2]. B [S1, S3]. C 【S2†L1-L4】.", 3)
    assert text == "A [S2]. B [S1][S3]. C [S2]."
    assert cited == [2, 1, 3]


def test_citations_to_missing_passages_are_removed():
    text, cited = check_citations("True [S1]. Invented [S9][S0].", 4)
    assert text == "True [S1]. Invented ."
    assert cited == [1]


def test_bibliography_numbers_are_left_alone():
    assert check_citations("Shown by Wasserman [30].", 4) == ("Shown by Wasserman [30].", [])
