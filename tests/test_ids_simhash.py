import uuid

import pytest
from qp_core.IDGenerator import IDGenerator
from qp_core.SimHashHandler import SimHashHandler

# ------------------------------------------------------------------ IDGenerator


def test_file_ids_are_unique_uuids():
    gen = IDGenerator()
    ids = {gen.generate_file_id() for _ in range(50)}
    assert len(ids) == 50
    for i in ids:
        assert str(uuid.UUID(i)) == i


def test_chunk_ids_count_and_uniqueness():
    gen = IDGenerator()
    ids = gen.generate_chunk_ids(20)
    assert len(ids) == len(set(ids)) == 20
    assert gen.generate_chunk_ids(0) == []


# -------------------------------------------------------------------- SimHash

TEXT_A = (
    "Photosynthesis converts light energy into chemical energy. In the light-dependent "
    "reactions chlorophyll absorbs photons, splitting water and releasing oxygen. The Calvin "
    "cycle then uses ATP and NADPH to fix carbon dioxide into glucose in the stroma."
)
TEXT_B = "The French Revolution began in 1789 and reshaped the political landscape of Europe."


@pytest.fixture
def sh():
    return SimHashHandler(k=3)


def test_simhash_is_deterministic_16_hex(sh):
    a = sh.generate_simhash(TEXT_A)
    assert a == sh.generate_simhash(TEXT_A)
    assert len(a) == 16
    int(a, 16)


def test_simhash_ignores_case_and_punctuation(sh):
    assert sh.generate_simhash(TEXT_A) == sh.generate_simhash(TEXT_A.upper() + "!!!  ")


def test_simhash_empty_text_is_zeros(sh):
    assert sh.generate_simhash("") == "0" * 16
    assert sh.generate_simhash("   \n") == "0" * 16


def test_exact_duplicate_detected(sh):
    sh.add_to_index("file-a", sh.generate_simhash(TEXT_A))
    res = sh.check_duplicate(TEXT_A)
    assert res["is_duplicate"] is True
    assert res["duplicate_file_ids"] == ["file-a"]
    assert res["simhash"] == sh.generate_simhash(TEXT_A)


def test_near_duplicate_detected(sh):
    sh.add_to_index("file-a", sh.generate_simhash(TEXT_A))
    assert sh.check_duplicate(TEXT_A + " One extra sentence.")["is_duplicate"] is True


def test_unrelated_text_not_duplicate(sh):
    sh.add_to_index("file-a", sh.generate_simhash(TEXT_A))
    res = sh.check_duplicate(TEXT_B)
    assert res["is_duplicate"] is False
    assert res["duplicate_file_ids"] == []


def test_empty_index_never_duplicates(sh):
    assert sh.check_duplicate(TEXT_A)["is_duplicate"] is False


def test_load_index_from_dict_and_list(sh):
    hx = sh.generate_simhash(TEXT_A)
    sh.load_index_from_data({hx: "file-dict"})  # {simhash: file_id}, as DBManager returns
    assert sh.check_duplicate(TEXT_A)["duplicate_file_ids"] == ["file-dict"]
    sh.load_index_from_data([("file-list", hx)])  # [(file_id, simhash)]
    assert sh.check_duplicate(TEXT_A)["duplicate_file_ids"] == ["file-list"]
