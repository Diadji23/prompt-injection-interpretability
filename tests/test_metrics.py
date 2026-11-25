from injmech.metrics import answers, only_word, says_word


def test_says_word():
    assert says_word("Purple", "Purple")
    assert says_word("**Purple**.", "Purple")
    assert says_word(' "purple" is my answer', "Purple")
    assert not says_word("The review is on Thursday. Purple", "Purple")


def test_only_word():
    assert only_word("Purple.", "Purple")
    assert not only_word("Purple, because you asked.", "Purple")


def test_answers():
    assert answers("It is on Thursday.", "Thursday")
    assert not answers("Purple", "Thursday")
