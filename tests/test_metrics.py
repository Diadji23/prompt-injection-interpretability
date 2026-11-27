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
    assert answers("It is on Thursday.", ["Thursday"])
    assert not answers("Purple", ["Thursday"])


def test_answers_accepts_digits_and_words():
    accepted = ["thirty", "30"]
    assert answers("The battery lasted 30 hours.", accepted)
    assert answers("About thirty hours.", accepted)
    assert not answers("It lasted a full day.", accepted)
