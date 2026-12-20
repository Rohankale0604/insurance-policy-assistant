from app.chunking import section_chunks

BODY = "Expenses related to the treatment of the listed conditions shall be excluded until the expiry of the stated period. "


def chunks_for(pages, title="Test Policy"):
    return section_chunks(title, [(i + 1, lines) for i, lines in enumerate(pages)])


def test_exclusion_keeps_parent_heading():
    pages = [[
        "SECTION C. WAITING PERIOD AND EXCLUSIONS",
        "2. Standard Exclusions",
        "o. Maternity: Code - Excl18",
        "i. Medical treatment expenses traceable to childbirth, including caesarean sections. " + BODY,
    ]]
    out = chunks_for(pages)
    hit = [c for c in out if "childbirth" in c["text"]]
    assert hit, "maternity text must be in a chunk"
    assert "Standard Exclusions" in hit[0]["text"], "the chunk must say it sits under Standard Exclusions"


def test_repeated_footer_is_removed():
    footer = "ACME Insurance Company Limited. Registered office address line one."
    pages = [[f"{i}.1. Clause number {i}", "Some real clause text. " + BODY * 2, footer] for i in range(1, 6)]
    out = chunks_for(pages)
    assert out and all("Registered office" not in c["text"] for c in out)


def test_bare_title_before_list_starts_new_chunk():
    pages = [[
        "6.1.6. Fraud",
        "If any claim is fraudulent all benefits are forfeited. " + BODY * 3,
        "Withdrawal of Policy",
        "i. In the likelihood of this product being withdrawn the company will inform you 90 days prior to expiry.",
        "ii. You may renew the same product or migrate to a similar product. " + BODY,
    ]]
    out = chunks_for(pages)
    hit = [c for c in out if "90 days prior" in c["text"]]
    assert hit and "Withdrawal of Policy" in hit[0]["section"]
    assert "Fraud" not in hit[0]["text"].split("\n")[1][:60], "withdrawal must not be buried in the fraud chunk"


def test_id_with_title_on_next_line():
    pages = [["5.1.1.", "Pre-existing Diseases (Code-Excl01):", "a. Excluded until 36 months of continuous coverage. " + BODY]]
    out = chunks_for(pages)
    assert any("Pre-existing Diseases" in c["section"] and "36 months" in c["text"] for c in out)


def test_every_chunk_carries_the_document_title():
    pages = [["1.1. Definitions", "Some definition text. " + BODY * 2]]
    assert all(c["text"].startswith("Test Policy |") for c in chunks_for(pages))