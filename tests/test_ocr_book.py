import subprocess

import pytest
from PIL import Image

from lipogram import ocr_book
from lipogram.ocr_book import book_paragraphs, join_hyphens, ocr_noise, ocr_pdf, split_spread, words_with_e


def test_join_hyphens_joins_split_word_but_keeps_compound():
    assert join_hyphens("il racon-\ntait tout") == "il racontait tout"
    assert join_hyphens("vingt-\ncinq cousins") == "vingt-cinq cousins"   # « vingtcinq » is not French
    assert join_hyphens("un tiret - seul\nsuite") == "un tiret - seul\nsuite"


def test_words_with_e_flags_every_forbidden_letter():
    assert words_with_e("Un jour, il imagina Marec, élève, cœur") == ["Marec", "élève", "cœur"]


def test_page_numbers_dropped_and_paragraph_merged_across_page_break():
    pages = ["Le vieux chat noir dormait sur un tapis, tout près du\n\n42",
             "feu, dans un coin chaud de la salle.\n\nIl rêvait de souris."]
    assert book_paragraphs(pages) == ["Le vieux chat noir dormait sur un tapis, tout près du feu, dans un coin chaud de la salle.",
                                      "Il rêvait de souris."]


def test_paragraph_ending_with_final_punctuation_is_not_merged():
    assert book_paragraphs(["Il partit.", "Il revint."]) == ["Il partit.", "Il revint."]


def test_split_spread_halves_are_narrower_than_half_the_image():
    left, right = split_spread(Image.new("L", (1000, 600), 255))
    assert left.size == right.size and left.width < 500 and left.height < 600


def fake_run_factory(calls):
    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "pdftoppm":                               # last arg is the output prefix
            assert any(a.endswith(".pdf") for a in cmd), "the pdf must be an argument of pdftoppm"
            Image.new("L", (1000, 600), 255).save(cmd[-1] + "-001.png")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 0, f"texte {len(calls)}", "")
    return fake_run


def test_ocr_pdf_two_pages_per_pdf_page_and_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(ocr_book.subprocess, "run", fake_run_factory(calls))
    pages = ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1)
    assert len(pages) == 2 and list((tmp_path / "cache").glob("*/p001_L.txt"))
    n = len(calls)
    assert ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1) == pages and len(calls) == n


def test_missing_tesseract_gives_install_command(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="apt install tesseract-ocr tesseract-ocr-fra"):
        ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache")


def test_tesseract_gets_psm_blacklist_and_model_dir_and_settings_do_not_share_a_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(ocr_book.subprocess, "run", fake_run_factory(calls))
    ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1, blacklist="eé", tessdata_dir=tmp_path / "best")
    tess = [c for c in calls if c[0] == "tesseract"][0]
    assert "tessedit_char_blacklist=eé" in tess and str(tmp_path / "best") in tess and tess[tess.index("--psm") + 1] == "4"
    n = len(calls)
    ocr_pdf(tmp_path / "b.pdf", tmp_path / "cache", first=1, last=1)             # other settings: must OCR again
    assert len(calls) > n


def test_unfinished_paragraph_inside_a_page_is_merged_with_the_next():
    page = "Mais, un à un, les chats ont\n\n— tous quitté la maison avant la nuit."
    assert book_paragraphs([page]) == ["Mais, un à un, les chats ont — tous quitté la maison avant la nuit."]


def test_stray_symbols_and_margin_numbers_are_stripped():
    page = "Il partit au loin, sans un mot. |\n\n‘— Il revint. 5\n\n7 Puis il dit non. _"
    assert book_paragraphs([page]) == ["Il partit au loin, sans un mot.", "— Il revint.", "Puis il dit non."]


def test_hyphen_followed_by_trailing_space_is_still_joined():
    assert join_hyphens("la maman pen- \ndant que nous marchions") == "la maman pendant que nous marchions"


def test_roman_numeral_two_read_for_il_is_fixed():
    assert book_paragraphs(["II avait faim. Puis II partit."]) == ["Il avait faim. Puis Il partit."]


def test_ocr_noise_flags_misreads_a_lexicon_cannot_see():
    for bad in ("du pain par -kilos, mais tout manquait.", "A- Paris, on chantait un air connu.",
                "on marchait. jusqu'au soir un vieil homme.", "un cheval blanc.au galop vers la mer.",
                "du bruit.- ABC DEF GHIJ aux trois quarts muet.", "un grand sac, - un petit sac de cuir.",
                "un grand diMinutif de cuir.", "le PTONOStIC final du jour.", "Chapitre premier ........ page douze.",
                "du bruit LOT A ASS C S SAR) ARS V GS au loin."):
        assert ocr_noise(bad), bad


def test_ocr_noise_leaves_real_prose_alone():
    for good in ("— Oui, dit-il, vingt-six hommes ; la SNCF est en grève.", "On nomma Louis XXIII roi de France.",
                 "Un loup — dit-on — mourut : il avait froid. Puis il partit.", "Le major McCoy partit, puis il revint…"):
        assert not ocr_noise(good), good


def test_another_pdf_does_not_reuse_the_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ocr_book.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(ocr_book.subprocess, "run", fake_run_factory(calls))
    ocr_pdf(tmp_path / "a.pdf", tmp_path / "cache", first=1, last=1)
    n = len(calls)
    ocr_pdf(tmp_path / "c.pdf", tmp_path / "cache", first=1, last=1)
    assert len(calls) > n
