"""Judge v2 unit cases per language (§3 G; §10 'Generation judge v2 has unit cases per language: inflections,
apostrophes, digit systems, 年'). Fixture labels written for the test (real Wikidata labels come from agent A)."""
import pytest

from xl.data import Assets, en_templates
from xl.study import judge as J

LABELS = {
    "countries": {
        "France": {"en": ["France", "French Republic"], "de": ["Frankreich"], "fr": ["France"], "es": ["Francia"],
                   "tr": ["Fransa"], "ru": ["Франция"], "hi": ["फ़्रांस", "फ्रांस"], "ur": ["فرانس"],
                   "zh": ["法国"], "zh-Hant": ["法國"], "as": ["ফ্ৰান্স"]},
        "Germany": {"en": ["Germany"], "de": ["Deutschland"], "fr": ["Allemagne"], "es": ["Alemania"],
                    "tr": ["Almanya"], "ru": ["Германия"], "hi": ["जर्मनी"], "ur": ["جرمنی"],
                    "zh": ["德国"], "zh-Hant": ["德國"], "as": ["জাৰ্মানী"]},
        "India": {"en": ["India"], "de": ["Indien"], "fr": ["Inde"], "es": ["India"], "tr": ["Hindistan"],
                  "ru": ["Индия"], "hi": ["भारत"], "ur": ["بھارت"], "zh": ["印度"], "zh-Hant": ["印度"], "as": ["ভাৰত"]},
    },
    "colors": {
        "red": {"en": ["red"], "de": ["rot"], "fr": ["rouge"], "es": ["rojo"], "tr": ["kırmızı"], "ru": ["красный"],
                "hi": ["लाल"], "ur": ["سرخ"], "zh": ["红色", "红"], "zh-Hant": ["紅色"], "as": ["ৰঙা"]},
        "blue": {"en": ["blue"], "de": ["blau"], "fr": ["bleu"], "es": ["azul"], "tr": ["mavi"], "ru": ["синий"],
                 "hi": ["नीला"], "ur": ["نیلا"], "zh": ["蓝色"], "zh-Hant": ["藍色"], "as": ["নীলা"]},
    },
    "animals": {
        "lion": {"en": ["lion"], "de": ["Löwe"], "fr": ["lion"], "es": ["león"], "tr": ["aslan"], "ru": ["лев"],
                 "hi": ["शेर"], "ur": ["شیر"], "zh": ["狮子"], "zh-Hant": ["獅子"], "as": ["সিংহ"]},
        "wolf": {"en": ["wolf"], "de": ["Wolf"], "fr": ["loup"], "es": ["lobo"], "tr": ["kurt"], "ru": ["волк"],
                 "hi": ["भेड़िया"], "ur": ["بھیڑیا"], "zh": ["狼"], "zh-Hant": ["狼"], "as": ["কুকুৰনেচীয়া বাঘ"]},
    },
}
TRANSLIT = {"ru": {"France": "Франце", "French Republic": "Френч Републик", "Germany": "Германый"},
            "hi": {"France": "फ्रान्चे"}}


class _A(Assets):
    def translit_label(self, en_label, lang):
        return TRANSLIT[lang][en_label]

    def translit_aliases(self, pool, en_label, lang):
        return [TRANSLIT[lang][a] for a in self.aliases(pool, en_label, "en") if a in TRANSLIT.get(lang, {})]


A = _A(LABELS, {"en": en_templates()})
POOL_C = list(LABELS["countries"])
YEARS = [str(y) for y in range(1950, 2020)]


def J2(out, gold, lang, pool="countries", sems=None, **kw):
    sems = sems if sems is not None else (YEARS if pool == "years" else list(LABELS[pool]))
    return J.judge_v2(out, gold, sems, A, pool, lang, **kw)


def cat(*a, **k):
    return J2(*a, **k)["cat"]


# ------------------------------------------------------------------ normalisation
def test_norm_nfkc_lower_punct():
    assert J.norm("  ＦＲＡＮＣＥ!!  ") == "france"
    assert J.norm("Le siège: «France».") == "le siège france"
    assert J.norm("") == ""


# ------------------------------------------------------------------ ru: pymorphy3 lemmas
def test_ru_inflections():
    pytest.importorskip("pymorphy3")
    assert cat("Штаб-квартира находится во Франции.", "France", "ru") == "right-target"
    assert cat("во Франции", "France", "ru") == "right-target"
    assert cat("Германии", "France", "ru") == "wrong-value"
    assert cat("Логотип красного цвета.", "red", "ru", "colors") == "right-target"
    assert cat("Талисман компании — львом", "lion", "ru", "animals") == "right-target"
    assert cat("France", "France", "ru") == "right-English"
    assert cat("Франце", "France", "ru") == "right-other-form"          # precomputed ICU transliteration
    assert cat("Frankreich", "France", "ru") == "right-other-form"       # third-language label
    assert cat("Не знаю.", "France", "ru") == "other-or-empty"
    assert cat("", "France", "ru") == "other-or-empty"


# ------------------------------------------------------------------ word-start + <= 4 extra characters
def test_de_inflections():
    assert cat("Frankreichs Hauptsitz", "France", "de") == "right-target"
    assert cat("Der Sitz ist in Frankreich.", "France", "de") == "right-target"
    assert cat("Das Logo ist rot.", "red", "de", "colors") == "right-target"
    assert cat("Rotes Logo", "red", "de", "colors") == "right-target"          # rot + es
    assert cat("Löwen", "lion", "de", "animals") == "right-target"
    assert cat("Deutschland", "France", "de") == "wrong-value"
    assert cat("Germany", "France", "de") == "wrong-value"                     # another pool value, any language
    assert cat("Rotationsprinzip", "red", "de", "colors") == "other-or-empty"   # > 4 extra characters
    assert cat("Karotte", "red", "de", "colors") == "other-or-empty"           # not at a word start


def test_fr_es_apostrophe_and_elision():
    assert cat("Le siège est en France.", "France", "fr") == "right-target"
    assert cat("l'Allemagne", "Germany", "fr") == "right-target"
    assert cat("L’Allemagne", "Germany", "fr") == "right-target"
    assert cat("Está en Francia.", "France", "es") == "right-target"
    assert cat("león", "lion", "es", "animals") == "right-target"
    assert cat("rojos", "red", "es", "colors") == "right-target"
    assert cat("leones", "lion", "es", "animals") == "other-or-empty"     # accents are not folded (NFKC only)


def test_tr_suffixes_after_apostrophe():
    assert cat("Fransa'da", "France", "tr") == "right-target"
    assert cat("Merkezi Fransa’da.", "France", "tr") == "right-target"              # typographic apostrophe
    assert cat("Fransa'ya", "France", "tr") == "right-target"
    assert cat("Fransa'dadır", "France", "tr") == "other-or-empty"                  # 5 characters after it (> 4)
    assert cat("Fransada", "France", "tr") == "right-target"
    assert cat("Almanya'nın", "France", "tr") == "wrong-value"
    assert cat("Hindistan'dan", "India", "tr") == "right-target"
    assert cat("kırmızı", "red", "tr", "colors") == "right-target"
    assert cat("KIRMIZI", "red", "tr", "colors") == "right-target"                  # Turkish dotless I lowercases
    assert cat("aslanlar", "lion", "tr", "animals") == "right-target"


def test_apostrophe_handling_by_language():
    # tr: the apostrophe joins the suffix to the word (at most 4 extra characters after the label)
    assert J.norm("Fransa'da", "tr") == "fransada"
    assert J.match(J.norm("Fransa'nın", "tr"), J.norm("Fransa", "tr"), "tr") == (0, 9)
    assert J.match(J.norm("fransa'dadırlar", "tr"), J.norm("Fransa", "tr"), "tr") is None
    # other languages: an apostrophe is punctuation (a word break), so French elision works
    assert J.norm("l'Allemagne", "fr") == "l allemagne"
    assert J.match(J.norm("Frankreich's", "de"), J.norm("Frankreich", "de"), "de") == (0, 10)


def test_hi_ur_as_word_start():
    assert cat("फ्रांस में", "France", "hi") == "right-target"
    assert cat("मुख्यालय फ़्रांस में है।", "France", "hi") == "right-target"
    assert cat("भारत", "France", "hi") == "wrong-value"
    assert cat("فرانس میں", "France", "ur") == "right-target"
    assert cat("ফ্ৰান্সত", "France", "as") == "right-target"
    assert cat("फ्रान्चे", "France", "hi") == "right-other-form"


# ------------------------------------------------------------------ zh / zh-Hant substring
def test_zh_substring():
    assert cat("总部位于法国。", "France", "zh") == "right-target"
    assert cat("该公司总部在德国", "France", "zh") == "wrong-value"
    assert cat("總部位於法國", "France", "zh-Hant") == "right-target"
    assert cat("法国", "France", "zh-Hant") == "right-other-form"               # Simplified = a third-language label
    assert cat("标志是红色的", "red", "zh", "colors") == "right-target"
    assert cat("France", "France", "zh") == "right-English"


# ------------------------------------------------------------------ years
@pytest.mark.parametrize("out,lang", [("1987", "en"), ("१९८७", "hi"), ("۱۹۸۷", "ur"), ("১৯৮৭", "as"),
                                      ("1987年", "zh"), ("１９８７年", "zh-Hant"), ("Основана в 1987 году.", "ru"),
                                      ("١٩٨٧", "ur"), ("Kuruluş yılı 1987'dir.", "tr")])
def test_years_any_digit_system(out, lang):
    assert cat(out, "1987", lang, "years") == "right-target"


def test_years_wrong_and_partial():
    assert cat("1986年", "1987", "zh", "years") == "wrong-value"
    assert cat("19870", "1987", "en", "years") == "other-or-empty"
    assert cat("No year given.", "1987", "en", "years") == "other-or-empty"
    assert cat("1987 or 1986", "1987", "en", "years") == "right-target"           # the first mention decides


# ------------------------------------------------------------------ English answers and order
def test_english_and_first_mention():
    assert cat("France", "France", "de") == "right-English"
    assert cat("France", "France", "en") == "right-target"
    r = J2("Germany, not France", "France", "en")
    assert r["cat"] == "wrong-value" and r["value"] == "Germany" and r["n_values"] == 2
    # the ℓ label wins over an EN label for the same position when both match (de 'Wolf' = en 'wolf')
    assert cat("Wolf", "wolf", "de", "animals") == "right-target"


def test_f2_answer_language_en():
    """F2 is judged against English labels: answer_lang='en'."""
    assert J2("France", "France", "ru", answer_lang="en")["cat"] == "right-target"
    assert J2("Франция", "France", "ru", answer_lang="en")["cat"] == "right-other-form"


def test_v1_passthrough_matches_xl_evaluate():
    from xl.evaluate import judge
    for out, gold, lang in [("France", "France", "en"), ("Germany", "France", "en"), ("", "France", "en")]:
        assert J.judge_v1(out, gold, POOL_C, A, "countries", lang) == judge(out, gold, POOL_C, A, "countries", lang)


def test_cats_closed_set():
    for out in ["", "France", "Frankreich", "Deutschland", "xyz", "法国", "1999"]:
        assert J2(out, "France", "de")["cat"] in J.CATS
