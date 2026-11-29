from pathlib import Path

from ingest.jats import parse_articleset, section_type

SAMPLE = (Path(__file__).parent / "fixtures" / "sample_articleset.xml").read_bytes()


def _paper():
    results = parse_articleset(SAMPLE)
    assert len(results) == 1, "abstract-only records must be skipped"
    return results[0][0]


def test_metadata():
    p = _paper()
    assert p.pmcid == "PMC1111111"
    assert p.title == "Mediterranean diet and cognitive decline: a cohort study"
    assert p.journal == "Journal of Example Nutrition"
    assert p.year == 2023
    assert p.doi == "10.0000/example.2023.001"


def test_sections_and_types():
    p = _paper()
    assert [s.name for s in p.sections] == [
        "Abstract", "Introduction", "Materials and methods", "Results", "Discussion"
    ]
    assert [s.section_type for s in p.sections] == [
        "Abstract", "Introduction", "Methods", "Results", "Discussion"
    ]


def test_noise_is_removed():
    text = "\n".join(s.text for s in _paper().sections)
    for noise in ["TABLE CAPTION", "CELL", "FIGURE CAPTION", "FORMULA",
                  "FUNDING TEXT", "REFERENCE", "Graphical abstract"]:
        assert noise not in text


def test_subsection_headings_and_abstract_kept():
    p = _paper()
    methods = next(s for s in p.sections if s.section_type == "Methods").text
    assert "Participants" in methods and "Statistical analysis" in methods
    assert "1,204 adults" in methods
    abstract = p.sections[0].text
    assert "Background" in abstract and "Diet may influence dementia risk." in abstract


def test_section_type_mapping():
    assert section_type("Background") == "Introduction"
    assert section_type("Study design and participants") == "Methods"
    assert section_type("Key findings") == "Results"
    assert section_type("Conclusions") == "Conclusion"
    assert section_type("Limitations") == "Other"
