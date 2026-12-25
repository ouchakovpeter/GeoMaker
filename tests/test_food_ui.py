import json
import shutil
import subprocess

import pytest

from test_timeline_api import HOPPER, app, ask, line  # noqa: F401  (fixtures)

import ecology
import geomaker


def test_timeline_gives_the_classes(app, line):
    names = {c["name"] for c in line["classes"]}
    assert names and all(k["class"] in names for k in line["tree"])
    assert all({"level", "eats", "eaten_by", "because"} <= set(k) for k in line["tree"])


def test_a_named_class_reaches_the_world(app):
    mine = dict(HOPPER, **{"class": {"name": "<b>Hoppers</b>", "covering": "feathers"}})
    code, out = ask(app, "species", {"species": [mine], "seed": 1})
    assert code == 200, out
    assert any(c["name"] == "<b>Hoppers</b>" and c["yours"] for c in out["classes"])
    code, out = ask(app, "species", {"species": [dict(HOPPER, **{"class": {"covering": "feathers"}})], "seed": 1})
    assert code == 400 and "class" in out["error"].lower()


def test_page_has_the_food_web_and_filters():
    page = geomaker.PAGE
    for ident in ("fw", "fwSvg", "fwList", "fwBig", "kCls", "kLevel", "cNames"):
        assert f'id="{ident}"' in page
    for part in ecology.PARTS:
        assert f'data-c="{part}"' in page
    assert "#fw button:hover" in page and "innerHTML" not in page[page.index("// ---- food web"):page.index("// ---- timeline ----")]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_only_a_named_class_is_sent():
    page = geomaker.PAGE
    code = next(line for line in page.splitlines() if line.startswith("const sentSpecs="))
    specs = [{"name": "a", "class": {"name": " Birds ", "body": "  "}}, {"name": "b", "class": {"name": " ", "body": "long"}}]
    out = subprocess.run(["node", "-e", f"const specs={json.dumps(specs)};{code}\nconsole.log(JSON.stringify(sentSpecs()))"],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [{"name": "a", "class": {"name": "Birds"}}, {"name": "b"}]


def test_the_food_web_draws_no_line_per_species():
    page = geomaker.PAGE
    web = page[page.index("// ---- food web"):page.index("// ---- timeline ----")]
    assert "svgEl" not in web and '<div id="fwSvg"' in page
    assert "Back to everything" in web and "Eaten by" in web
