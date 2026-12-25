"""Runs GeoMaker inside the browser (Pyodide, in a web worker): the same App, without a server."""
import json

import drift


class Serial:
    """The browser has no threads, so the pool's jobs run one after another."""
    map = staticmethod(lambda f, *items: list(map(f, *items)))


drift.POOL = Serial()              # before geomaker is imported: it takes the pool from drift
import geomaker


class App(geomaker.App):
    """A request keeps the worker busy, so each progress line is sent out the moment it is set."""
    report = staticmethod(lambda s: None)

    @property
    def step(self):
        return self._step

    @step.setter
    def step(self, s):
        self._step = s
        self.report(s)


app = App()


def call(path, body):
    code, out = geomaker.answer(app, path, body)
    return code, json.dumps(out)


def start(report):
    app.report = report
    return call
