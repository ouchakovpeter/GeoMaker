// Python for the web version. It runs in a web worker, so the page stays responsive while it computes.
import { load } from "./kernels.js";
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const say = step => postMessage({ step });

const ready = (async () => {
  say("Downloading Python (this takes a while on the first visit)");
  // Everything downloads side by side: Python, its two packages and the program.
  const [py, zip, kernels] = await Promise.all([
    loadPyodide({ packages: ["numpy", "pillow"] }),
    fetch("app.zip").then(r => { if (!r.ok) throw Error("app.zip: " + r.status); return r.arrayBuffer(); }),
    // The fast (Rust) loops. Without them everything still works, only slower.
    load(fetch("static/kernels.wasm").then(r => r.arrayBuffer())).catch(e => console.warn("No Rust kernels:", e)),
  ]);
  if (kernels) py.registerJsModule("kernels_wasm", { run: kernels });
  py.unpackArchive(zip, "zip");
  say("Starting GeoMaker");
  return py.pyimport("boot").start(say);
})();

const failed = what => JSON.stringify({ error: `${what} Reload the page and try again.` });

onmessage = async ({ data: { id, path, body } }) => {
  let call;
  try {
    call = await ready;
  } catch (e) {
    console.error(e);
    return postMessage({ id, code: 500, text: failed("Python could not be loaded. Check your internet connection.") });
  }
  try {
    const out = call(path, body), [code, text] = out.toJs();
    out.destroy();
    postMessage({ id, code, text });
  } catch (e) {
    console.error(e);
    postMessage({ id, code: 500, text: failed("GeoMaker stopped, perhaps because the browser ran out of memory.") });
  }
};
