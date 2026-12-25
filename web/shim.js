// Web version: what the page sends to /api/ is answered by Python in a web worker instead of by a server.
(() => {
  const worker = new Worker("worker.js", { type: "module" }), waiting = new Map(), real = window.fetch.bind(window);
  let step = "", next = 0, broken = false;
  const reply = (code, data) => new Response(typeof data === "string" ? data : JSON.stringify(data), { status: code });
  const dead = () => reply(500, { error: "GeoMaker could not start. Check your internet connection and reload the page." });

  worker.onmessage = ({ data }) => {
    if ("step" in data) return step = data.step;
    waiting.get(data.id)(reply(data.code, data.text));
    waiting.delete(data.id);
  };
  worker.onerror = () => {
    broken = true;
    waiting.forEach(done => done(dead()));
    waiting.clear();
  };

  window.fetch = (url, options) => {
    if (!String(url).startsWith("/api/")) return real(url, options);
    if (url === "/api/progress") return Promise.resolve(reply(200, { step }));
    if (broken) return Promise.resolve(dead());
    return new Promise(done => {
      waiting.set(++next, done);
      worker.postMessage({ id: next, path: url, body: options.body });
    });
  };
})();
