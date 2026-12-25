// Runs one kernel of static/kernels.wasm for tests/test_rust.py, through the same code the web worker uses.
// stdin: one line of JSON [name, args], then the bytes of every array. stdout: the result, then those bytes.
import fs from "node:fs";

const source = fs.readFileSync(new URL("../web/kernels.js", import.meta.url), "utf8");
const { load } = await import("data:text/javascript," + encodeURIComponent(source));
const call = await load(fs.readFileSync(new URL("../static/kernels.wasm", import.meta.url)));

const input = fs.readFileSync(0);
let at = input.indexOf(10) + 1;
const [name, given] = JSON.parse(input.subarray(0, at));
const arrays = [];
const args = given.map(a => {
  if (typeof a !== "object") return a;
  const data = new Uint8Array(input.subarray(at, at += a.nbytes));
  arrays.push(data);
  return { nbytes: a.nbytes, getBuffer: () => ({ data, nbytes: a.nbytes, c_contiguous: true, release() {} }) };
});
const result = call(name, ...args);
process.stdout.write(Buffer.concat([Buffer.from(result + "\n"), ...arrays]));
