// Runs the Rust kernels (static/kernels.wasm) on NumPy arrays: they are copied into the module's memory,
// and back afterwards. Numbers are passed as they are.
export async function load(source) {
  const { instance } = await WebAssembly.instantiate(await source, {});
  const kernels = instance.exports;
  return (name, ...args) => {
    const arrays = args.map((a, i) => [a, i]).filter(([a]) => typeof a !== "number");
    const room = arrays.reduce((sum, [a]) => sum + Math.ceil(a.nbytes / 8) * 8, 0);
    let at = kernels.scratch(room);
    // A view is taken only while it is used: either memory may have grown and moved in between.
    const copy = (a, place, back) => {
      const buffer = a.getBuffer();
      try {
        if (!buffer.c_contiguous) throw Error(name + ": array is not contiguous");
        const theirs = new Uint8Array(buffer.data.buffer, buffer.data.byteOffset, buffer.nbytes);
        const ours = new Uint8Array(kernels.memory.buffer, place, buffer.nbytes);
        if (!back) ours.set(theirs);
        else if (!buffer.readonly) theirs.set(ours);
      } finally {
        buffer.release();
      }
    };
    const given = [...args];
    for (const [a, i] of arrays) {
      copy(a, at, false);
      given[i] = at;
      at += Math.ceil(a.nbytes / 8) * 8;
    }
    const result = kernels[name](...given);
    for (const [a, i] of arrays) copy(a, given[i], true);
    return result;
  };
}
