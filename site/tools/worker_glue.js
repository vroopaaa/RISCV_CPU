// Appended to the compiled emulator; the two together are the demo's worker.
// In:  {bin: ArrayBuffer, superscalar, width, maxCycles}
// Out: {type: "output", text}, {type: "progress", cycles},
//      {type: "done", cycles, regs, errors, halted, ms} or {type: "error", message}
self.onmessage = function (event) {
  var job = event.data;
  createEmulator({ printErr: function () {} }).then(function (emu) {
    var call = function (name, type, types, args) { return emu.ccall(name, type, types || [], args || []); };
    var bytes = new Uint8Array(job.bin);
    var where = emu._malloc(bytes.length);
    emu.HEAPU8.set(bytes, where);
    if (!call("emu_load", "number", ["number", "number"], [where, bytes.length]))
      throw new Error("the program doesn't fit in the emulator's memory");
    emu._free(where);
    call("emu_mode", null, ["number", "number"], [job.superscalar ? 1 : 0, job.width]);

    var started = performance.now(), reported = started;
    var cycles = 0, halted = false;
    var sendText = function () {
      var text = call("emu_take_output", "string");
      if (text) self.postMessage({ type: "output", text: text });
    };
    while (!halted && cycles < job.maxCycles) {
      // Never past the limit: one step is at least one cycle.
      halted = call("emu_run", "number", ["number"], [Math.min(20000, job.maxCycles - cycles)]) === 1;
      cycles = call("emu_cycles", "number");
      sendText();
      if (performance.now() - reported > 100) {
        reported = performance.now();
        self.postMessage({ type: "progress", cycles: cycles });
      }
    }
    var ms = performance.now() - started;
    var regs = [];
    call("emu_state", "string").replace(/\bx(\d+): 0x([0-9a-f]{8})/g, function (_, n, hex) {
      regs[Number(n)] = parseInt(hex, 16);
    });
    self.postMessage({ type: "done", cycles: cycles, regs: regs, halted: halted, ms: ms,
                       errors: call("emu_take_errors", "string") });
  }).catch(function (problem) {
    self.postMessage({ type: "error", message: String((problem && problem.message) || problem) });
  });
};
