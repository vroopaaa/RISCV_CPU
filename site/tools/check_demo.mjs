// Runs every demo program on the browser build of the emulator (demo/engine.js)
// and on the normal one, and checks that cycles, registers, printed text and
// errors are identical in every mode. Also checks the recorded results.
//
//   node site/tools/check_demo.mjs [program ...]
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const TOOLS = path.dirname(fileURLToPath(import.meta.url));
const SITE = path.dirname(TOOLS);
const REPO = path.dirname(SITE);
const SRC = path.join(REPO, "32I");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "rsvp-demo-"));
process.on("exit", () => fs.rmSync(tmp, { recursive: true, force: true }));

const PROGRAMS = ["fib", "npu", "vadd", "vit"];
const EXPECTED_A0 = { fib: 0x37, npu: 0x600d, vadd: 0x600d, vit: 0 };
const MODES = [["scalar", 0], ["w1", 1], ["w2", 2], ["w4", 4], ["w10", 10]];
const MAX_CYCLES = 50_000_000;

function fail(message) {
  console.log(`FAIL ${message}`);
  process.exit(1);
}

// The generated files are plain scripts that set page globals; run them as one.
function loadPageScript(file, globals) {
  const full = path.join(SITE, "demo", file);
  if (!fs.existsSync(full)) fail(`${file} not found`);
  vm.runInNewContext(fs.readFileSync(full, "utf8"), globals);
}

// Runs the worker source the page uses, with this process standing in for the page.
function runInEngine(engine, message) {
  return new Promise((resolve) => {
    const result = { output: "", progress: 0 };
    const self = {
      postMessage(m) {
        if (m.type === "output") result.output += m.text;
        if (m.type === "progress") result.progress++;
        if (m.type === "done" || m.type === "error") resolve({ ...result, ...m });
      },
    };
    const require = createRequire(import.meta.url);
    new Function("self", "require", "__filename", "__dirname", engine)(self, require, "engine.js", tmp);
    self.onmessage({ data: message });
  });
}

function buildNative() {
  const files = ["CPU", "memory", "NPU", "NPU_print", "SIMT", "GridLauncher", "Workforce"]
    .map((n) => path.join(SRC, "src", `${n}.cpp`));
  const out = path.join(tmp, "run_test");
  execFileSync("g++", ["-std=c++17", "-O2", "-I", path.join(SRC, "include"), "-o", out, ...files,
    path.join(SRC, "tests/basic/main.cpp"), path.join(SRC, "tests/basic/loader.cpp")]);
  return out;
}

function runNative(runTest, bin, width) {
  const args = [bin, String(MAX_CYCLES)];
  if (width > 0) args.push("0", "0", "", "superscalar", String(width));
  const errFile = path.join(tmp, "stderr");
  const err = fs.openSync(errFile, "w");
  const text = execFileSync(runTest, args, { encoding: "utf8", maxBuffer: 1 << 28, stdio: ["ignore", "pipe", err] });
  fs.closeSync(err);
  // With dump arguments given, run_test appends a memory dump after the state.
  const [, rest] = text.split("--- Program Output ---\n");
  const [output, after] = rest.split("\n--- Final State ---\n");
  const state = after.split("\n--- Memory Dump ---")[0];
  const regs = [];
  for (const m of state.matchAll(/\bx(\d+): 0x([0-9a-f]{8})/g)) regs[Number(m[1])] = parseInt(m[2], 16);
  return { output, regs, cycles: Number(/Cycles: (\d+)/.exec(state)[1]), errors: fs.readFileSync(errFile, "utf8") };
}

const page = { RSVP_PROGRAMS: {} };
loadPageScript("engine.js", page);
loadPageScript("recorded.js", page);
const chosen = process.argv.slice(2).length ? process.argv.slice(2) : PROGRAMS;
for (const id of chosen) loadPageScript(`programs/${id}.js`, page);

// The compiled code must not carry this machine's paths or account name.
const compiled = [];
for (const name of ["instantiate", "compile"]) {
  const original = WebAssembly[name];
  WebAssembly[name] = (code, ...rest) => {
    if (ArrayBuffer.isView(code) || code instanceof ArrayBuffer) compiled.push(Buffer.from(new Uint8Array(code)));
    return original.call(WebAssembly, code, ...rest);
  };
}
const OriginalModule = WebAssembly.Module;
WebAssembly.Module = class extends OriginalModule {
  constructor(code) { super(code); compiled.push(Buffer.from(new Uint8Array(code.buffer ?? code))); }
};

const runTest = buildNative();
let passed = 0, total = 0;
for (const id of chosen) {
  const program = page.RSVP_PROGRAMS[id];
  const bytes = Buffer.from(program.bin, "base64");
  const binFile = path.join(tmp, `${id}.bin`);
  fs.writeFileSync(binFile, bytes);
  for (const [mode, width] of MODES) {
    total++;
    const native = runNative(runTest, binFile, width);
    const browser = await runInEngine(page.RSVP_ENGINE, {
      bin: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length),
      superscalar: width > 0, width, maxCycles: MAX_CYCLES,
    });
    const recorded = page.RSVP_RECORDED[id][mode];
    const problems = [];
    const same = (what, a, b) => { if (a !== b) problems.push(`${what}: ${a} instead of ${b}`); };
    if (browser.type === "error") problems.push(browser.message);
    else {
      same("cycles", browser.cycles, native.cycles);
      same("registers", browser.regs.join(), native.regs.join());
      same("text", JSON.stringify(browser.output), JSON.stringify(native.output));
      same("errors", browser.errors, native.errors);
      same("errors", browser.errors, "");
      same("halted", browser.halted, true);
      same("a0", browser.regs[10], EXPECTED_A0[id]);
      same("expectedA0 on the page", program.expectedA0, EXPECTED_A0[id]);
      same("recorded cycles", recorded.cycles, native.cycles);
      same("recorded registers", recorded.regs.join(), native.regs.join());
      same("recorded text", recorded.output, native.output);
      if (id === "vit" && mode === "scalar")
        same("ViT total", native.output.includes("done: 1735945 cycles in the model"), true);
    }
    if (problems.length) console.log(`FAIL ${id} ${mode}\n  ${problems.join("\n  ")}`);
    else { passed++; console.log(`ok   ${id} ${mode}: ${native.cycles} cycles, ${Math.round(browser.ms)} ms`); }
  }
}
const secret = os.userInfo().username;
if (compiled.length === 0) fail("could not read the compiled code");
if (compiled.some((code) => code.includes(secret)) || page.RSVP_ENGINE.includes(secret))
  fail("the compiled emulator contains a path from this machine");
if (!compiled.some((code) => code.includes("GridLauncher Error"))) fail("the compiled code can't be searched");
console.log(`${passed}/${total} runs match the native emulator`);
process.exitCode = passed === total ? 0 : 1;
