// Checks assets/workforce.js, the figure on code/gpu.html, against the real
// Workforce and GridLauncher.   node site/tools/check_workforce.mjs
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const TOOLS = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.dirname(path.dirname(TOOLS));
const script = path.join(REPO, "site/assets/workforce.js");
if (!fs.existsSync(script)) { console.log("FAIL workforce.js not found"); process.exit(1); }
const page = {};
vm.runInNewContext(fs.readFileSync(script, "utf8"), page);
const { planWork } = page.RSVP_WORKFORCE;

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "rsvp-workforce-"));
const run = (cmd, ...args) => execFileSync(cmd, args, { cwd: REPO, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
const exe = path.join(tmp, "check"), elf = path.join(tmp, "vadd.elf"), bin = path.join(tmp, "vadd.bin");
run("g++", "-std=c++17", "-O1", "-I", "32I/include", "-o", exe, "site/tools/workforce_check.cpp", "32I/tests/basic/loader.cpp",
  ...["CPU", "memory", "NPU", "NPU_print", "SIMT", "GridLauncher", "Workforce"].map((n) => `32I/src/${n}.cpp`));
run("riscv64-unknown-elf-gcc", "-march=rv32im", "-mabi=ilp32", "-nostdlib", "-nostartfiles", "-ffreestanding", "-O0",
  "-I", "32I/tests/simt", "-T", "32I/tests/python/link.ld", "-o", elf, "32I/tests/python/start.s", "CRUDA/tests/vadd.c");
run("riscv64-unknown-elf-objcopy", "-O", "binary", elf, bin);
const symbols = run("riscv64-unknown-elf-nm", elf);
const address = (name) => new RegExp(`^([0-9a-f]+) \\w ${name}$`, "m").exec(symbols)[1];

let passed = 0, total = 0;
for (const line of run(exe).trim().split("\n")) {
  const [n, size, count, ...blocks] = line.split(" ");
  const plan = planWork(Number(n));
  total++;
  if (plan.blockSize === Number(size) && plan.numBlocks === Number(count)
      && plan.blocks.map((b) => `${b.first}:${b.count}`).join(" ") === blocks.join(" ")) passed++;
  else console.log(`FAIL blocks for N = ${n}`);
}
for (const line of run(exe, bin, address("vadd"), address("args")).trim().split("\n").filter((l) => l.startsWith("SMS"))) {
  const [, n, ...sms] = line.split(" ");
  const got = planWork(Number(n)).blocks.map((b) => b.sm).join(" ");
  total++;
  if (got === sms.join(" ")) passed++;
  else console.log(`FAIL SMs for N = ${n}: got ${got}, the launcher used ${sms.join(" ")}`);
}
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`${passed}/${total} Workforce checks pass`);
process.exitCode = passed === total ? 0 : 1;
