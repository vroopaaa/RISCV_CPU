// Checks assets/window.js, the rules behind the figure on code/superscalar.html,
// against the emulator: the same 12 instructions must group the same way.
//   node site/tools/check_window.mjs
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const TOOLS = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.dirname(path.dirname(TOOLS));
const script = path.join(REPO, "site/assets/window.js");
if (!fs.existsSync(script)) { console.log("FAIL window.js not found"); process.exit(1); }
const page = {};
vm.runInNewContext(fs.readFileSync(script, "utf8"), page);
const { issueGroup, EXAMPLE } = page.RSVP_WINDOW;

let passed = 0, total = 0;
function check(name, got, want) {
  total++;
  if (JSON.stringify(got) === JSON.stringify(want)) passed++;
  else console.log(`FAIL ${name}\n  got      ${JSON.stringify(got)}\n  expected ${JSON.stringify(want)}`);
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "rsvp-window-"));
fs.copyFileSync(path.join(TOOLS, "window_example.c"), path.join(tmp, "window_example.c"));
for (let width = 1; width <= 10; width++) {
  execFileSync(path.join(REPO, "scripts/assemblyinstruction"),
    ["window_example.c", "-trace", `w${width}.txt`, "-mode", "superscalar", "-n", String(width)], { cwd: tmp, stdio: "ignore" });
  // One line per cycle: cycle, pc, count, "0x20: lw a1,0(t0) | 0x24: ..."
  const cycles = fs.readFileSync(path.join(tmp, `w${width}.txt`), "utf8").trim().split("\n").slice(1)
    .map((line) => line.split("\t")[3].split(" | ").map((i) => {
      const [, pc, text] = /^0x([0-9a-f]+): (.*)$/.exec(i);
      return { pc: parseInt(pc, 16), text: text.replace(/\s*[#<].*$/, "") };
    }));
  const first = cycles.flat().find((i) => i.text === "lw a1,0(t0)").pc;
  const inside = (i) => i.pc >= first && i.pc < first + 4 * EXAMPLE.length;
  const real = cycles.map((group) => group.filter(inside)).filter((group) => group.length);
  if (width === 1)
    check("the figure lists the traced instructions",
      EXAMPLE.map((i) => i.text.replace(/^jal t2,.*/, "jal t2")), real.flat().map((i) => i.text.replace(/^jal t2,.*/, "jal t2")));
  const groups = [];
  for (let at = 0; at < EXAMPLE.length; at += groups.at(-1)) groups.push(issueGroup(EXAMPLE, at, width).count);
  check(`groups at width ${width}`, groups, real.map((g) => g.length));
}
fs.rmSync(tmp, { recursive: true, force: true });

const alu = (rd, ...uses) => ({ text: "", rd, uses, cls: null });
const reason = (list, width) => { const g = issueGroup(list, 0, width); return [g.count, g.reason]; };
check("a launch runs alone", reason([{ ...alu(null, "a1"), launch: true }, alu("a2")], 4), [1, "launch"]);
check("a launch ends the group before it", reason([alu("a1"), alu("a2"), { ...alu(null), launch: true }], 4), [2, "launch"]);
check("a needed result ends the group", reason([alu("a1"), alu("a2", "a1")], 4), [1, "raw"]);
check("zero is never a dependency", reason([alu("zero"), alu("a2", "zero"), alu("a3")], 2), [2, "width"]);
check("two stores share a port", reason([{ ...alu(null, "a1"), cls: "store" }, { ...alu(null, "a2"), cls: "store" }], 4), [1, "port"]);
check("different ports don't clash", reason([{ ...alu(null, "a1"), cls: "a" }, { ...alu(null, "a2"), cls: "b" }, alu("a3")], 2), [2, "width"]);
check("a jump is the last of its group", reason([alu("a1"), { ...alu("ra"), jump: true }, alu("a3")], 4), [2, "jump"]);
check("the program ends", reason([alu("a1")], 4), [1, "end"]);
console.log(`${passed}/${total} window checks pass`);
process.exitCode = passed === total ? 0 : 1;
