// Drives the pages in Chrome: once opened from disk with the network off, and
// once from a local server under /RISCV_CPU/, the way GitHub Pages serves them.
//
//   node site/tools/check_browser.mjs [--base URL] [text in the test name]
//
// --base tests a site that is already online instead.
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";

const TOOLS = path.dirname(fileURLToPath(import.meta.url));
const SITE = process.env.SITE_DIR || path.dirname(TOOLS);
const CHROME = process.env.CHROME || "/usr/bin/google-chrome";

const argv = process.argv.slice(2);
const baseAt = argv.indexOf("--base");
const online = baseAt >= 0 ? argv.splice(baseAt, 2)[1] : null;
const filter = argv[0] || "";

const tests = [];
// options: page (path to open), width, height, js (false = JavaScript off), before(page)
function test(name, options, body) { tests.push({ name, options, body }); }

function assert(condition, message) { if (!condition) throw new Error(message); }
function equal(got, want, what) {
  if (got !== want) throw new Error(`${what}: got ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`);
}
const text = (page, selector) => page.$eval(selector, (e) => e.textContent.trim());
const number = async (page, selector) => Number((await text(page, selector)).replace(/[^0-9]/g, ""));
const recorded = (page, id, mode) => page.evaluate((i, m) => RSVP_RECORDED[i][m], id, mode);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const state = (page, wanted) =>
  page.waitForFunction((s) => document.body.dataset.run === s, { timeout: 30000 }, wanted);

// ------------------------------------------------------------------ all pages

const PAGES = ["index.html", "about.html", "architecture.html", "cruda.html", "demo.html", "timeline.html",
  "code/index.html", "code/cpu.html", "code/superscalar.html", "code/npu.html", "code/gpu.html", "code/tests.html"]
  .filter((p) => fs.existsSync(path.join(SITE, p)));

test("the phone menu opens and closes", { page: "index.html", width: 390, height: 800 }, async (page) => {
  const shown = () => page.$eval('nav[aria-label="Main"]', (n) => n.getBoundingClientRect().height > 0);
  equal(await shown(), false, "menu before the click");
  await page.click(".menu-button");
  equal(await shown(), true, "menu after the click");
  equal(await page.$eval(".menu-button", (b) => b.getAttribute("aria-expanded")), "true", "aria-expanded");
  await page.click(".menu-button");
  equal(await shown(), false, "menu after the second click");
});

for (const name of PAGES) {
  test(`${name} without JavaScript: menu and text are there`, { page: name, width: 390, height: 800, js: false }, async (page) => {
    const menu = await page.$$('nav[aria-label="Main"] a');
    equal(menu.length, 7, "menu links");
    for (const link of menu) assert(await link.boundingBox(), "a menu link is hidden");
    const main = await page.$("#main");
    assert((await main.boundingBox()).height > 300, "the page is empty");
  });
  test(`${name}: no section is cut off or painted over`, { page: name }, async (page) => {
    const bad = await page.$$eval("main section", (all) => all.filter((s) => s.scrollHeight > s.clientHeight + 2 ||
      getComputedStyle(s).backgroundColor !== "rgba(0, 0, 0, 0)").map((s) => s.id || s.querySelector("h2").textContent));
    equal(bad.join(), "", "sections");
  });
  for (const width of [390, 1366]) {
    test(`${name} at ${width} px doesn't scroll sideways`, { page: name, width, height: 800 }, async (page) => {
      const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      assert(wide <= 0, `${wide} px too wide`);
    });
  }
}

// ---------------------------------------------------------------------- demo

async function choose(page, id, width = 0) {
  await page.click(`#program input[value="${id}"]`);
  await page.click(`#mode input[value="${width ? "superscalar" : "scalar"}"]`);
  if (width) await page.$eval("#width", (w, v) => { w.value = v; w.dispatchEvent(new Event("input", { bubbles: true })); }, width);
}

test("demo: fib scalar", { page: "demo.html" }, async (page) => {
  await choose(page, "fib");
  await page.click("#run");
  await state(page, "done");
  assert((await text(page, "#a0")).includes("0x00000037"), "a0 is not 0x37");
  equal(await number(page, "#cycles"), (await recorded(page, "fib", "scalar")).cycles, "cycles");
  equal(await page.$eval("#width", (w) => w.disabled), true, "width is disabled in scalar mode");
});

test("demo: vadd at width 4", { page: "demo.html" }, async (page) => {
  await choose(page, "vadd", 4);
  await page.click("#run");
  await state(page, "done");
  assert((await text(page, "#a0")).includes("0x0000600d"), "a0 is not 0x600d");
  equal(await number(page, "#cycles"), (await recorded(page, "vadd", "w4")).cycles, "cycles");
  assert((await text(page, "#source")).includes("simt_run(vadd, N, &args)"), "the source isn't vadd.c");
  assert((await text(page, "#registers")).includes("0000600d"), "registers don't show a0");
});

test("demo: the matmul prints both cycle counts", { page: "demo.html" }, async (page) => {
  await choose(page, "npu");
  await page.click("#run");
  await state(page, "done");
  equal(await page.$eval("#output", (o) => o.textContent), (await recorded(page, "npu", "scalar")).output, "output");
});

test("demo: the full ViT block", { page: "demo.html" }, async (page) => {
  await choose(page, "vit");
  await page.click("#run");
  await state(page, "done");
  assert((await text(page, "#output")).includes("done: 1735945 cycles in the model"), "wrong total");
});

test("demo: earlier runs stay in the history", { page: "demo.html" }, async (page) => {
  equal((await page.$$("#history tbody tr")).length, 0, "rows before any run");
  await choose(page, "fib");
  await page.click("#run");
  await state(page, "done");
  await choose(page, "vadd", 4);
  await page.click("#run");
  await state(page, "done");
  equal((await page.$$("#history tbody tr")).length, 2, "rows after two runs");
});

test("demo: a second run replaces the first", { page: "demo.html" }, async (page) => {
  await choose(page, "vit");
  await page.click("#run");
  await page.waitForFunction(() => document.querySelector("#output").textContent.includes("layernorm1"), { timeout: 30000 });
  await choose(page, "fib");
  await page.click("#run");
  await state(page, "done");
  await sleep(2500);                       // long enough for the ViT run to have printed more
  assert(!(await text(page, "#output")).includes("step"), "the first run's text is still arriving");
  assert((await text(page, "#a0")).includes("0x00000037"), "the result isn't fib's");
  equal((await page.$$("#history tbody tr")).length, 1, "only the finished run is in the history");
});

test("demo: changing the program while it loads", { page: "demo.html" }, async (page) => {
  await page.evaluate(() => {
    document.querySelector('#program input[value="vit"]').click();
    document.querySelector("#run").click();
    document.querySelector('#program input[value="fib"]').click();
    document.querySelector("#run").click();
  });
  await state(page, "done");
  await sleep(1500);
  assert((await text(page, "#a0")).includes("0x00000037"), "the result isn't fib's");
  equal(await number(page, "#cycles"), (await recorded(page, "fib", "scalar")).cycles, "cycles");
});

test("demo: Stop", { page: "demo.html" }, async (page) => {
  await choose(page, "vit");
  await page.click("#run");
  await state(page, "running");
  await page.click("#stop");
  await page.waitForFunction(() => document.body.dataset.run === "idle", { timeout: 1000 });
  equal((await page.$$("#history tbody tr")).length, 0, "a stopped run is not in the history");
  await choose(page, "fib");
  await page.click("#run");
  await state(page, "done");
});

test("demo: without WebAssembly it shows the recorded result", {
  page: "demo.html", before: (page) => page.evaluateOnNewDocument(() => { delete window.WebAssembly; }),
}, async (page) => {
  await choose(page, "vadd", 4);
  await page.click("#run");
  await state(page, "error");
  const result = await text(page, "#result");
  assert(result.includes("Recorded result"), "the result isn't labelled as recorded");
  equal(await number(page, "#cycles"), (await recorded(page, "vadd", "w4")).cycles, "cycles");
});

test("demo: after leaving and coming Back, choices and source agree", { page: "demo.html" }, async (page) => {
  await choose(page, "npu", 10);
  await page.click('nav[aria-label="Main"] a[href="about.html"]');
  await page.waitForFunction(() => location.pathname.endsWith("about.html"));
  await page.goBack({ waitUntil: "load" });
  await sleep(500);
  const now = await page.evaluate(() => ({
    program: document.querySelector("input[name=program]:checked").value,
    superscalar: document.querySelector("input[name=mode]:checked").value === "superscalar",
    widthOff: document.querySelector("#width").disabled,
    source: document.querySelector("#source").textContent,
  }));
  assert(now.source === await page.evaluate((id) => RSVP_PROGRAMS[id] && RSVP_PROGRAMS[id].source, now.program), `the source shown isn't ${now.program}'s`);
  equal(now.widthOff, !now.superscalar, "width disabled");
});

test("demo: a program file that doesn't load", {
  page: "demo.html", mayFail: "programs/vit.js",
  before: async (page) => { await page.setRequestInterception(true); page.on("request", (r) => r.url().includes("programs/vit.js") ? r.abort() : r.continue()); },
}, async (page) => {
  await choose(page, "vit");
  await page.click("#run");
  await state(page, "error");
  equal(await number(page, "#cycles"), (await recorded(page, "vit", "scalar")).cycles, "cycles");
  assert((await text(page, "#output")).includes("layernorm1"), "the recorded output isn't shown");
  assert(!(await text(page, "#source")).includes("fib"), "the previous program's source is still shown");
});

test("demo: an engine file that doesn't load is named as the reason", {
  page: "demo.html", mayFail: "demo/engine.js",
  before: async (page) => { await page.setRequestInterception(true); page.on("request", (r) => r.url().includes("demo/engine.js") ? r.abort() : r.continue()); },
}, async (page) => {
  await page.click("#run");
  await state(page, "error");
  assert(!(await text(page, "#status")).includes("WebAssembly"), "it blames WebAssembly");
});

// --------------------------------------------------------------------- about

test("about: each part of the diagram explains itself", { page: "about.html" }, async (page) => {
  const visible = () => page.$$eval("#diagram .part-text", (all) => all.filter((e) => e.offsetHeight > 0).map((e) => e.id));
  for (const part of ["npu", "gpu", "memory", "cpu"]) {
    await page.click(`#diagram a[href="#part-${part}"]`);
    equal((await visible()).join(), `part-${part}`, `after a click on ${part}`);
  }
  for (const part of ["gpu", "npu"]) {
    await page.$eval(`#diagram a[href="#part-${part}"]`, (link) => link.focus());
    await page.keyboard.press("Enter");
    equal((await visible()).join(), `part-${part}`, `after Enter on ${part}`);
  }
});

test("about: all four explanations show without JavaScript", { page: "about.html", js: false }, async (page) => {
  const parts = await page.$$("#diagram .part-text");
  equal(parts.length, 4, "explanations");
  for (const part of parts) assert(await part.boundingBox(), "an explanation is hidden");
});

// -------------------------------------------------------------- architecture

for (const [width, height] of [[1920, 1080], [1366, 768], [1024, 768], [390, 844]]) {
  test(`architecture: the slide fits at ${width}x${height}`, { page: "architecture.html", width, height }, async (page) => {
    await page.evaluate(() => document.fonts.ready);
    const problems = await page.evaluate(() => {
      const found = [], slide = document.querySelector("#slide"), outer = slide.getBoundingClientRect();
      if (outer.left < 0 || outer.right > innerWidth + 0.5) found.push("the slide is wider than the window");
      for (const e of slide.querySelectorAll("*")) {
        const r = e.getBoundingClientRect();
        if (r.width === 0 && r.height === 0) continue;         // not shown at this size
        if (r.left < outer.left - 1 || r.right > outer.right + 1 || r.top < outer.top - 1 || r.bottom > outer.bottom + 1)
          found.push(`${e.className || e.tagName} sticks out of the slide`);
        if (e.textContent.trim() && e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0 && getComputedStyle(e).display !== "inline")
          found.push(`text is cut off in "${e.textContent.trim().slice(0, 30)}"`);
      }
      for (const box of slide.querySelectorAll("a")) {
        const r = box.getBoundingClientRect();
        for (const inner of box.querySelectorAll("*")) if (inner.getBoundingClientRect().bottom > r.bottom + 1)
          found.push(`text runs out of the box "${box.textContent.trim().slice(0, 30)}"`);
      }
      return [...new Set(found)];
    });
    equal(problems.join("; "), "", "problems");
    if (width > 1000) {
      const bottom = await page.$eval("#slide", (s) => s.getBoundingClientRect().bottom);
      assert(bottom <= height, `the slide ends at ${Math.round(bottom)} px, below the window`);
    }
  });
}

test("architecture: every block is a link", { page: "architecture.html" }, async (page) => {
  const loose = await page.$$eval("#slide .block", (all) => all.filter((e) => e.tagName !== "A").length);
  equal(loose, 0, "blocks that are not links");
  equal((await page.$$("#slide a.block")).length, 8, "blocks");
});

test("architecture: no full-screen button where it can't work", { page: "architecture.html", js: false }, async (page) => {
  equal(await (await page.$(".slide-tools")).boundingBox(), null, "the button without JavaScript");
});

test("architecture: full screen with the button and with f", { page: "architecture.html" }, async (page) => {
  const full = (want) => page.waitForFunction((w) => !!document.fullscreenElement === w, { timeout: 5000 }, want);
  await page.click("#fullscreen");
  await full(true);
  const box = await page.$eval("#slide", (s) => { const r = s.getBoundingClientRect(); return [r.left, r.top, innerWidth - r.right, innerHeight - r.bottom]; });
  assert(box.every((gap) => gap > -1), `the slide is cut off in full screen: ${box}`);
  await page.evaluate(() => document.exitFullscreen());
  await full(false);
  await page.keyboard.press("f");
  await full(true);
});

// --------------------------------------------------------------- superscalar

test("superscalar: the figure steps through and starts over", { page: "code/superscalar.html" }, async (page) => {
  const rows = (cls) => page.$$eval(`#figure .${cls}`, (all) => all.length);
  equal(await rows("now"), 0, "highlighted before the first step");
  await page.click("#window-next");
  equal(await rows("now"), 3, "instructions in the first group at width 4");
  assert((await text(page, "#window-why")).includes("add a3"), "the reason doesn't name the waiting instruction");
  for (let i = 0; i < 20; i++) if (!(await page.$eval("#window-next", (b) => b.disabled))) await page.click("#window-next");
  equal(await page.$eval("#window-next", (b) => b.disabled), true, "Next is off at the end");
  equal(await rows("done"), 12, "all instructions ran");
  await page.click("#window-reset");
  equal(await rows("done") + await rows("now"), 0, "marked after Reset");
  await page.select("#window-width", "1");
  await page.click("#window-next");
  equal(await rows("now"), 1, "instructions in the first group at width 1");
});

test("superscalar: without JavaScript the result is a table", { page: "code/superscalar.html", js: false }, async (page) => {
  assert(await (await page.$("#window-static table")).boundingBox(), "the table is hidden");
  equal(await page.$("#figure button:not([hidden])") && await (await page.$("#window-live")).boundingBox(), null, "dead controls are visible");
});

// ----------------------------------------------------------------------- GPU

test("gpu: the Workforce figure answers good and bad numbers", { page: "code/gpu.html" }, async (page) => {
  const type = async (value) => {
    await page.$eval("#work-n", (n, v) => { n.value = v; n.dispatchEvent(new Event("input", { bubbles: true })); }, value);
    return { blocks: (await page.$$("#work-sms .work-block")).length, message: await text(page, "#work-message") };
  };
  equal((await type("1000")).blocks, 8, "blocks for 1000");
  equal((await type("1,000")).blocks, 8, "blocks for 1,000");
  for (const bad of ["", "0", "-5", "1.5", "99999999999", "abc"]) {
    const result = await type(bad);
    equal(result.blocks, 0, `blocks for "${bad}"`);
    assert(result.message.length > 10, `no message for "${bad}"`);
  }
  equal((await type("33")).blocks, 2, "blocks for 33, after the bad ones");
  const large = await type("1000000");
  equal(large.blocks, 64, "blocks drawn for a million");
  assert(large.message.includes("7,813"), "the number of blocks for a million is missing");
});

test("gpu: without JavaScript the split is a table", { page: "code/gpu.html", js: false }, async (page) => {
  assert(await (await page.$("#work-static table")).boundingBox(), "the table is hidden");
  equal(await (await page.$("#work-live")).boundingBox(), null, "dead controls are visible");
});

// -------------------------------------------------------------------- runner

function serve() {
  const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2", ".svg": "image/svg+xml" };
  const server = http.createServer((request, response) => {
    const url = decodeURIComponent(new URL(request.url, "http://x").pathname);
    const file = path.join(SITE, url.replace(/^\/RISCV_CPU\//, ""));
    if (!url.startsWith("/RISCV_CPU/") || !file.startsWith(SITE) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, { "content-type": types[path.extname(file)] || "application/octet-stream" });
    fs.createReadStream(file).pipe(response);
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server)));
}

const server = online ? null : await serve();
const bases = online ? [["online", online.replace(/\/?$/, "/")]]
  : [["from disk", pathToFileURL(SITE).href + "/"], ["from a server", `http://127.0.0.1:${server.address().port}/RISCV_CPU/`]];
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true });
let passed = 0, total = 0;
for (const [where, base] of bases) {
  for (const { name, options, body } of tests.filter((t) => t.name.includes(filter))) {
    total++;
    const context = await browser.createBrowserContext();
    const page = await context.newPage();
    const problems = [];
    page.on("pageerror", (e) => problems.push(`script error: ${e.message}`));
    page.on("request", (r) => { if (!/^(data|blob):/.test(r.url()) && !r.url().startsWith(base)) problems.push(`loads ${r.url()}`); });
    page.on("requestfailed", (r) => { if (!options.mayFail || !r.url().includes(options.mayFail)) problems.push(`failed to load ${r.url()}`); });
    try {
      await page.setViewport({ width: options.width || 1366, height: options.height || 900 });
      if (options.js === false) await page.setJavaScriptEnabled(false);
      if (where === "from disk") await page.setOfflineMode(true);
      if (options.before) await options.before(page);
      const response = await page.goto(base + options.page, { waitUntil: "load" });
      if (response && !response.ok() && response.status() !== 0) throw new Error(`HTTP ${response.status()}`);
      await body(page);
      if (problems.length) throw new Error(problems.join("; "));
      passed++;
    } catch (problem) {
      console.log(`FAIL ${name} (${where})\n     ${problem.message}`);
    }
    await context.close();
  }
}
await browser.close();
if (server) server.close();
console.log(`${passed}/${total} browser tests pass`);
process.exitCode = passed === total && total > 0 ? 0 : 1;
