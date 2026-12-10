// Screenshots of pages at several widths, for looking at.
//   node site/tools/shots.mjs OUT_DIR [--full] [page ...]
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import puppeteer from "puppeteer-core";
const SITE = process.env.SITE_DIR || path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const args = process.argv.slice(2);
const full = args.includes("--full");
const [out, ...pages] = args.filter((a) => a !== "--full");
const browser = await puppeteer.launch({ executablePath: process.env.CHROME || "/usr/bin/google-chrome", headless: true });
for (const name of pages) {
  for (const [width, height] of [[390, 844], [1366, 768], [1920, 1080]]) {
    const page = await browser.newPage();
    await page.setViewport({ width, height });
    await page.goto(pathToFileURL(path.join(SITE, name)).href, { waitUntil: "load" });
    await page.evaluate(() => document.fonts.ready);
    if (name === "demo.html") {
      await page.click('#program input[value="npu"]');
      await page.click("#run");
      await page.waitForFunction(() => document.body.dataset.run === "done");
    }
    await page.screenshot({ path: path.join(out, `${name.replace(/\W+/g, "-")}-${width}.png`), fullPage: full });
    await page.close();
  }
}
await browser.close();
