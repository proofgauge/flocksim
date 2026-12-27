// Run this against a local Studio with Playwright installed for testing.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? { executablePath: process.env.CHROMIUM_PATH } : {});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => {
      const image = document.querySelector("#view");
      return image.complete && image.naturalWidth === 1280 && image.naturalHeight === 720 &&
        image.alt.includes("PNG frame 40 ");
    });
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({ width, height: 760 });
      await page.waitForFunction(w => innerWidth === w, width);
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const view = await page.evaluate(() => {
        const fields = [...document.querySelectorAll("input:not([type=hidden]),textarea,select")];
        const missing = fields.filter(el => {
          const named = [...el.labels].some(label =>
            label.control === el && label.textContent.trim() !== "");
          return !named && !el.getAttribute("aria-label")?.trim();
        });
        const controls = [...fields, ...document.querySelectorAll("button, a[href]")];
        const outside = controls.filter(el => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && (r.left < -2 || r.right > innerWidth + 2);
        });
        return {
          pageWidth: document.documentElement.scrollWidth,
          preview: Math.max(...[...document.images].map(i => i.clientWidth)),
          count: fields.length,
          unlabeled: missing.map(el => el.id),
          outside: outside.map(el => el.id || el.textContent.trim()),
        };
      });
      assert.ok(view.count > 0);
      assert.deepEqual(view.unlabeled, [], "Fields need an accessible name");
      assert.deepEqual(view.outside, [], "Controls must fit at " + width + " px");
      assert.equal(view.pageWidth, width);
      assert.ok(view.preview >= Math.min(200, width * 0.6), JSON.stringify(view));
    }
    const label = page.locator('label[for="seed"]');
    await label.click();
    assert.ok(await page.locator('#seed').evaluate(el => document.activeElement === el));
    // Compare the downloaded bytes to the full-size response, including on
    // Firefox and WebKit where the browser picks its own local temp path.
    const seed = "9007199254740993";
    await page.getByRole("button", {name:"Preview PNG"}).waitFor();
    await page.locator("#seed").fill(seed);
    await page.locator("#count").evaluate(input => {
      input.value = "5";
      input.dispatchEvent(new Event("input", {bubbles:true}));
    });
    await page.locator("#frame").fill("7");
    const stillRequests = [];
    page.on("request", req => {
      if (new URL(req.url()).pathname === "/api/export") stillRequests.push(req.postDataJSON());
    });
    const full = page.waitForResponse(res => new URL(res.url()).pathname === "/api/export");
    await page.locator("#still").click();
    const response = await full;
    assert.equal(response.status(), 200);
    await page.waitForFunction(() => {
      const image = document.querySelector("#view");
      return !image.hasAttribute("data-stale") && image.naturalWidth === 1280 &&
        image.naturalHeight === 720 && image.alt.includes("frame 7 ");
    });
    // Inspect the actual image in the page. A browser may discard the body
    // of a response marked as an attachment in its network inspector.
    const digest = await page.locator("#view").evaluate(async image => {
      const data = await (await fetch(image.src)).arrayBuffer();
      if (!data.byteLength) throw new Error("Empty PNG preview");
      return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", data)));
    });
    const download = page.waitForEvent("download");
    await page.locator('[data-fmt="png"]').click();
    const file = await download;
    assert.equal(file.suggestedFilename(), "flocksim-starling-murmuration.png");
    const saved = await require("node:fs/promises").readFile(await file.path());
    const actual = require("node:crypto").createHash("sha256").update(saved).digest();
    assert.ok(actual.equals(Buffer.from(digest)), "Downloaded PNG must match the preview bytes");
    assert.equal(stillRequests.length, 1);
    assert.equal(stillRequests[0].seed, seed);
    assert.equal(stillRequests[0].frame, 7);
    await page.locator("#preview").click();
    await page.waitForFunction(() => {
      const image = document.querySelector("#view");
      return !image.hasAttribute("data-stale") && image.naturalWidth === 480 &&
        image.naturalHeight === 270 && image.alt.includes("loop at 24 fps");
    });
    await page.locator("#seed").fill("");
    await page.locator("#still").click();
    await page.waitForFunction(() => document.querySelector("#status").textContent.includes("integer seed"));
    assert.equal(await page.locator("#view[data-stale]").count(), 1);
    assert.equal(stillRequests.length, 1);
    assert.deepEqual(errors, []);
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
