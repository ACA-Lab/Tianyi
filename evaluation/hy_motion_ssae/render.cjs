const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { chromium } = require("playwright");

async function render() {
  const [url, manifest, output] = process.argv.slice(2);
  const rows = JSON.parse(fs.readFileSync(manifest, "utf8"));
  const frames = Array.from({ length: 15 }, (_, i) => i * 8).concat(119);
  const browser = await chromium.launch({
    executablePath: chromium.executablePath(),
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--enable-webgl", "--enable-unsafe-swiftshader",
           "--ignore-gpu-blocklist", "--use-gl=angle", "--use-angle=swiftshader"],
  });
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "hy-frames-"));
  try {
    const page = await browser.newPage({ viewport: { width: 320, height: 320 }, deviceScaleFactor: 1 });
    for (const { idx } of rows) {
      await page.goto(`${url}/${idx}.html`, { waitUntil: "domcontentloaded" });
      await page.waitForFunction(() => document.querySelector("#totalFrames")?.textContent === "120"
        && document.querySelector("#loadingStatus")?.classList.contains("hidden"), null, { timeout: 60000 });
      await page.waitForFunction(() => Number(document.querySelector("#currentFrame").textContent) > 5);
      await page.keyboard.press("Space");
      await page.addStyleTag({ content: ".control-overlay,.loading-overlay{display:none!important}" });
      for (const [i, frame] of frames.entries()) {
        await page.evaluate(f => window.setMotionFrame(f), frame);
        await page.waitForFunction(f => document.querySelector("#currentFrame").textContent === String(f), frame);
        await page.waitForTimeout(12);
        await page.locator("#vis3d canvas").screenshot({ path: path.join(dir, `frame${String(i).padStart(2,"0")}.png`) });
      }
      execFileSync("ffmpeg",["-v","error","-y","-framerate","4","-i",path.join(dir,"frame%02d.png"),
        "-an","-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p","-threads","10",path.join(output,`${idx}.mp4`)]);
    }
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
    await browser.close();
  }
}
render().catch(error => { console.error(error); process.exitCode = 1; });
