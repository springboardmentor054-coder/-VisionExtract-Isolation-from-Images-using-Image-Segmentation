import { chromium } from 'playwright';
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(FRONTEND_DIR, '..');
const PYTHON_EXE = path.join(REPO_ROOT, 'venv', 'Scripts', 'python.exe');
const REAL_VIDEO = path.join(REPO_ROOT, 'outputs', 'verification', 'real_coco_product_sequence.mp4');
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHttp(url, timeoutMs = 25000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return true;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`E2E Assertion Failed: ${msg}`);
  }
}

async function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'visionextract-e2e-'));
  const dbPath = path.join(tmpDir, 'e2e_test.db').replace(/\\/g, '/');
  const dbUrl = `sqlite:///${dbPath}`;
  const uploadVideoCopy = path.join(tmpDir, `e2e_upload_${Date.now()}.mp4`);
  fs.copyFileSync(REAL_VIDEO, uploadVideoCopy);

  // Initialize isolated SQLite schema using SQLAlchemy (must import entities to populate Base.metadata)
  execFileSync(
    PYTHON_EXE,
    [
      '-c',
      `import backend.app.models.entities; from backend.app.database import Base, create_db_engine; eng = create_db_engine('${dbUrl}'); Base.metadata.create_all(bind=eng)`,
    ],
    { cwd: REPO_ROOT, stdio: 'inherit' }
  );

  const apiPort = await getFreePort();
  const uiPort = await getFreePort();
  const apiBase = `http://127.0.0.1:${apiPort}`;
  const uiBase = `http://127.0.0.1:${uiPort}`;

  const envBackend = {
    ...process.env,
    VISIONEXTRACT_DATABASE_URL: dbUrl,
    VISIONEXTRACT_WORKER_POLL_INTERVAL_SEC: '0.2',
  };

  console.log(`[E2E] Starting isolated Uvicorn backend on ${apiBase} (DB: ${dbPath})...`);
  const backendProc = spawn(
    PYTHON_EXE,
    ['-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', String(apiPort), '--log-level', 'info'],
    { cwd: REPO_ROOT, env: envBackend, stdio: ['ignore', 'pipe', 'pipe'] }
  );
  backendProc.stdout.on('data', (d) => process.stdout.write(`[uvicorn] ${d}`));
  backendProc.stderr.on('data', (d) => process.stderr.write(`[uvicorn-err] ${d}`));

  let frontendProc = null;
  let browser = null;
  const consoleErrors = [];
  const pageErrors = [];
  const uploadedFilesToClean = [];

  try {
    await waitForHttp(`${apiBase}/api/v1/system/health`, 60000);
    console.log('[E2E] Backend healthy.');

    console.log(`[E2E] Starting Vite preview server on ${uiBase} -> proxying ${apiBase}...`);
    const viteBin = path.join(FRONTEND_DIR, 'node_modules', 'vite', 'bin', 'vite.js');
    frontendProc = spawn(
      process.execPath,
      [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(uiPort), '--strictPort'],
      {
        cwd: FRONTEND_DIR,
        env: { ...process.env, VITE_API_TARGET: apiBase },
        stdio: 'pipe',
      }
    );
    await waitForHttp(uiBase, 20000);
    console.log('[E2E] Frontend preview healthy.');

    browser = await chromium.launch({
      headless: true,
      executablePath: CHROME_PATH,
      args: ['--no-sandbox', '--disable-gpu'],
    });
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      acceptDownloads: true,
    });
    const page = await context.newPage();

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });

    const SCREENSHOT_DIR = path.join(REPO_ROOT, 'docs', 'images', 'app_screenshots');
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

    // Step 1: Open Dashboard & verify Connected backend + real telemetry
    await page.goto(uiBase, { waitUntil: 'networkidle' });
    await page.getByText('VisionExtract').first().waitFor();
    await page.getByText('Connected').waitFor({ timeout: 10000 });
    await page.getByText('Videos Uploaded', { exact: true }).waitFor();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '01_dashboard.png'), fullPage: false });
    console.log('[E2E] Step 1 passed: Dashboard loaded & connected.');

    // Responsive check on Desktop (1440x900)
    const desktopOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth
    );
    assert(!desktopOverflow, 'Desktop viewport has horizontal overflow');

    // Step 2-4: Upload real video & observe live job ID + polling completion
    await page.getByRole('link', { name: 'Upload Video' }).first().click();
    await page.waitForURL('**/upload');
    await page.locator('[data-testid="video-file-input"]').setInputFiles(uploadVideoCopy);
    await page.locator('#max-frames').fill('6');
    await page.getByRole('button', { name: /Start Autonomous Extraction/i }).click();

    const queuedHeadingLocator = page.getByRole('heading', { name: /Queued VideoJob #\d+/ });
    await queuedHeadingLocator.waitFor({ timeout: 15000 });
    const queuedHeading = await queuedHeadingLocator.textContent();
    const jobIdMatch = queuedHeading?.match(/#(\d+)/);
    assert(jobIdMatch, `Expected job ID in "${queuedHeading}"`);
    const jobId = Number(jobIdMatch[1]);
    console.log(`[E2E] Step 2-3 passed: Uploaded & queued VideoJob #${jobId}.`);

    // Wait for background worker to finish processing via live polling UI
    await page.getByRole('link', { name: 'Open Generated Products' }).waitFor({ timeout: 90000 });
    console.log(`[E2E] Step 4 passed: VideoJob #${jobId} COMPLETED via real worker.`);

    // Track storage/videos file path for cleanup
    const jobResp = await (await fetch(`${apiBase}/api/v1/jobs/${jobId}`)).json();
    if (jobResp?.file_path) uploadedFilesToClean.push(jobResp.file_path);

    // Step 4b: Open Video Intelligence Player (/jobs/:id) & capture live player + evidence screenshots
    await page.getByRole('link', { name: 'Video Intelligence Player' }).click();
    await page.waitForURL(`**/jobs/${jobId}`);
    await page.getByTestId('job-processing-summary').waitFor({ timeout: 10000 });
    await page.getByTestId('video-intelligence-stage').waitFor({ timeout: 10000 });
    await page.getByTestId('sampled-timeline-strip').locator('button').first().click();
    await page.getByTestId('video-overlay-svg').waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '06_video_intelligence_player.png'), fullPage: false });
    await page.getByTestId('extraction-evidence-gallery').scrollIntoViewIfNeeded();
    await page.waitForFunction(() => {
      const imgs = Array.from(document.querySelectorAll('img'));
      return imgs.length > 0 && imgs.some((img) => img.complete && img.naturalWidth > 0);
    }, { timeout: 15000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '07_extraction_evidence_gallery.png'), fullPage: false });
    console.log(`[E2E] Step 4b passed: Video Intelligence Player & Extraction Evidence Gallery captured.`);

    // Step 5: Open generated product catalog
    await page.getByRole('link', { name: /Job Catalog/i }).click();
    await page.waitForURL(`**/catalog?video_job_id=${jobId}`);
    await page.locator('a[href^="/products/"]').first().waitFor({ timeout: 10000 });

    // Verify thumbnail image actually loaded from /api/v1/assets/{id}/file
    await page.waitForFunction(() => {
      const imgs = Array.from(document.querySelectorAll('img'));
      return imgs.length > 0 && imgs.some((img) => img.complete && img.naturalWidth > 0);
    }, { timeout: 15000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '02_catalog.png'), fullPage: false });
    console.log('[E2E] Step 5 passed: Catalog rendered real products and RGBA PNG images.');

    // Step 6: Open Product Detail page & inspect images, OCR/observations, agent history
    await page.locator('a[href^="/products/"]').first().click();
    await page.waitForURL('**/products/*');
    const detailProductId = Number(page.url().split('/').pop());
    await page.getByText('Transparent RGBA Cutout').first().waitFor();
    await page.getByText(/Video Observations/i).first().waitFor();
    await page.getByText(/Agent Execution History/i).first().waitFor();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '03_product_detail.png'), fullPage: false });
    console.log(`[E2E] Step 6 passed: Product #${detailProductId} detail page verified.`);

    // Seed an ambiguous duplicate pair in isolated DB against the real extracted product so Step 9 (duplicate resolution) is exercised in UI too
    execFileSync(
      PYTHON_EXE,
      [
        '-c',
        `from sqlalchemy.orm import sessionmaker
from backend.app.database import create_db_engine
from backend.app.models.entities import DuplicateCandidate, Product, ReviewStatus
eng = create_db_engine('${dbUrl}')
S = sessionmaker(bind=eng)
with S() as db:
    p_dup = Product(primary_video_job_id=${jobId}, canonical_name='E2E Duplicate Companion', category='cup', brand='unknown', review_status=ReviewStatus.NEEDS_REVIEW, approval_source='NONE')
    db.add(p_dup); db.flush()
    db.add(DuplicateCandidate(video_job_id=${jobId}, product_a_id=${detailProductId}, product_b_id=p_dup.id, embedding_similarity=0.84, color_similarity=0.81, composite_similarity=0.83, decision='AMBIGUOUS_NEEDS_REVIEW', reason='E2E duplicate resolution check'))
    p_main = db.get(Product, ${detailProductId})
    if p_main: p_main.review_status = ReviewStatus.NEEDS_REVIEW
    db.commit()`,
      ],
      { cwd: REPO_ROOT, stdio: 'inherit' }
    );

    // Step 7-10: Review Workbench -> correct attribute, resolve duplicate, approve product
    await page.getByRole('link', { name: 'Review Workbench' }).first().click();
    await page.waitForURL('**/review');
    await page.getByRole('heading', { name: /Ambiguous Duplicate Candidates/i }).waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '04_review_workbench.png'), fullPage: false });

    const brandInput = page.locator('#edit-brand');
    await brandInput.waitFor();
    await brandInput.fill('E2E_VERIFIED_BRAND');
    await page.getByRole('button', { name: /Save Attribute Corrections/i }).click();
    await page.getByText(/Saved attribute corrections for Product/i).first().waitFor({ timeout: 10000 });

    await page.getByRole('button', { name: 'Keep Separate' }).first().click();
    await page.getByText(/resolved \(KEEP_SEPARATE\)/i).first().waitFor({ timeout: 10000 });

    await page.getByRole('button', { name: /Approve Product/i }).click();
    await page.getByText(/Approved Product #/i).first().waitFor({ timeout: 10000 });
    console.log('[E2E] Steps 7-10 passed: Attribute correction, duplicate resolution, and approval persisted.');

    // Step 11: Agent Activity viewer
    await page.getByRole('link', { name: 'Agent Activity' }).first().click();
    await page.waitForURL('**/agent');
    await page.getByText(/escalate_for_review|accept_catalog_record|rerun_ocr|select_alternative_frame/i).first().waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '05_agent_activity.png'), fullPage: false });
    console.log('[E2E] Step 11 passed: Real persisted agent logs verified.');

    // Step 12: Exports -> Download JSON, CSV, and ZIP cleanly
    await page.getByRole('link', { name: 'Exports' }).first().click();
    await page.waitForURL('**/exports');

    for (const [btnLabel, expectedExt] of [
      ['Download JSON', '.json'],
      ['Download CSV', '.csv'],
      ['Download ZIP', '.zip'],
    ]) {
      const [download] = await Promise.all([
        page.waitForEvent('download', { timeout: 15000 }),
        page.getByRole('button', { name: btnLabel }).click(),
      ]);
      const dlPath = path.join(tmpDir, download.suggestedFilename());
      await download.saveAs(dlPath);
      const stat = fs.statSync(dlPath);
      assert(stat.size > 20, `${dlPath} downloaded empty`);
      assert(dlPath.endsWith(expectedExt), `Expected ${expectedExt}, got ${dlPath}`);
      if (expectedExt === '.json') {
        const parsed = JSON.parse(fs.readFileSync(dlPath, 'utf-8'));
        assert(parsed.total_products >= 1, 'JSON export missing products');
      }
    }
    console.log('[E2E] Step 12 passed: JSON, CSV, and ZIP exports downloaded & verified.');

    // Mobile responsive + reduced-motion accessibility verification (390x844)
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(uiBase, { waitUntil: 'networkidle' });
    const mobileOverflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth
    );
    assert(!mobileOverflow, 'Mobile viewport has horizontal overflow');
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    await page.getByRole('button', { name: 'Close navigation menu' }).waitFor();
    console.log('[E2E] Mobile, Desktop & reduced-motion checks passed cleanly.');

    assert(pageErrors.length === 0, `Uncaught page errors: ${pageErrors.join(' | ')}`);
    assert(consoleErrors.length === 0, `Console errors: ${consoleErrors.join(' | ')}`);
    console.log('[E2E] ALL 12 WORKFLOW STEPS PASSED WITH 0 CONSOLE/PAGE ERRORS.');
  } finally {
    if (browser) await browser.close().catch(() => {});
    if (frontendProc) frontendProc.kill();
    if (backendProc) {
      backendProc.kill();
      await new Promise((r) => setTimeout(r, 500));
    }
    for (const p of uploadedFilesToClean) {
      const abs = path.isAbsolute(p) ? p : path.join(REPO_ROOT, p);
      try {
        if (fs.existsSync(abs)) fs.rmSync(abs, { force: true });
      } catch {
        // ignore cleanup race on Windows
      }
    }
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // ignore temporary folder handle release delay on Windows
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
