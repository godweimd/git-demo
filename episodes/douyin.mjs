import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';

const episodes = fileURLToPath(new URL('.', import.meta.url));
const uploadUrl = 'https://creator.douyin.com/creator-micro/content/upload?enter_from=publish';

// Concise <=30-char Douyin titles for episodes whose main title exceeds Douyin's 30-char limit.
const DOUYIN_TITLE_OVERRIDES = {
  S1E02: '大数定律救不了机器学习？从霍夫丁引理到VC维推导出过拟合起源',
  S1E04: '只跑4个随机种子为什么不能再套1.96？戈塞特与t分布',
  S2E01: '大模型为什么全在用交叉熵？从费雪1912年最大似然估计说起',
  S2E02: '估计精度的天花板：从Fisher信息到Cramér-Rao',
  S2E03: '为什么先验会变成正则化？贝叶斯定理、L1/L2与不确定性',
  S2E05: 'EM算法与变分推断：看不见的变量怎么估？从混杂螃蟹到VAE',
  S2E06: '马尔可夫链与MCMC：算不出总和，如何在天文数字空间里寻宝？',
  S3E01: '女士品茶与假设检验：从八杯奶茶到AI实验与新药审批红线',
  S3E02: '给死三文鱼测出“显著情绪”？一集讲透多重检验灾难与FDR',
  S3E03: '大模型最后一层是逻辑回归？从高尔顿身高到Softmax全推导',
  S3E04: '失访的人为什么不能删？从二战弹孔零跳步讲透生存分析与Cox',
  S3E05: '用数据自己估误差？零跳步讲透Bootstrap与置换检验',
  S3E06: '两组全赢合并反输？一集讲透因果推断、辛普森悖论与倾向性评分',
  S4E01: '1000维橘子99.996%是皮？高维几何、JL证明与大模型',
  S4E02: '三维以上样本均值不再最优？斯坦因悖论、AdamW与转录组',
  S4E03: '只训万分之一参数撬动千亿大模型？PCA、SVD与LoRA',
};

function section(markdown, heading) {
  return markdown.split(/^##\s+/m).slice(1).find(part => heading.test(part.split('\n')[0]))
    ?.split('\n').slice(1).join('\n').replace(/^---\s*$/gm, '').trim();
}

function cleanPlainText(text) {
  return text
    .replace(/\$\$([\s\S]*?)\$\$/g, '')
    .replace(/\$([^$\n]+)\$/g, (_, inner) => inner
      .replace(/\\hat\{([^}]+)\}/g, '$1_hat')
      .replace(/\\bar\{([^}]+)\}/g, '$1_bar')
      .replace(/\\text\{([^}]+)\}/g, '$1')
      .replace(/\\(?:to|rightarrow)/g, '→')
      .replace(/\\(?:le|leq)/g, '≤')
      .replace(/\\(?:ge|geq)/g, '≥')
      .replace(/\\times/g, '×')
      .replace(/\\sigma/g, 'σ')
      .replace(/\\mu/g, 'μ')
      .replace(/\\varepsilon|\\epsilon/g, 'ε')
      .replace(/\\beta/g, 'β')
      .replace(/\\alpha/g, 'α')
      .replace(/\\theta/g, 'θ')
      .replace(/\\infty/g, '∞')
      .replace(/\\top/g, 'T')
      .replace(/\\mid/g, '|')
      .replace(/\\[a-zA-Z]+/g, '')
      .replace(/[{}]/g, ''))
    .replace(/\*\*|\x60/g, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/[ \t]+/g, ' ')
    .trim();
}

function listAllEpisodes() {
  return readdirSync(episodes, { withFileTypes: true })
    .filter(e => e.isDirectory() && /^S\d+E\d+_/i.test(e.name))
    .map(e => e.name.split('_')[0].toUpperCase())
    .sort();
}

function buildPaddedCover4x3(episode, coverPath) {
  const outDir = join(tmpdir(), 'cinekit_douyin_covers');
  mkdirSync(outDir, { recursive: true });
  const outPath = join(outDir, `${episode}_cover_4x3.jpg`);
  // Sample top-left (2,2) RGB pixel so the 4:3 letterbox blends seamlessly with the dark background.
  const sample = spawnSync('ffmpeg', [
    '-v', 'error', '-i', coverPath,
    '-vf', 'crop=1:1:2:2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
  ], { windowsHide: true });
  let hex = '0x060910';
  if (!sample.error && sample.status === 0 && sample.stdout.length >= 3) {
    hex = '0x' + Buffer.from(sample.stdout.subarray(0, 3)).toString('hex');
  }
  const pad = spawnSync('ffmpeg', [
    '-y', '-v', 'error', '-i', coverPath,
    '-vf', `pad=1280:960:0:120:${hex}`, '-q:v', '2', outPath,
  ], { encoding: 'utf8', windowsHide: true });
  if (pad.error || pad.status !== 0) {
    throw new Error(`ffmpeg 生成 4:3 封面失败 (${episode})：${pad.error?.message ?? pad.stderr}`);
  }
  return outPath;
}

export function prepareEpisode(episode, { buildCover = false } = {}) {
  const code = episode.toUpperCase();
  if (!/^S\d+E\d+$/.test(code)) throw new Error('请指定集号，例如 S1E02。');
  const directory = readdirSync(episodes, { withFileTypes: true }).find(
    entry => entry.isDirectory() && entry.name.startsWith(code + '_'),
  )?.name;
  if (!directory) throw new Error('找不到集号 ' + code + '。');

  const root = join(episodes, directory);
  const source = join(root, 'DESCRIPTION.md');
  if (!existsSync(source)) throw new Error(code + ' 缺少 DESCRIPTION.md。');
  const markdown = readFileSync(source, 'utf8').replace(/\r\n/g, '\n');
  const rawTitle = markdown.match(/^\s*-\s+\*\*主标题\*\*[：:]\s*(.+)$/m)?.[1].trim();
  const subtitle = markdown.match(/^\s*-\s+\*\*副标题\*\*[：:]\s*(.+)$/m)?.[1].trim() ?? `钟形之外 ${code}`;
  const filename = markdown.match(/\*\*对应(?:定稿)?成片\*\*[：:]\s*\x60([^/\\\x60]+\.mp4)\x60/iu)?.[1];
  const chinese = section(markdown, /中文简介/);
  const rawTags = [...(section(markdown, /标签/) ?? '').matchAll(/\x60([^\x60\n]+)\x60/g)]
    .map(([, tag]) => tag.trim().replace(/\s+/g, ''));

  if (!rawTitle || !filename || !chinese) {
    throw new Error(code + ' 请检查 DESCRIPTION.md 的主标题、对应成片和中文简介。');
  }
  const title = DOUYIN_TITLE_OVERRIDES[code] ?? rawTitle;
  if (title.length > 30) {
    throw new Error(`${code} 抖音标题超过 30 字 (${title.length})：${title}`);
  }

  const video = join(root, filename);
  if (!existsSync(video)) throw new Error(`${code} 找不到视频文件：${video}`);
  const rawCover = join(root, 'cover.jpg');
  if (!existsSync(rawCover)) throw new Error(`${code} 找不到封面文件：${rawCover}`);

  // Build concise Douyin description: opening paragraph + subtitle + chapter timestamps (if fits)
  const introBlock = chinese
    .replace(/^\*\*简介正文\*\*\s*/m, '')
    .trim()
    .split(/\n\n/)[0];
  const cleanIntro = cleanPlainText(introBlock);
  const chapterLines = chinese.split('\n')
    .filter(line => /^\d{2,}:\d{2}(?::\d{2})?\s+.+$/.test(line.trim()))
    .map(line => line.trim());

  // Pick up to 5 hashtags, always ensuring "钟形之外" is included
  const tags = [];
  for (const t of rawTags) {
    if (tags.length >= 4) break;
    if (t && t !== '钟形之外' && !tags.includes(t)) tags.push(t);
  }
  tags.push('钟形之外');
  const tagTextLen = tags.reduce((sum, t) => sum + t.length + 2, 0);

  let description = `${cleanIntro}\n${subtitle}`;
  if (chapterLines.length) {
    const withChapters = `${description}\n\n章节：\n${chapterLines.join('\n')}`;
    if (withChapters.length + tagTextLen + 2 <= 960) {
      description = withChapters;
    }
  }
  if (description.length + tagTextLen + 2 > 980) {
    description = description.slice(0, 970 - tagTextLen).trimEnd() + '…';
  }

  const cover = buildCover ? buildPaddedCover4x3(code, rawCover) : rawCover;
  return { code, title, description, tags, video, cover, chapters: chapterLines.length };
}

async function waitFor(read, seconds, message) {
  const deadline = Date.now() + seconds * 1000;
  do {
    const value = await read();
    if (value) return value;
    await delay(400);
  } while (Date.now() < deadline);
  throw new Error(message);
}

async function getBrowserBase() {
  const edge = join(process.env['ProgramFiles(x86)'], 'Microsoft', 'Edge', 'Application', 'msedge.exe');
  const profile = join(process.env.LOCALAPPDATA, 'Cinekit', 'DouyinEdge');
  const portFile = join(profile, 'DevToolsActivePort');

  async function endpoint() {
    if (!existsSync(portFile)) return;
    const [port, browserPath] = readFileSync(portFile, 'utf8').trim().split(/\r?\n/);
    const base = 'http://127.0.0.1:' + port;
    try {
      const response = await fetch(base + '/json/version', { signal: AbortSignal.timeout(1500) });
      const version = await response.json();
      if (version.webSocketDebuggerUrl?.endsWith(browserPath)) return base;
    } catch {
      // Closed Edge process can leave a stale port file.
    }
  }
  let base = await endpoint();
  if (!base) {
    if (!existsSync(edge)) throw new Error('在 Windows 标准目录找不到 Microsoft Edge。');
    const child = spawn(edge, ['--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', uploadUrl],
      { detached: true, stdio: 'ignore' });
    child.unref();
    base = await waitFor(endpoint, 15, '无法连接独立 DouyinEdge 窗口。');
  }
  return base;
}

async function getCreatorTabWs(base) {
  const tabs = await (await fetch(base + '/json/list', { signal: AbortSignal.timeout(5000) })).json();
  const existing = tabs.find(t => t.type === 'page' && t.url.includes('creator.douyin.com/creator-micro/content/'))
    ?? tabs.find(t => t.type === 'page' && t.url.includes('creator.douyin.com'));
  if (existing) return existing.webSocketDebuggerUrl;
  const response = await fetch(base + '/json/new?' + encodeURIComponent(uploadUrl),
    { method: 'PUT', signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error('Edge 无法打开抖音创作者中心标签页。');
  return (await response.json()).webSocketDebuggerUrl;
}

async function connect(url) {
  const socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', () => reject(new Error('无法连接 DouyinEdge 标签页。')), { once: true });
  });
  let nextId = 0;
  socket.addEventListener('message', event => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.method === 'Page.javascriptDialogOpening') {
        socket.send(JSON.stringify({ id: ++nextId, method: 'Page.handleJavaScriptDialog', params: { accept: true } }));
      }
    } catch {}
  });
  function send(method, params = {}) {
    const id = ++nextId;
    const signal = AbortSignal.timeout(20000);
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('Edge 无响应：' + method)), { once: true });
      socket.addEventListener('message', function receive(event) {
        const reply = JSON.parse(event.data);
        if (reply.id !== id) return;
        socket.removeEventListener('message', receive);
        if (reply.error) reject(new Error(reply.error.message));
        else resolve(reply.result);
      }, { signal });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(fn, ...args) {
    const { result, exceptionDetails } = await send('Runtime.evaluate', {
      expression: '(' + fn.toString() + ')(...' + JSON.stringify(args) + ')',
      returnByValue: true,
    });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  }
  async function click(point) {
    for (const type of ['mousePressed', 'mouseReleased']) {
      await send('Input.dispatchMouseEvent', { ...point, type, button: 'left', clickCount: 1 });
    }
  }
  async function key(k, code, vk) {
    for (const type of ['keyDown', 'keyUp']) {
      await send('Input.dispatchKeyEvent', { type, key: k, code, windowsVirtualKeyCode: vk });
    }
  }
  return { send, evaluate, click, key, close: () => socket.close() };
}

async function checkSecurityBlock(browser) {
  const blocked = await browser.evaluate(() => {
    const txt = document.body?.innerText ?? '';
    const hasVerifyModal = Boolean(
      document.querySelector('iframe[src*="verify"], iframe[src*="captcha"], [class*="captcha-verify"]')
    );
    if (hasVerifyModal || /请完成安全验证|滑动拼图|短信验证码登录|扫码登录/.test(txt)) {
      return txt.slice(0, 300);
    }
    return null;
  });
  if (blocked) {
    throw new Error('检测到抖音登录或安全验证弹窗，已立即停止（请在 Edge 中手动完成）：\n' + blocked);
  }
}

export async function publishEpisode(post, browser, { autoPublish = false } = {}) {
  const { send, evaluate, click, key } = browser;
  await send('Page.enable');
  await send('DOM.enable');
  await send('Page.bringToFront');

  // 1. Navigate to upload page
  await send('Page.navigate', { url: uploadUrl });
  await waitFor(() => evaluate(() => {
    if (/login|passport/.test(location.href)) return 'login';
    return location.href.includes('/creator-micro/content/upload') &&
      Boolean(document.querySelector('input[type="file"][accept*="mp4"]'));
  }), 25, '未能加载抖音视频上传页，请检查 Edge 窗口。');
  await checkSecurityBlock(browser);
  await delay(1000);

  // Dismiss any stale "你还有上次未发布的视频，是否继续编辑？" banner by clicking 放弃
  const giveUpPt = await evaluate(() => {
    const el = [...document.querySelectorAll('span,button,a')].find(
      e => e.offsetParent && e.textContent.trim() === '放弃' && /give-up|draft|hint/i.test(e.className || e.parentElement?.className || ''),
    );
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
  if (giveUpPt) {
    await click(giveUpPt);
    await delay(800);
  }

  // 2. Select video file via CDP DOM.setFileInputFiles
  const doc = await send('DOM.getDocument', { depth: -1 });
  const { nodeId: fileNodeId } = await send('DOM.querySelector', {
    nodeId: doc.root.nodeId,
    selector: 'input[type="file"][accept*="mp4"]',
  });
  if (!fileNodeId) throw new Error('找不到抖音视频上传文件控件。');
  await send('DOM.setFileInputFiles', { nodeId: fileNodeId, files: [post.video] });
  console.log(`[${post.code}] 已提交视频 ${basename(post.video)}，等待进入发布表单并上传完成...`);

  // 3. Wait for redirect to post/video form AND full upload completion ("重新上传" appears & no "取消上传")
  await waitFor(() => evaluate(() => {
    if (!location.href.includes('/creator-micro/content/post/video')) return false;
    const text = document.body.innerText;
    if (/上传失败|上传出错/.test(text)) throw new Error('抖音显示视频上传失败，请检查 Edge 窗口。');
    const titleReady = Boolean(document.querySelector('input[placeholder*="作品标题"]')?.offsetParent);
    const editorReady = Boolean(document.querySelector('.zone-container[contenteditable="true"]')?.offsetParent);
    const uploadDone = text.includes('重新上传') && !text.includes('取消上传');
    return titleReady && editorReady && uploadDone;
  }), 600, `[${post.code}] 等待视频上传完成超时。`);
  await checkSecurityBlock(browser);
  await delay(1500);
  console.log(`[${post.code}] 视频上传完成，开始设置 4:3 横封面...`);

  // 4. Upload 4:3 horizontal cover (click the coverControl card directly, retry up to 3 times)
  const MODAL_SEL = '.dy-creator-content-modal, .semi-modal, [role="dialog"]';
  let modalOpened = false;
  for (let attempt = 0; attempt < 3 && !modalOpened; attempt++) {
    const horizPt = await evaluate(() => {
      const box = [...document.querySelectorAll('[class*="coverControl"]')].find(
        el => el.offsetParent && el.innerText.includes('横封面'),
      );
      if (!box) return null;
      box.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = box.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height * 0.4 };
    });
    if (!horizPt) throw new Error(`[${post.code}] 找不到横封面设置入口。`);
    await click(horizPt);
    try {
      await waitFor(() => evaluate(sel => {
        const modal = [...document.querySelectorAll(sel)].find(m => m.offsetParent && m.innerText.includes('设置横封面'));
        return Boolean(modal);
      }, MODAL_SEL), 8, '');
      modalOpened = true;
    } catch {
      await delay(1000);
    }
  }
  if (!modalOpened) throw new Error(`[${post.code}] 封面设置弹窗未打开。`);
  await delay(600);

  const uploadTabPt = await evaluate(sel => {
    const modal = [...document.querySelectorAll(sel)].find(m => m.offsetParent && m.innerText.includes('设置横封面'));
    const el = [...modal.querySelectorAll('*')].find(e => e.childNodes.length === 1 && e.textContent.trim() === '上传封面');
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  }, MODAL_SEL);
  if (uploadTabPt) {
    await click(uploadTabPt);
    await delay(600);
  }

  const modalDoc = await send('DOM.getDocument', { depth: -1 });
  const { nodeIds: coverInputs } = await send('DOM.querySelectorAll', {
    nodeId: modalDoc.root.nodeId,
    selector: '.dy-creator-content-modal input.semi-upload-hidden-input, .semi-modal input.semi-upload-hidden-input, [role="dialog"] input.semi-upload-hidden-input',
  });
  if (!coverInputs.length) throw new Error(`[${post.code}] 找不到弹窗内的封面上传控件。`);
  await send('DOM.setFileInputFiles', {
    nodeId: coverInputs[coverInputs.length - 1],
    files: [post.cover],
  });
  await delay(3500);

  for (let doneTry = 0; doneTry < 2; doneTry++) {
    const donePt = await evaluate(sel => {
      const modal = [...document.querySelectorAll(sel)].find(m => m.offsetParent && m.innerText.includes('设置横封面'));
      const btn = [...(modal || document).querySelectorAll('button')].find(b => b.offsetParent && b.innerText.trim() === '完成');
      if (!btn) return null;
      const r = btn.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    }, MODAL_SEL);
    if (!donePt) break;
    await click(donePt);
    await delay(1500);
    const stillOpen = await evaluate(sel =>
      [...document.querySelectorAll(sel)].some(m => m.offsetParent && m.innerText.includes('设置横封面')), MODAL_SEL);
    if (!stillOpen) break;
  }

  await waitFor(() => evaluate(sel => {
    const coverModalOpen = [...document.querySelectorAll(sel)]
      .some(m => m.offsetParent && m.innerText.includes('设置横封面'));
    const imgs = [...document.querySelectorAll('[class*="coverControl"] img')];
    return !coverModalOpen && imgs.some(i => i.naturalWidth > 0);
  }, MODAL_SEL), 35, `[${post.code}] 等待横封面保存完成超时。`);
  console.log(`[${post.code}] 横封面已上传保存，开始填写标题、简介与话题...`);

  // 5. Fill title (<= 30 chars)
  await evaluate(() => {
    const inp = document.querySelector('input[placeholder*="作品标题"]');
    inp.scrollIntoView({ block: 'center', behavior: 'instant' });
    inp.focus();
    inp.select();
  });
  await key('Backspace', 'Backspace', 8);
  await send('Input.insertText', { text: post.title });
  await delay(300);

  // 6. Fill description + hashtags in Slate contenteditable editor
  const edPt = await evaluate(() => {
    const ed = document.querySelector('.zone-container[contenteditable="true"]');
    ed.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = ed.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + Math.min(40, r.height / 2) };
  });
  await click(edPt);
  await delay(250);
  await evaluate(() => document.querySelector('.zone-container[contenteditable="true"]').focus());
  await delay(200);
  await send('Input.insertText', { text: post.description + '\n' });
  await delay(350);

  for (const tag of post.tags) {
    await send('Input.insertText', { text: '#' + tag });
    await delay(500);
    await send('Input.insertText', { text: ' ' });
    await delay(300);
  }
  await delay(600);

  // 7. Verify filled fields
  const verify = await evaluate(() => {
    const titleVal = document.querySelector('input[placeholder*="作品标题"]')?.value ?? '';
    const edText = document.querySelector('.zone-container[contenteditable="true"]')?.innerText ?? '';
    const mentionCount = document.querySelectorAll('.zone-container [data-mention="#"]').length;
    return { titleVal, edLen: edText.trim().length, mentionCount };
  });
  if (verify.titleVal !== post.title || verify.edLen < 20) {
    throw new Error(`[${post.code}] 表单回填校验失败：${JSON.stringify(verify)}`);
  }
  console.log(`[${post.code}] 表单已核验：标题 ${verify.titleVal.length} 字｜简介 ${verify.edLen} 字｜话题 ${verify.mentionCount} 个`);

  if (!autoPublish) {
    console.log(`[${post.code}] 已填入全部信息（未开启 --publish），请在 Edge 窗口确认后手动点击发布。`);
    return;
  }

  // 8. Click Publish and wait for redirect to content/manage
  const pubPt = await evaluate(() => {
    const btn = [...document.querySelectorAll('button')].find(b => b.offsetParent && b.innerText.trim() === '发布');
    if (!btn || btn.disabled) return null;
    btn.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = btn.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
  if (!pubPt) throw new Error(`[${post.code}] 找不到可点击的「发布」按钮。`);
  await click(pubPt);

  await waitFor(async () => {
    await checkSecurityBlock(browser);
    return evaluate(() => {
      const url = location.href;
      const text = document.body.innerText;
      if (url.includes('/creator-micro/content/manage')) return true;
      if (/发布成功/.test(text)) return true;
      return false;
    });
  }, 45, `[${post.code}] 点击发布后未确认跳转到作品管理页，请检查 Edge 窗口。`);
  console.log(`[${post.code}] 发布成功！`);
}

async function main() {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      'check-only': { type: 'boolean', default: false },
      publish: { type: 'boolean', default: false },
      all: { type: 'boolean', default: false },
    },
  });
  const targets = values.all ? listAllEpisodes() : positionals.map(p => p.toUpperCase());
  if (!targets.length) {
    throw new Error('用法：node episodes/douyin.mjs S1E02 [S1E03 ...] [--check-only] [--publish] [--all]');
  }

  const posts = targets.map(ep => prepareEpisode(ep, { buildCover: !values['check-only'] }));
  for (const p of posts) {
    console.log(`${p.code} | 标题(${p.title.length}/30): ${p.title} | 简介 ${p.description.length} 字 | 话题: ${p.tags.join(',')}`);
  }
  if (values['check-only']) return;

  const base = await getBrowserBase();
  const browser = await connect(await getCreatorTabWs(base));
  try {
    for (let i = 0; i < posts.length; i++) {
      await publishEpisode(posts[i], browser, { autoPublish: values.publish });
      if (i < posts.length - 1) {
        await delay(3000);
      }
    }
  } finally {
    browser.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
