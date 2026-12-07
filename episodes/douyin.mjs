import { existsSync, mkdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import {
  completedEpisodes, connect, loadEpisode, openEdge, pageTab, publishedRecord, recordPublished,
  staleNote, validateRelease, waitFor,
} from './publish_common.mjs';

const PLATFORM = 'douyin';
const uploadUrl = 'https://creator.douyin.com/creator-micro/content/upload?enter_from=publish';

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
  const post = loadEpisode(episode);
  const { code, root } = post;
  const title = post.douyinTitle ?? post.title;
  if (title.length > 30) {
    throw new Error(`${code} 主标题超过抖音 30 字上限 (${title.length})。请在 DESCRIPTION.md 标题方案中加一行「- **抖音标题**：…」。`);
  }
  const { chapters } = validateRelease(post);
  const rawCover = join(root, 'cover.jpg');
  if (!existsSync(rawCover)) throw new Error(`${code} 找不到封面文件：${rawCover}`);

  // Concise Douyin description: opening paragraph + subtitle + chapter timestamps (if they fit).
  const introBlock = post.chinese
    .replace(/^\*\*简介正文\*\*\s*/m, '')
    .trim()
    .split(/\n\n/)[0];
  const cleanIntro = cleanPlainText(introBlock);
  const chapterText = post.chinese.split('\n')
    .map(line => line.trim())
    .filter(line => /^\d{2,}:\d{2}(?::\d{2})?\s+.+$/.test(line));

  // Up to 5 hashtags, always ending with the channel name. Douyin topics stop at spaces and hyphens.
  const tags = [];
  for (const tag of post.tags.map(t => t.replace(/[\s-]+/g, ''))) {
    if (tags.length >= 4) break;
    if (tag && tag !== '钟形之外' && !tags.includes(tag)) tags.push(tag);
  }
  tags.push('钟形之外');
  const tagTextLen = tags.reduce((sum, t) => sum + t.length + 2, 0);

  let description = `${cleanIntro}\n${post.subtitle}`;
  const withChapters = `${description}\n\n章节：\n${chapterText.join('\n')}`;
  if (withChapters.length + tagTextLen + 2 <= 960) description = withChapters;
  if (description.length + tagTextLen + 2 > 980) {
    description = description.slice(0, 970 - tagTextLen).trimEnd() + '…';
  }

  const cover = buildCover ? buildPaddedCover4x3(code, rawCover) : rawCover;
  return { code, title, platformTitle: title, description, tags, video: post.video, cover, chapters: chapters.length };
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
  const uploadPage = await waitFor(() => evaluate(() => {
    if (/login|passport/.test(location.href)) return 'login';
    return location.href.includes('/creator-micro/content/upload') &&
      Boolean(document.querySelector('input[type="file"][accept*="mp4"]'));
  }), 25, '未能加载抖音视频上传页，请检查 Edge 窗口。');
  if (uploadPage === 'login') throw new Error('请先在 DouyinEdge 窗口登录抖音创作者中心，登录后重新运行原命令。');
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

  // 4. Upload the horizontal cover through the active editor.
  const coverDialog = '[role="dialog"].dy-creator-content-modal-content:not([class*="animate-hide"])';
  const coverInput = `${coverDialog} [class*="container"][class*="upload-"] input.semi-upload-hidden-input`;
  await evaluate(() => {
    const horizontal = [...document.querySelectorAll('[class*="coverControl"]')]
      .find(el => el.innerText.includes('横封面4:3'));
    horizontal.firstElementChild.click();
  });
  await waitFor(() => evaluate(sel => Boolean(document.querySelector(sel)), coverInput),
    10, `[${post.code}] 找不到横封面文件输入框。`);
  const { root: coverDocument } = await send('DOM.getDocument');
  const { nodeId: coverNode } = await send('DOM.querySelector', { nodeId: coverDocument.nodeId, selector: coverInput });
  await send('DOM.setFileInputFiles', { nodeId: coverNode, files: [post.cover] });
  await delay(1500);
  await waitFor(() => evaluate(sel => {
    const button = [...document.querySelectorAll(`${sel} button`)]
      .find(el => !el.disabled && el.innerText.trim() === '完成');
    if (!button) return false;
    button.click();
    return true;
  }, coverDialog), 15, `[${post.code}] 无法确认横封面。`);
  await waitFor(() => evaluate(sel => {
    const skipVertical = [...document.querySelectorAll(`${sel} button`)]
      .find(el => !el.disabled && el.offsetParent && el.innerText.trim() === '暂不设置');
    if (skipVertical) {
      skipVertical.click();
      return false;
    }
    const horizontal = [...document.querySelectorAll('[class*="coverControl"]')]
      .find(el => el.innerText.includes('横封面4:3'));
    return !document.querySelector(sel) && horizontal.querySelector('img')?.naturalWidth > 0;
  }, coverDialog), 35, `[${post.code}] 等待横封面保存完成超时。`);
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
    const topics = [...document.querySelectorAll('.zone-container [data-mention="#"]')]
      .map(el => el.innerText.trim());
    return { titleVal, edLen: edText.trim().length, topics };
  });
  if (verify.titleVal !== post.title || verify.edLen < post.description.length ||
      verify.topics.length !== post.tags.length || !post.tags.every(tag => verify.topics.includes(`#${tag}`))) {
    throw new Error(`[${post.code}] 表单回填校验失败：${JSON.stringify(verify)}`);
  }
  console.log(`[${post.code}] 表单已核验：标题 ${verify.titleVal.length} 字｜简介 ${verify.edLen} 字｜话题 ${verify.topics.length} 个`);

  if (!autoPublish) {
    console.log(`[${post.code}] 已填入全部信息（未开启 --publish），请在 Edge 窗口确认后手动点击发布。`);
    return;
  }

  // 8. Click Publish and wait for redirect to content/manage
  const published = await evaluate(() => {
    const btn = [...document.querySelectorAll('button')].find(b => b.offsetParent && b.innerText.trim() === '发布');
    if (!btn || btn.disabled) return false;
    btn.click();
    return true;
  });
  if (!published) throw new Error(`[${post.code}] 找不到可点击的「发布」按钮。`);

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
      force: { type: 'boolean', default: false },
      'mark-published': { type: 'boolean', default: false },
    },
  });
  const targets = values.all ? completedEpisodes() : positionals.map(p => p.toUpperCase());
  if (!targets.length) {
    throw new Error('用法：node episodes/douyin.mjs S1E02 [S1E03 ...] | --all  [--check-only] [--publish] [--force] [--mark-published]');
  }

  // Validate every target first; one bad episode should not hide the others.
  const posts = [];
  const failures = [];
  const skipped = [];
  for (const code of targets) {
    try {
      const post = prepareEpisode(code, { buildCover: !values['check-only'] && !values['mark-published'] });
      const record = publishedRecord(PLATFORM, post.code);
      const status = record ? `已发布 ${record.publishedAt.slice(0, 10)}${staleNote(record, post)}` : '未发布';
      console.log(`${post.code} | ${status} | 标题(${post.title.length}/30): ${post.title} | 简介 ${post.description.length} 字 | ${post.chapters} 章 | 话题: ${post.tags.join(',')}`);
      if (record && !values.force && !values['check-only']) skipped.push(post.code);
      else posts.push(post);
    } catch (error) {
      failures.push(error.message);
    }
  }
  const finish = () => {
    if (skipped.length) console.log(`已跳过发布记录中已有的 ${skipped.join('、')}（如确需重发，加 --force）。`);
    if (failures.length) {
      console.error(`\n${failures.length} 集未通过检查：\n- ${failures.join('\n- ')}`);
      process.exitCode = 1;
    }
  };
  if (values['check-only'] || !posts.length) return finish();

  if (values['mark-published']) {
    for (const post of posts) {
      recordPublished(PLATFORM, post, { by: 'manual' });
      console.log(`[${post.code}] 已登记为抖音已发布。`);
    }
    return finish();
  }

  const browser = await connect(
    await pageTab(await openEdge('DouyinEdge', uploadUrl), uploadUrl, url => url.includes('creator.douyin.com')),
    { acceptDialogs: true },
  );
  try {
    for (let i = 0; i < posts.length; i++) {
      await publishEpisode(posts[i], browser, { autoPublish: values.publish });
      if (values.publish) recordPublished(PLATFORM, posts[i], { by: 'douyin.mjs' });
      if (i < posts.length - 1) await delay(3000);
    }
  } finally {
    browser.close();
    finish();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
