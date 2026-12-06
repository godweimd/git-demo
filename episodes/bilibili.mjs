import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { basename, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';

const episodes = fileURLToPath(new URL('.', import.meta.url));
const uploadUrl = 'https://member.bilibili.com/platform/upload/video/frame';
const uploadButton = '.bcc-upload.upload .upload-area';
const titleField = 'input[placeholder="请输入稿件标题"], input[placeholder="请输入标题"]';
const descField = '.desc-container .ql-container, textarea[placeholder="请输入简介"]';
const tagField = '.tag-container input, input[placeholder="添加标签"]';

function chapterLines(text) {
  return [...text.matchAll(/^(\d{2,}:\d{2}(?::\d{2})?)\s+(.+)$/gm)].map(
    ([, time, name]) => [time.split(':').reduce((seconds, part) => seconds * 60 + Number(part), 0), name.trim()],
  );
}

function readProbe(file) {
  const probe = spawnSync('ffprobe', ['-v', 'error', '-show_streams', '-show_chapters', '-of', 'json', file],
    { encoding: 'utf8', windowsHide: true });
  if (probe.error || probe.status !== 0) {
    throw new Error('ffprobe 无法读取 ' + file + '。' + (probe.error?.message ?? probe.stderr.trim()));
  }
  return JSON.parse(probe.stdout);
}

function section(markdown, heading) {
  return markdown.split(/^##\s+/m).slice(1).find(part => heading.test(part.split('\n')[0]))
    ?.split('\n').slice(1).join('\n').replace(/^---\s*$/gm, '').trim();
}

export function prepareEpisode(episode) {
  if (!/^S\d+E\d+$/i.test(episode)) throw new Error('请指定集号，例如 S1E06。');
  const directory = readdirSync(episodes, { withFileTypes: true }).find(
    entry => entry.isDirectory() && entry.name.startsWith(episode.toUpperCase() + '_'),
  )?.name;
  if (!directory) throw new Error('找不到集号 ' + episode + '。');

  const index = readFileSync(join(episodes, 'README.md'), 'utf8');
  const row = index.split('\n').find(line => line.startsWith('| ' + episode.toUpperCase() + ' |'));
  if (row?.split('|')[4]?.trim() !== '已完成') {
    throw new Error(episode + ' 在各集索引中尚未标记为已完成。');
  }
  const root = join(episodes, directory);
  const source = join(root, 'DESCRIPTION.md');
  if (!existsSync(source)) throw new Error(episode + ' 缺少 DESCRIPTION.md。');
  const markdown = readFileSync(source, 'utf8').replace(/\r\n/g, '\n');
  const title = markdown.match(/^\s*-\s+\*\*主标题\*\*[：:]\s*(.+)$/m)?.[1].trim();
  const filename = markdown.match(/\*\*对应(?:定稿)?成片\*\*[：:]\s*\x60([^/\\\x60]+\.mp4)\x60/iu)?.[1];
  const chinese = section(markdown, /中文简介/);
  const tags = [...(section(markdown, /标签/) ?? '').matchAll(/\x60([^\x60\n]+)\x60/g)]
    .map(([, tag]) => tag.trim());
  if (!title || title.length > 80 || !filename || !chinese) {
    throw new Error('请检查 DESCRIPTION.md 的主标题、对应成片和中文简介。');
  }
  if (!tags.length || tags.length > 10 || new Set(tags).size !== tags.length) {
    throw new Error('请在 DESCRIPTION.md 中准备 1–10 个不重复的 B 站标签。');
  }

  const video = join(root, filename);
  const media = readProbe(video);
  const audio = media.streams.filter(stream => stream.codec_type === 'audio');
  if (!media.streams.some(stream => stream.codec_type === 'video') ||
      audio.length !== 1 || audio[0].codec_name !== 'aac') {
    throw new Error('定稿 MP4 需要包含视频和一条 AAC 音轨。');
  }

  const listedChapters = chapterLines(chinese);
  // Only use a sidecar explicitly identified in the episode's release copy.
  const metadata = markdown.match(/(?:时间戳来源|对应定稿成片)[^\n]*\x60(work\/(?:[\w-]+\/)*chapters\.ffmeta)\x60/u)?.[1];
  const actual = media.chapters.length ? media.chapters :
    metadata ? readProbe(join(root, metadata)).chapters : [];
  if (!actual.length) {
    throw new Error('定稿 MP4 没有内嵌章节，DESCRIPTION.md 也未指明可用的 chapters.ffmeta。');
  }
  const roundSeconds = /时间戳来源[^\n]*向下取整/.test(markdown) ? Math.floor : Math.round;
  const mismatch = listedChapters.findIndex(([time, name], i) =>
    time !== roundSeconds(Number(actual[i]?.start_time)) || name !== actual[i]?.tags?.title?.trim());
  if (listedChapters.length !== actual.length || mismatch !== -1) {
    const detail = mismatch === -1 ? '' : '，首处差异在第 ' + (mismatch + 1) + ' 章';
    throw new Error('中文简介章节与定稿不一致' + detail + '。');
  }

  const webCopy = section(markdown, /B\s*站投稿简介/) ?? chinese;
  const timestamps = chinese.split('\n').filter(line => chapterLines(line).length).join('\n');
  const description = webCopy
    .replace(/^(\s*###\s+)?章节时间戳[ \t]*$/m, (line) =>
      webCopy === chinese ? line : '章节时间戳\n' + timestamps)
    .replace(/^###\s+/gm, '').replace(/\*\*|\x60/g, '').trim();
  if (description.length > 2000) {
    throw new Error('B 站简介超过 2000 字。请在 DESCRIPTION.md 补充 B 站投稿简介。');
  }
  if (JSON.stringify(chapterLines(description)) !== JSON.stringify(listedChapters)) {
    throw new Error('B 站投稿简介需要包含与定稿一致的章节时间戳。');
  }
  return { title, description, tags, video, chapters: actual.length };
}

async function waitFor(read, seconds, message) {
  const deadline = Date.now() + seconds * 1000;
  do {
    const value = await read();
    if (value) return value;
    await delay(250);
  } while (Date.now() < deadline);
  throw new Error(message);
}

async function openPostingPage() {
  const edge = join(process.env['ProgramFiles(x86)'], 'Microsoft', 'Edge', 'Application', 'msedge.exe');
  const profile = join(process.env.LOCALAPPDATA, 'Cinekit', 'BilibiliEdge');
  const portFile = join(profile, 'DevToolsActivePort');

  async function endpoint() {
    if (!existsSync(portFile)) return;
    const [port, browserPath] = readFileSync(portFile, 'utf8').trim().split(/\r?\n/);
    const base = 'http://127.0.0.1:' + port;
    try {
      const response = await fetch(base + '/json/version', { signal: AbortSignal.timeout(1000) });
      const version = await response.json();
      if (version.webSocketDebuggerUrl?.endsWith(browserPath)) return base;
    } catch {
      // A closed Edge process can leave its port file behind.
    }
  }
  let base = await endpoint();
  if (!base) {
    if (!existsSync(edge)) throw new Error('在 Windows 的标准安装目录找不到 Microsoft Edge。');
    const child = spawn(edge, ['--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', 'about:blank'],
      { detached: true, stdio: 'ignore' });
    child.unref();
    base = await waitFor(endpoint, 15, '无法连接独立 Edge 窗口。');
  }
  const response = await fetch(base + '/json/new?' + encodeURIComponent(uploadUrl),
    { method: 'PUT', signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error('Edge 无法打开投稿标签页。');
  return (await response.json()).webSocketDebuggerUrl;
}

async function connect(url) {
  const socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', () => reject(new Error('无法连接 Edge 投稿标签页。')), { once: true });
  });
  let nextId = 0;
  async function send(method, params = {}) {
    const id = ++nextId;
    const signal = AbortSignal.timeout(15000);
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
  function event(method) {
    const signal = AbortSignal.timeout(10000);
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('Edge 未打开视频选择框。')), { once: true });
      socket.addEventListener('message', function receive(message) {
        const data = JSON.parse(message.data);
        if (data.method !== method) return;
        socket.removeEventListener('message', receive);
        resolve(data.params);
      }, { signal });
    });
  }
  return { send, event, close: () => socket.close() };
}

export async function stageUpload(post, browser) {
  const { send } = browser;
  async function evaluate(fn, ...args) {
    const { result, exceptionDetails } = await send('Runtime.evaluate', {
      expression: '(' + fn.toString() + ')(...' + JSON.stringify(args) + ')',
      returnByValue: true,
    });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  }

  async function key(key, code, windowsVirtualKeyCode) {
    for (const type of ['keyDown', 'keyUp']) {
      await send('Input.dispatchKeyEvent', { type, key, code, windowsVirtualKeyCode });
    }
  }

  async function click(point) {
    for (const type of ['mousePressed', 'mouseReleased']) {
      await send('Input.dispatchMouseEvent', { ...point, type, button: 'left', clickCount: 1 });
    }
  }

  const uploadPage = await waitFor(() => evaluate(selector => {
    if (location.hostname === 'passport.bilibili.com') return 'login';
    return location.origin === 'https://member.bilibili.com' &&
      location.pathname === '/platform/upload/video/frame' &&
      Boolean(document.querySelector(selector) &&
        document.querySelector('micro-app[name="video-up"] input[name="buploader"]'));
  }, uploadButton), 20, '找不到 B 站视频上传入口，请查看 Edge 窗口。');
  if (uploadPage === 'login') throw new Error('请先在 Edge 登录 B 站，登录后重新运行原命令。');

  await send('Page.bringToFront');
  await send('Page.enable');
  // Bilibili's video-up micro-app can briefly throw "reading 'upload'" if clicked
  // right as the DOM mounts; let it settle and retry if the form does not open.
  await delay(1500);
  let uploadStarted = false;
  for (let attempt = 0; attempt < 3 && !uploadStarted; attempt++) {
    const point = await evaluate(selector => {
      const button = document.querySelector(selector);
      if (!button) return null;
      button.scrollIntoView({ block: 'center', behavior: 'instant' });
      const box = button.getBoundingClientRect();
      const x = box.x + box.width / 2;
      const y = box.y + box.height / 2;
      if (!button.contains(document.elementFromPoint(x, y))) {
        throw new Error('上传入口被页面弹窗遮挡，请查看 Edge 窗口。');
      }
      return { x, y };
    }, uploadButton);
    if (!point) break;
    await send('Page.setInterceptFileChooserDialog', { enabled: true });
    try {
      const [{ backendNodeId }] = await Promise.all([browser.event('Page.fileChooserOpened'), click(point)]);
      await send('DOM.setFileInputFiles', { backendNodeId, files: [post.video] });
    } finally {
      await send('Page.setInterceptFileChooserDialog', { enabled: false });
    }
    try {
      await waitFor(() => evaluate(() => Boolean(document.querySelector('.file-item-content'))), 6, '');
      uploadStarted = true;
    } catch {
      await delay(1500);
    }
  }
  if (!uploadStarted) {
    throw new Error('已选择视频但页面未进入上传表单，请查看 Edge 窗口。');
  }
  console.log('已选择视频，正在等待 B 站完成上传。');
  await waitFor(() => evaluate((title, desc, expectedFile) => {
    if (!document.querySelector(title)?.getClientRects().length ||
        !document.querySelector(desc)?.getClientRects().length) return false;
    const file = document.querySelector('.file-item-content');
    if (!file) return false;
    const lines = file.innerText.split('\n').map(line => line.trim());
    if (lines[0] !== expectedFile) {
      throw new Error('投稿表单打开了另一集，请查看 Edge 窗口。');
    }
    if (lines.some(line => /^(上传失败|上传出错)/.test(line))) {
      throw new Error('B 站显示上传失败，请查看 Edge 窗口。');
    }
    return lines.some(line => /^(上传完成|上传成功)$/.test(line));
  }, titleField, descField, basename(post.video, '.mp4')), 900, '等待上传完成超时，请查看 Edge 窗口的上传状态。');

  await evaluate((selector) => {
    const input = document.querySelector(selector);
    input.focus();
    input.select();
  }, titleField);
  await key('Backspace', 'Backspace', 8);
  await send('Input.insertText', { text: post.title });
  await evaluate(selector => document.querySelector(selector).blur(), titleField);
  await evaluate((selector, text) => {
    const field = document.querySelector(selector);
    if (field.__quill) {
      field.__quill.setText(text, 'user');
      field.__quill.blur();
    } else if (field instanceof HTMLTextAreaElement) {
      field.value = text;
      field.dispatchEvent(new InputEvent('input', { bubbles: true }));
      field.blur();
    } else {
      throw new Error('B 站简介编辑器无法识别。');
    }
  }, descField, post.description);
  const addedTags = () => evaluate(() =>
    [...document.querySelectorAll('.tag-container svg.close')].map(icon => icon.parentElement.textContent.trim()));
  for (const tag of await addedTags()) {
    if (post.tags.includes(tag)) continue;
    const point = await evaluate(name => {
      const icon = [...document.querySelectorAll('.tag-container svg.close')]
        .find(element => element.parentElement.textContent.trim() === name);
      if (!icon) return;
      icon.scrollIntoView({ block: 'center', behavior: 'instant' });
      const box = icon.getBoundingClientRect();
      return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    }, tag);
    if (point) await click(point);
  }
  for (const tag of post.tags) {
    if ((await addedTags()).includes(tag)) continue;
    const focused = await evaluate(selector => {
      const input = document.querySelector(selector);
      input?.focus();
      input?.select();
      return Boolean(input && document.activeElement === input);
    }, tagField);
    if (!focused) break;
    await send('Input.insertText', { text: tag });
    if (await evaluate(selector => document.activeElement === document.querySelector(selector), tagField)) {
      await key('Enter', 'Enter', 13);
    }
    await delay(350);
  }

  const presentTags = await addedTags();
  const missing = post.tags.filter(tag => !presentTags.includes(tag));
  const extra = presentTags.filter(tag => !post.tags.includes(tag));
  const fields = await evaluate((title, desc) => {
    const field = document.querySelector(desc);
    return {
      title: document.querySelector(title)?.value,
      description: field?.__quill ? field.__quill.getText().trimEnd() : field?.value,
    };
  }, titleField, descField);
  if (fields.title !== post.title || fields.description !== post.description || missing.length || extra.length) {
    const fieldsToReview = [
      fields.title !== post.title && '标题',
      fields.description !== post.description && '简介',
      missing.length && '缺少标签（' + missing.join('、') + '）',
      extra.length && '额外标签（' + extra.join('、') + '）',
    ].filter(Boolean);
    throw new Error('页面未确认以下字段，请在 Edge 检查：' + fieldsToReview.join('、') + '。');
  }
  console.log('视频已上传，标题、简介和标签已填入。请在 Edge 确认封面、分区和创作声明，再提交投稿。');
}

async function main() {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: { 'check-only': { type: 'boolean' } },
  });
  if (positionals.length !== 1) throw new Error('用法：node episodes/bilibili.mjs S1E06 [--check-only]');
  const post = prepareEpisode(positionals[0]);
  console.log(post.title + '｜' + post.chapters + ' 个章节｜' + post.tags.length + ' 个标签｜简介 ' + post.description.length + ' 字符');
  if (values['check-only']) return;

  const browser = await connect(await openPostingPage());
  try {
    await stageUpload(post, browser);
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

