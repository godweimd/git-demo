// Shared helpers for the platform posting scripts (bilibili.mjs, douyin.mjs):
// release-copy parsing, final-cut validation, the publish ledger, and Edge/CDP control.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

export const episodesDir = fileURLToPath(new URL('.', import.meta.url));
const ledgerPath = join(episodesDir, 'publish_log.json');

// ---------- Release copy (DESCRIPTION.md) ----------

export function section(markdown, heading) {
  return markdown.split(/^##\s+/m).slice(1).find(part => heading.test(part.split('\n')[0]))
    ?.split('\n').slice(1).join('\n').replace(/^---\s*$/gm, '').trim();
}

export function chapterLines(text) {
  return [...text.matchAll(/^(\d{2,}:\d{2}(?::\d{2})?)\s+(.+)$/gm)].map(
    ([, time, name]) => [time.split(':').reduce((seconds, part) => seconds * 60 + Number(part), 0), name.trim()],
  );
}

function field(markdown, label) {
  return markdown.match(new RegExp(`^\\s*-\\s+\\*\\*${label}\\*\\*[：:]\\s*(.+)$`, 'm'))?.[1].trim();
}

function indexStatus(code) {
  const index = readFileSync(join(episodesDir, 'README.md'), 'utf8');
  const row = index.split(/\r?\n/).find(line => line.startsWith('| ' + code + ' |'));
  return row?.split('|')[4]?.trim();
}

/** Episode codes marked 已完成 in episodes/README.md, sorted. */
export function completedEpisodes() {
  return readdirSync(episodesDir, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && /^S\d+E\d+_/i.test(entry.name))
    .map(entry => entry.name.split('_')[0].toUpperCase())
    .filter(code => indexStatus(code) === '已完成')
    .sort();
}

/** Parse DESCRIPTION.md of a completed episode; throws a readable error on anything missing. */
export function loadEpisode(episode) {
  const code = String(episode).toUpperCase();
  if (!/^S\d+E\d+$/.test(code)) throw new Error('请指定集号，例如 S1E06。');
  const directory = readdirSync(episodesDir, { withFileTypes: true }).find(
    entry => entry.isDirectory() && entry.name.startsWith(code + '_'),
  )?.name;
  if (!directory) throw new Error('找不到集号 ' + code + '。');
  if (indexStatus(code) !== '已完成') throw new Error(code + ' 在各集索引中尚未标记为已完成。');

  const root = join(episodesDir, directory);
  const source = join(root, 'DESCRIPTION.md');
  if (!existsSync(source)) throw new Error(code + ' 缺少 DESCRIPTION.md。');
  const markdown = readFileSync(source, 'utf8').replace(/\r\n/g, '\n');
  const title = field(markdown, '主标题');
  const filename = markdown.match(/\*\*对应(?:定稿)?成片\*\*[：:]\s*\x60([^/\\\x60]+\.mp4)\x60/iu)?.[1];
  const chinese = section(markdown, /中文简介/);
  if (!title || !filename || !chinese) {
    throw new Error(code + ' 请检查 DESCRIPTION.md 的主标题、对应成片和中文简介。');
  }
  const tags = [...(section(markdown, /标签/) ?? '').matchAll(/\x60([^\x60\n]+)\x60/g)].map(([, tag]) => tag.trim());
  return {
    code, root, markdown, title, chinese, tags,
    subtitle: field(markdown, '副标题') ?? '钟形之外 ' + code,
    douyinTitle: field(markdown, '抖音标题'),
    video: join(root, filename),
  };
}

// ---------- Final cut validation ----------

export function readProbe(file) {
  const probe = spawnSync('ffprobe', ['-v', 'error', '-show_streams', '-show_chapters', '-of', 'json', file],
    { encoding: 'utf8', windowsHide: true });
  if (probe.error || probe.status !== 0) {
    throw new Error('ffprobe 无法读取 ' + file + '。' + (probe.error?.message ?? probe.stderr.trim()));
  }
  return JSON.parse(probe.stdout);
}

/**
 * Check the release MP4 (one video stream + exactly one AAC track) and that the chapter
 * timestamps in the Chinese copy match the embedded chapters (or the registered chapters.ffmeta).
 */
export function validateRelease(post) {
  const { code, root, markdown, chinese, video } = post;
  if (!existsSync(video)) throw new Error(`${code} 找不到定稿成片：${video}`);
  const media = readProbe(video);
  const audio = media.streams.filter(stream => stream.codec_type === 'audio');
  if (!media.streams.some(stream => stream.codec_type === 'video') ||
      audio.length !== 1 || audio[0].codec_name !== 'aac') {
    const found = audio.map(stream => stream.codec_name).join('+') || '无音轨';
    throw new Error(`${code} 定稿 MP4 需要包含视频和一条 AAC 音轨（当前：${found}）。`);
  }

  const listed = chapterLines(chinese);
  const metadata = markdown.match(/(?:时间戳来源|对应定稿成片)[^\n]*\x60(work\/(?:[\w-]+\/)*chapters\.ffmeta)\x60/u)?.[1];
  const actual = media.chapters.length ? media.chapters :
    metadata ? readProbe(join(root, metadata)).chapters : [];
  if (!actual.length) {
    throw new Error(`${code} 定稿 MP4 没有内嵌章节，DESCRIPTION.md 也未指明可用的 chapters.ffmeta。`);
  }
  const round = /时间戳来源[^\n]*向下取整/.test(markdown) ? Math.floor : Math.round;
  const mismatch = listed.findIndex(([time, name], i) =>
    time !== round(Number(actual[i]?.start_time)) || name !== actual[i]?.tags?.title?.trim());
  if (listed.length !== actual.length || mismatch !== -1) {
    const detail = mismatch === -1 ? `（简介 ${listed.length} 章 / 成片 ${actual.length} 章）` : '，首处差异在第 ' + (mismatch + 1) + ' 章';
    throw new Error(`${code} 中文简介章节与定稿不一致${detail}。`);
  }
  return { chapters: listed };
}

// ---------- Publish ledger (episodes/publish_log.json) ----------

function readLedger() {
  return existsSync(ledgerPath) ? JSON.parse(readFileSync(ledgerPath, 'utf8')) : {};
}

export function publishedRecord(platform, code) {
  return readLedger()[platform]?.[code];
}

export function recordPublished(platform, post, extra = {}) {
  const ledger = readLedger();
  const { size, mtime } = statSync(post.video);
  ledger[platform] = {
    ...ledger[platform],
    [post.code]: {
      publishedAt: new Date().toISOString(),
      title: post.platformTitle ?? post.title,
      video: basename(post.video),
      bytes: size,
      videoModified: mtime.toISOString(),
      ...extra,
    },
  };
  ledger[platform] = Object.fromEntries(Object.entries(ledger[platform]).sort(([a], [b]) => a.localeCompare(b)));
  const temp = ledgerPath + '.tmp';
  writeFileSync(temp, JSON.stringify(ledger, null, 2) + '\n', 'utf8');
  renameSync(temp, ledgerPath);
}

/** Human-readable note when the recorded upload differs from the current final cut. */
export function staleNote(record, post) {
  const { size } = statSync(post.video);
  return record.video !== basename(post.video) || record.bytes !== size ? '（定稿成片已变化）' : '';
}

// ---------- Edge + Chrome DevTools Protocol ----------

export async function waitFor(read, seconds, message) {
  const deadline = Date.now() + seconds * 1000;
  do {
    const value = await read();
    if (value) return value;
    await delay(300);
  } while (Date.now() < deadline);
  throw new Error(message);
}

/** Start (or reuse) the dedicated Edge profile %LOCALAPPDATA%\Cinekit\<profile>; returns the DevTools base URL. */
export async function openEdge(profileName, startUrl = 'about:blank') {
  const edge = join(process.env['ProgramFiles(x86)'], 'Microsoft', 'Edge', 'Application', 'msedge.exe');
  const profile = join(process.env.LOCALAPPDATA, 'Cinekit', profileName);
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
      // A closed Edge process can leave its port file behind.
    }
  }
  let base = await endpoint();
  if (!base) {
    if (!existsSync(edge)) throw new Error('在 Windows 的标准安装目录找不到 Microsoft Edge。');
    const child = spawn(edge, ['--remote-debugging-port=0', '--user-data-dir=' + profile, '--no-first-run', startUrl],
      { detached: true, stdio: 'ignore' });
    child.unref();
    base = await waitFor(endpoint, 15, `无法连接独立 ${profileName} 窗口。`);
  }
  return base;
}

/** Return the WebSocket URL of the first page tab whose URL matches `reuse`, or open `url` in a new tab. */
export async function pageTab(base, url, reuse = () => false) {
  const tabs = await (await fetch(base + '/json/list', { signal: AbortSignal.timeout(5000) })).json();
  const existing = tabs.find(tab => tab.type === 'page' && reuse(tab.url));
  if (existing) return existing.webSocketDebuggerUrl;
  const response = await fetch(base + '/json/new?' + encodeURIComponent(url),
    { method: 'PUT', signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error('Edge 无法打开标签页：' + url);
  return (await response.json()).webSocketDebuggerUrl;
}

export async function connect(url, { acceptDialogs = false } = {}) {
  const socket = new WebSocket(url);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', () => reject(new Error('无法连接 Edge 标签页。')), { once: true });
  });
  let nextId = 0;
  if (acceptDialogs) {
    socket.addEventListener('message', message => {
      try {
        const data = JSON.parse(message.data);
        if (data.method === 'Page.javascriptDialogOpening') {
          socket.send(JSON.stringify({ id: ++nextId, method: 'Page.handleJavaScriptDialog', params: { accept: true } }));
        }
      } catch {
        // Ignore non-JSON frames.
      }
    });
  }
  function send(method, params = {}) {
    const id = ++nextId;
    const signal = AbortSignal.timeout(20000);
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('Edge 无响应：' + method)), { once: true });
      socket.addEventListener('message', function receive(message) {
        const reply = JSON.parse(message.data);
        if (reply.id !== id) return;
        socket.removeEventListener('message', receive);
        if (reply.error) reject(new Error(reply.error.message));
        else resolve(reply.result);
      }, { signal });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  function event(method, seconds = 10, message = 'Edge 未触发事件：' + method) {
    const signal = AbortSignal.timeout(seconds * 1000);
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error(message)), { once: true });
      socket.addEventListener('message', function receive(frame) {
        const data = JSON.parse(frame.data);
        if (data.method !== method) return;
        socket.removeEventListener('message', receive);
        resolve(data.params);
      }, { signal });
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
  async function key(name, code, windowsVirtualKeyCode) {
    for (const type of ['keyDown', 'keyUp']) {
      await send('Input.dispatchKeyEvent', { type, key: name, code, windowsVirtualKeyCode });
    }
  }
  return { send, event, evaluate, click, key, close: () => socket.close() };
}
