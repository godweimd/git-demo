import { basename } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import {
  chapterLines, connect, loadEpisode, openEdge, pageTab, publishedRecord, recordPublished,
  section, staleNote, validateRelease, waitFor,
} from './publish_common.mjs';

const PLATFORM = 'bilibili';
const uploadUrl = 'https://member.bilibili.com/platform/upload/video/frame';
const uploadButton = '.bcc-upload.upload .upload-area';
const titleField = 'input[placeholder="请输入稿件标题"], input[placeholder="请输入标题"]';
const descField = '.desc-container .ql-container, textarea[placeholder="请输入简介"]';
const tagField = '.tag-container input, input[placeholder="添加标签"]';

export function prepareEpisode(episode) {
  const post = loadEpisode(episode);
  const { code, title, tags, chinese, markdown } = post;
  if (title.length > 80) throw new Error(code + ' 主标题超过 B 站 80 字上限。');
  if (!tags.length || tags.length > 10 || new Set(tags).size !== tags.length) {
    throw new Error(code + ' 请在 DESCRIPTION.md 中准备 1–10 个不重复的 B 站标签。');
  }
  const { chapters: listedChapters } = validateRelease(post);

  const webCopy = section(markdown, /B\s*站投稿简介/) ?? chinese;
  const timestamps = chinese.split('\n').filter(line => chapterLines(line).length).join('\n');
  const description = webCopy
    .replace(/^(\s*###\s+)?章节时间戳[ \t]*$/m, (line) =>
      webCopy === chinese ? line : '章节时间戳\n' + timestamps)
    .replace(/^###\s+/gm, '').replace(/\*\*|\x60/g, '').trim();
  if (description.length > 2000) {
    throw new Error(code + ' B 站简介超过 2000 字。请在 DESCRIPTION.md 补充 B 站投稿简介。');
  }
  if (JSON.stringify(chapterLines(description)) !== JSON.stringify(listedChapters)) {
    throw new Error(code + ' B 站投稿简介需要包含与定稿一致的章节时间戳。');
  }
  return { code, title, description, tags, video: post.video, chapters: listedChapters.length };
}

export async function stageUpload(post, browser) {
  const { send, evaluate, click, key } = browser;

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
      const [{ backendNodeId }] = await Promise.all([browser.event('Page.fileChooserOpened', 10, 'Edge 未打开视频选择框。'), click(point)]);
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
    options: {
      'check-only': { type: 'boolean', default: false },
      force: { type: 'boolean', default: false },
      'mark-published': { type: 'boolean', default: false },
    },
  });
  if (positionals.length !== 1) {
    throw new Error('用法：node episodes/bilibili.mjs S1E06 [--check-only] [--force] [--mark-published]');
  }
  const post = prepareEpisode(positionals[0]);
  const record = publishedRecord(PLATFORM, post.code);
  const status = record ? '已发布 ' + record.publishedAt.slice(0, 10) + staleNote(record, post) : '未发布';
  console.log(post.code + '｜' + status + '｜' + post.title + '｜' + post.chapters + ' 个章节｜' +
    post.tags.length + ' 个标签｜简介 ' + post.description.length + ' 字符');
  if (values['check-only']) return;
  if (values['mark-published']) {
    recordPublished(PLATFORM, post, { by: 'manual' });
    console.log(post.code + ' 已登记为 B 站已发布。');
    return;
  }
  if (record && !values.force) {
    throw new Error(post.code + ' 在发布记录中已投过 B 站。如确需重新投稿，加 --force。');
  }

  const browser = await connect(await pageTab(await openEdge('BilibiliEdge'), uploadUrl));
  try {
    await stageUpload(post, browser);
    console.log('在 Edge 提交投稿后，运行 node episodes/bilibili.mjs ' + post.code + ' --mark-published 登记发布记录。');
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
