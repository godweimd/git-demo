import { existsSync } from 'node:fs';
import { basename, join } from 'node:path';
import { parseArgs } from 'node:util';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import {
  chapterLines, completedEpisodes, connect, loadEpisode, openEdge, pageTab, publishedRecord,
  recordPublished, section, staleNote, validateRelease, waitFor,
} from './publish_common.mjs';

const PLATFORM = 'bilibili';
const uploadUrl = 'https://member.bilibili.com/platform/upload/video/frame';
const uploadButton = '.bcc-upload.upload .upload-area';
const titleField = 'input[placeholder="请输入稿件标题"], input[placeholder="请输入标题"]';
const descField = '.desc-container .ql-container, textarea[placeholder="请输入简介"]';
const tagField = '.tag-container input, input[placeholder="添加标签"]';
const DEFAULT_DECLARATION = '内容无需标注';
const DEFAULT_CATEGORY = '知识';

export function prepareEpisode(episode) {
  const post = loadEpisode(episode);
  const { code, root, title, tags, chinese, markdown } = post;
  if (title.length > 80) throw new Error(code + ' 主标题超过 B 站 80 字上限。');
  if (!tags.length || tags.length > 10 || new Set(tags).size !== tags.length) {
    throw new Error(code + ' 请在 DESCRIPTION.md 中准备 1–10 个不重复的 B 站标签。');
  }
  const { chapters: listedChapters } = validateRelease(post);
  const cover = join(root, 'cover.jpg');
  if (!existsSync(cover)) throw new Error(`${code} 找不到封面文件：${cover}`);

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
  return { code, title, description, tags, video: post.video, cover, chapters: listedChapters.length };
}

async function checkSecurityBlock(browser) {
  const blocked = await browser.evaluate(() => {
    const hasCaptcha = Boolean(
      document.querySelector('.geetest_panel, .geetest_popup_wrap, .geetest_widget, iframe[src*="captcha"], iframe[src*="geetest"]')
    );
    const txt = document.body?.innerText ?? '';
    if (hasCaptcha || /请完成安全验证|请依次点击|拖动滑块|短信验证/.test(txt)) {
      return hasCaptcha ? '检测到 B 站安全验证/验证码弹窗' : txt.slice(0, 200);
    }
    return null;
  });
  if (blocked) {
    throw new Error('检测到 B 站安全验证或验证码弹窗，已立即停止（请在 Edge 中手动完成）：\n' + blocked);
  }
}

async function uploadCover(post, browser) {
  const { send, evaluate, click } = browser;
  const triggerPt = await evaluate(() => {
    const el = document.querySelector('.cover-empty-pill') ||
      document.querySelector('.cover-main .cover-change') ||
      document.querySelector('.cover-main');
    if (!el) return null;
    el.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = el.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
  if (!triggerPt) throw new Error(`[${post.code}] 找不到 B 站封面上传入口。`);
  await click(triggerPt);

  const coverInputSel = '.cover-upload input[type="file"], .cover-editor-content input[type="file"]';
  await waitFor(() => evaluate(sel => Boolean(document.querySelector(sel)), coverInputSel),
    15, `[${post.code}] 未打开 B 站封面上传弹窗。`);
  const { root } = await send('DOM.getDocument', { depth: -1 });
  const { nodeId } = await send('DOM.querySelector', { nodeId: root.nodeId, selector: coverInputSel });
  if (!nodeId) throw new Error(`[${post.code}] 找不到 B 站封面文件输入框。`);
  await send('DOM.setFileInputFiles', { nodeId, files: [post.cover] });
  // Wait for image upload & dual-ratio preview to settle inside the cover editor.
  await delay(2500);

  const donePt = await waitFor(() => evaluate(() => {
    const wrap = document.querySelector('.cover-editor-button');
    if (!wrap) return null;
    const btn = [...wrap.querySelectorAll('button, .bcc-button, span, div')]
      .find(el => el.offsetParent && (el.innerText || '').trim() === '完成' && !el.disabled && !el.className?.toString?.().includes('disabled'));
    if (!btn) return null;
    btn.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = btn.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  }), 15, `[${post.code}] 找不到封面弹窗中的「完成」按钮。`);
  await click(donePt);

  await waitFor(() => evaluate(() => {
    const editorOpen = Boolean(document.querySelector('.cover-editor-content')?.offsetParent);
    const coverDiv = document.querySelector('.cover-main .cover-img');
    const bg = coverDiv ? getComputedStyle(coverDiv).backgroundImage : '';
    const hasBgCover = /url\(["']?https?:\/\//.test(bg);
    const hasImgCover = [...document.querySelectorAll('.cover-main img')]
      .some(img => img.naturalWidth >= 100 && !img.classList.contains('add-icon'));
    return !editorOpen && (hasBgCover || hasImgCover);
  }), 30, `[${post.code}] 等待 B 站封面保存完成超时。`);
}

async function ensureDeclarationAndCategory(post, browser) {
  const { evaluate, click } = browser;

  // 1. Creation statement (创作声明) -> 内容无需标注
  const currentDecl = await evaluate(() =>
    document.querySelector('.creation-statement-container input.bcc-select-input-inner')?.value?.trim() ?? '');
  if (currentDecl !== DEFAULT_DECLARATION) {
    const openPt = await evaluate(() => {
      const el = document.querySelector('.creation-statement-container .bcc-select-input-wrap');
      if (!el) return null;
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = el.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    });
    if (!openPt) throw new Error(`[${post.code}] 找不到 B 站创作声明下拉框。`);
    await click(openPt);
    await delay(400);
    const optPt = await waitFor(() => evaluate((target) => {
      const opt = [...document.querySelectorAll('.creation-statement-container .bcc-option')]
        .find(el => (el.innerText || el.textContent || '').trim() === target && el.offsetParent);
      if (!opt) return null;
      opt.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = opt.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    }, DEFAULT_DECLARATION), 8, `[${post.code}] 找不到创作声明选项「${DEFAULT_DECLARATION}」。`);
    await click(optPt);
    await delay(400);
    const verified = await evaluate(() =>
      document.querySelector('.creation-statement-container input.bcc-select-input-inner')?.value?.trim() ?? '');
    if (verified !== DEFAULT_DECLARATION) {
      throw new Error(`[${post.code}] 创作声明选择失败（当前：${verified || '空'}）。`);
    }
  }

  // 2. Partition (分区): explicitly select 知识 (auto-guess can pick unrelated categories like 汽车/vlog).
  const currentPart = await evaluate(() =>
    document.querySelector('.video-human-type .select-controller')?.innerText?.trim() ?? '');
  if (currentPart !== DEFAULT_CATEGORY) {
    const partPt = await evaluate(() => {
      const el = document.querySelector('.video-human-type .select-controller');
      if (!el) return null;
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = el.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    });
    if (!partPt) throw new Error(`[${post.code}] 找不到 B 站分区选择器。`);
    await click(partPt);
    await delay(400);
    const itemPt = await waitFor(() => evaluate((target) => {
      const el = document.querySelector(`.video-human-type .drop-list-v2-item[title="${target}"]`) ||
        [...document.querySelectorAll('.video-human-type .drop-list-v2-item')]
          .find(e => e.offsetParent && (e.innerText || '').trim() === target);
      if (!el) return null;
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = el.getBoundingClientRect();
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    }, DEFAULT_CATEGORY), 8, `[${post.code}] 找不到分区「${DEFAULT_CATEGORY}」。`);
    await click(itemPt);
    await delay(400);
    const verifiedPart = await evaluate(() =>
      document.querySelector('.video-human-type .select-controller')?.innerText?.trim() ?? '');
    if (verifiedPart !== DEFAULT_CATEGORY) {
      throw new Error(`[${post.code}] 分区选择失败（当前：${verifiedPart || '空'}）。`);
    }
  }
}

export async function stageUpload(post, browser, { autoPublish = false } = {}) {
  const { send, evaluate, click, key } = browser;

  await send('Page.enable');
  await send('DOM.enable');
  await send('Page.bringToFront');
  await send('Page.navigate', { url: uploadUrl });

  const uploadPage = await waitFor(() => evaluate(selector => {
    if (location.hostname === 'passport.bilibili.com') return 'login';
    return location.origin === 'https://member.bilibili.com' &&
      location.pathname === '/platform/upload/video/frame' &&
      Boolean(document.querySelector(selector) &&
        document.querySelector('micro-app[name="video-up"] input[name="buploader"]'));
  }, uploadButton), 25, '找不到 B 站视频上传入口，请查看 Edge 窗口。');
  if (uploadPage === 'login') throw new Error('请先在 Edge 登录 B 站，登录后重新运行原命令。');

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
    throw new Error(`[${post.code}] 已选择视频但页面未进入上传表单，请查看 Edge 窗口。`);
  }
  console.log(`[${post.code}] 已选择视频 ${basename(post.video)}，正在等待 B 站完成上传...`);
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
  }, titleField, descField, basename(post.video, '.mp4')), 900, `[${post.code}] 等待上传完成超时，请查看 Edge 窗口的上传状态。`);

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
    throw new Error(`[${post.code}] 页面未确认以下字段，请在 Edge 检查：${fieldsToReview.join('、')}。`);
  }

  console.log(`[${post.code}] 视频与文案已就绪，开始上传封面并设置创作声明/分区...`);
  await uploadCover(post, browser);
  await ensureDeclarationAndCategory(post, browser);
  const finalPart = await evaluate(() =>
    document.querySelector('.video-human-type .select-controller')?.innerText?.trim() ?? '');
  console.log(`[${post.code}] 封面、创作声明（${DEFAULT_DECLARATION}）与分区（${finalPart}）已就绪。`);

  if (!autoPublish) {
    console.log(`[${post.code}] 已填入全部信息（未开启 --publish），请在 Edge 确认后手动点击立即投稿。`);
    return;
  }

  await checkSecurityBlock(browser);
  const submitPt = await evaluate(() => {
    const btn = document.querySelector('span.submit-add') ||
      [...document.querySelectorAll('span, button')].find(el => el.offsetParent && (el.innerText || '').trim() === '立即投稿');
    if (!btn) return null;
    btn.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = btn.getBoundingClientRect();
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  });
  if (!submitPt) throw new Error(`[${post.code}] 找不到「立即投稿」按钮。`);
  await click(submitPt);

  await waitFor(async () => {
    await checkSecurityBlock(browser);
    return evaluate(() => {
      const text = document.body?.innerText ?? '';
      if (/稿件投递成功|投稿成功|再投一个|查看稿件/.test(text)) return true;
      return false;
    });
  }, 45, `[${post.code}] 点击立即投稿后未确认提交成功，请检查 Edge 窗口。`);
  console.log(`[${post.code}] B 站投稿成功！`);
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
    throw new Error('用法：node episodes/bilibili.mjs S1E06 [S1E07 ...] | --all [--check-only] [--publish] [--force] [--mark-published]');
  }

  const posts = [];
  const failures = [];
  const skipped = [];
  for (const code of targets) {
    try {
      const post = prepareEpisode(code);
      const record = publishedRecord(PLATFORM, post.code);
      const status = record ? '已发布 ' + record.publishedAt.slice(0, 10) + staleNote(record, post) : '未发布';
      console.log(post.code + '｜' + status + '｜' + post.title + '｜' + post.chapters + ' 个章节｜' +
        post.tags.length + ' 个标签｜简介 ' + post.description.length + ' 字符');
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
      console.log(`[${post.code}] 已登记为 B 站已发布。`);
    }
    return finish();
  }

  const browser = await connect(
    await pageTab(await openEdge('BilibiliEdge', uploadUrl), uploadUrl, url => url.includes('member.bilibili.com')),
    { acceptDialogs: true },
  );
  try {
    for (let i = 0; i < posts.length; i++) {
      await stageUpload(posts[i], browser, { autoPublish: values.publish });
      if (values.publish) recordPublished(PLATFORM, posts[i], { by: 'bilibili.mjs' });
      else console.log('在 Edge 提交投稿后，运行 node episodes/bilibili.mjs ' + posts[i].code + ' --mark-published 登记发布记录。');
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
