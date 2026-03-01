const PAPER_SPECS = {
  A4: { width: 210, height: 297, label: "A4 (210 × 297 mm)" },
  A5: { width: 148, height: 210, label: "A5 (148 × 210 mm)" },
  Letter: { width: 216, height: 279, label: "Letter (216 × 279 mm)" },
  B5: { width: 176, height: 250, label: "B5 (176 × 250 mm)" }
};

const ID_W = 856;
const ID_H = 540;
const ID_AR = ID_W / ID_H;
const DETECT_MAX_SIDE = 900;

const state = {
  pending: [],
  selected: [],
  previews: [],
  imageSeq: 0,
  previewSeq: 0,
  cvReady: Boolean(window.__opencvReady && window.cv)
};

const fileInput = document.getElementById("fileInput");
const paperSize = document.getElementById("paperSize");
const watermarkInput = document.getElementById("watermarkInput");
const pendingGrid = document.getElementById("pendingGrid");
const pendingCount = document.getElementById("pendingCount");
const selectedCount = document.getElementById("selectedCount");
const generateBtn = document.getElementById("generateBtn");
const statusText = document.getElementById("statusText");
const previewList = document.getElementById("previewList");
const savePdfBtn = document.getElementById("savePdfBtn");
const printBtn = document.getElementById("printBtn");
const clearPreviewBtn = document.getElementById("clearPreviewBtn");
const dynamicPrintStyleId = "dynamic-print-style";
let activePrintFrame = null;

bindEvents();
renderPending();
renderPreviews();
updateGenerateState();
if (state.cvReady) {
  setStatus("OpenCV.js 已就绪，上传时会自动执行方案一裁切拉正。", "ok");
}

function bindEvents() {
  fileInput.addEventListener("change", handleUpload);
  pendingGrid.addEventListener("click", handlePendingGridClick);
  generateBtn.addEventListener("click", generatePreview);
  previewList.addEventListener("click", handlePreviewActions);
  previewList.addEventListener("change", handlePreviewActions);
  previewList.addEventListener("keydown", handlePreviewInputKeydown);
  savePdfBtn.addEventListener("click", () => {
    if (!state.previews.length) {
      setStatus("打印预览区为空，无法保存PDF。", "warn");
      return;
    }
    preparePrintAndPrint({ mode: "pdf" });
  });
  printBtn.addEventListener("click", () => {
    if (!state.previews.length) {
      setStatus("打印预览区为空，无法打印。", "warn");
      return;
    }
    preparePrintAndPrint({ mode: "print" });
  });
  clearPreviewBtn.addEventListener("click", clearPreviews);
  window.addEventListener("beforeunload", cleanupAllObjectUrls);
  window.addEventListener("afterprint", handleAfterPrint);
  window.addEventListener("opencv-ready", () => {
    state.cvReady = true;
    setStatus("OpenCV.js 已就绪，后续上传将自动执行方案一裁切拉正。", "ok");
  });
}

function handlePreviewInputKeydown(event) {
  const input = event.target.closest("input[data-role='watermark-input']");
  if (!input) return;
  if (event.key !== "Enter") return;
  event.preventDefault();
  applyPreviewWatermark(input.dataset.id);
}

async function handleUpload(event) {
  const files = Array.from(event.target.files || []);
  if (!files.length) return;

  const imageFiles = files.filter((file) => file.type.startsWith("image/"));
  if (!imageFiles.length) {
    event.target.value = "";
    setStatus("没有可用图片，请重新选择。", "warn");
    return;
  }

  let added = 0;
  let normalized = 0;
  let fallback = 0;

  for (let i = 0; i < imageFiles.length; i += 1) {
    const file = imageFiles[i];
    setStatus(`正在处理第 ${i + 1}/${imageFiles.length} 张：${file.name}`, "");
    const prepared = await preparePendingImage(file);
    state.imageSeq += 1;
    state.pending.push({
      id: `img-${Date.now()}-${state.imageSeq}`,
      name: file.name,
      url: prepared.url,
      normalized: prepared.normalized
    });

    added += 1;
    if (prepared.normalized) {
      normalized += 1;
    } else {
      fallback += 1;
    }
  }

  event.target.value = "";
  renderPending();
  updateGenerateState();

  if (!state.cvReady) {
    setStatus(`已导入 ${added} 张图片。OpenCV 尚未就绪，当前使用原图。`, "warn");
    return;
  }

  const suffix = fallback > 0 ? `，${fallback} 张未命中方案一已回退原图` : "";
  setStatus(`已导入 ${added} 张图片，其中 ${normalized} 张已完成方案一拉正${suffix}。`, "ok");
}

async function preparePendingImage(file) {
  const rawUrl = URL.createObjectURL(file);
  if (!state.cvReady || !window.cv) {
    return { url: rawUrl, normalized: false };
  }

  let src = null;
  try {
    const img = await loadImageElement(rawUrl);
    src = cv.imread(img);
    const quad = detectIdQuadByScheme1(src);
    if (!quad) {
      return { url: rawUrl, normalized: false };
    }

    const warped = warpCard(src, quad);
    try {
      const blob = await matToBlob(warped, "image/jpeg", 0.95);
      const fixedUrl = URL.createObjectURL(blob);
      revokeUrl(rawUrl);
      return { url: fixedUrl, normalized: true };
    } finally {
      warped.delete();
    }
  } catch (err) {
    console.warn("方案一处理失败，回退原图", err);
    return { url: rawUrl, normalized: false };
  } finally {
    if (src) src.delete();
  }
}

function handlePendingGridClick(event) {
  const card = event.target.closest(".pending-card");
  if (!card) return;
  toggleSelect(card.dataset.id);
}

function toggleSelect(id) {
  const idx = state.selected.indexOf(id);
  if (idx >= 0) {
    state.selected.splice(idx, 1);
    renderPending();
    updateGenerateState();
    setStatus("已取消选择。", "");
    return;
  }

  if (state.selected.length >= 2) {
    setStatus("每次最多选择 2 张图片。", "warn");
    return;
  }

  state.selected.push(id);
  renderPending();
  updateGenerateState();

  if (state.selected.length === 2) {
    setStatus("已选满 2 张，点击“生成打印预览”。", "ok");
  } else {
    setStatus("已选择 1 张，再选择 1 张即可生成。", "");
  }
}

function generatePreview() {
  if (state.selected.length !== 2) {
    setStatus("请选择 2 张图片后再生成。", "warn");
    return;
  }

  const pair = state.selected
    .map((id) => state.pending.find((item) => item.id === id))
    .filter(Boolean);

  if (pair.length !== 2) {
    setStatus("选择状态异常，请重新选择图片。", "warn");
    state.selected = [];
    renderPending();
    updateGenerateState();
    return;
  }

  const spec = PAPER_SPECS[paperSize.value] || PAPER_SPECS.A4;
  const watermark = watermarkInput.value.trim();

  state.previewSeq += 1;
  state.previews.push({
    id: `preview-${Date.now()}-${state.previewSeq}`,
    index: state.previewSeq,
    createdAt: new Date(),
    paper: spec,
    watermark,
    front: pair[0],
    back: pair[1],
    frontRotate: 0,
    backRotate: 0
  });

  const consumedIds = new Set(state.selected);
  state.pending = state.pending.filter((item) => !consumedIds.has(item.id));
  state.selected = [];

  renderPending();
  renderPreviews();
  updateGenerateState();
  setStatus(`已新增第 ${state.previewSeq} 张打印预览。`, "ok");
}

function renderPending() {
  pendingGrid.innerHTML = "";
  pendingCount.textContent = `${state.pending.length} 张`;

  if (!state.pending.length) {
    pendingGrid.appendChild(createEmpty("上传图片后会显示在这里"));
    return;
  }

  state.pending.forEach((item) => {
    const selectedIndex = state.selected.indexOf(item.id);
    const card = document.createElement("button");
    card.type = "button";
    card.className = `pending-card${selectedIndex >= 0 ? " selected" : ""}`;
    card.dataset.id = item.id;

    const img = document.createElement("img");
    img.className = "pending-thumb";
    img.src = item.url;
    img.alt = item.name;

    const meta = document.createElement("p");
    meta.className = "pending-meta";
    meta.textContent = item.normalized ? `${item.name} · 方案一拉正` : item.name;

    card.appendChild(img);
    card.appendChild(meta);

    if (selectedIndex >= 0) {
      const order = document.createElement("span");
      order.className = "pending-order";
      order.textContent = selectedIndex === 0 ? "正面" : "反面";
      card.appendChild(order);
    }

    pendingGrid.appendChild(card);
  });
}

function renderPreviews() {
  previewList.innerHTML = "";

  if (!state.previews.length) {
    previewList.appendChild(createEmpty("每次点击生成后，这里会新增一张打印预览"));
    return;
  }

  state.previews.forEach((preview) => {
    previewList.appendChild(buildPreviewCard(preview));
  });
}

function buildPreviewCard(preview) {
  const article = document.createElement("article");
  article.className = "preview-card";
  article.dataset.id = preview.id;

  const head = document.createElement("div");
  head.className = "preview-head";

  const topRow = document.createElement("div");
  topRow.className = "preview-head-row";
  const topRowMain = document.createElement("div");
  topRowMain.className = "preview-head-row-main";
  const titleBlock = document.createElement("div");
  titleBlock.className = "preview-title-block";

  const title = document.createElement("h3");
  title.className = "preview-title-inline";
  title.textContent = `打印预览 #${preview.index}`;

  const meta = document.createElement("div");
  meta.className = "preview-meta";
  meta.dataset.role = "preview-meta";
  meta.textContent = `${formatDateTime(preview.createdAt)} · ${preview.paper.label}`;

  const tools = document.createElement("div");
  tools.className = "preview-tools";

  const paperField = document.createElement("div");
  paperField.className = "preview-tool-field";
  const paperTag = document.createElement("span");
  paperTag.className = "preview-tool-tag";
  paperTag.textContent = "纸张";
  const paperSelect = document.createElement("select");
  paperSelect.className = "preview-tool-select";
  paperSelect.dataset.action = "change-paper";
  paperSelect.dataset.id = preview.id;
  for (const [key, spec] of Object.entries(PAPER_SPECS)) {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = spec.label;
    option.selected = key === getPaperKeyByLabel(preview.paper.label);
    paperSelect.appendChild(option);
  }
  paperField.appendChild(paperTag);
  paperField.appendChild(paperSelect);
  tools.appendChild(paperField);

  const watermarkField = document.createElement("div");
  watermarkField.className = "preview-tool-field watermark-field";
  const watermarkTag = document.createElement("span");
  watermarkTag.className = "preview-tool-tag";
  watermarkTag.textContent = "水印";
  const watermarkInline = document.createElement("div");
  watermarkInline.className = "watermark-inline";
  const watermarkEdit = document.createElement("input");
  watermarkEdit.type = "text";
  watermarkEdit.maxLength = 24;
  watermarkEdit.className = "preview-tool-input";
  watermarkEdit.dataset.role = "watermark-input";
  watermarkEdit.dataset.id = preview.id;
  watermarkEdit.value = preview.watermark || "";
  watermarkEdit.placeholder = "输入水印文案";
  const applyWatermarkBtn = document.createElement("button");
  applyWatermarkBtn.type = "button";
  applyWatermarkBtn.className = "preview-tool-btn";
  applyWatermarkBtn.dataset.action = "apply-watermark";
  applyWatermarkBtn.dataset.id = preview.id;
  applyWatermarkBtn.textContent = "应用水印";
  watermarkInline.appendChild(watermarkEdit);
  watermarkInline.appendChild(applyWatermarkBtn);
  watermarkField.appendChild(watermarkTag);
  watermarkField.appendChild(watermarkInline);
  tools.appendChild(watermarkField);

  titleBlock.appendChild(title);
  titleBlock.appendChild(meta);
  topRowMain.appendChild(titleBlock);
  topRowMain.appendChild(tools);

  const removeBtn = document.createElement("button");
  removeBtn.type = "button";
  removeBtn.className = "delete-btn";
  removeBtn.dataset.action = "remove-preview";
  removeBtn.dataset.id = preview.id;
  removeBtn.textContent = "删除";

  topRow.appendChild(topRowMain);
  topRow.appendChild(removeBtn);

  head.appendChild(topRow);

  const sheet = document.createElement("div");
  sheet.className = "preview-sheet";
  sheet.style.setProperty("--paper-width-mm", String(preview.paper.width));
  sheet.style.setProperty("--paper-height-mm", String(preview.paper.height));
  sheet.style.setProperty("--paper-width-ratio", String(preview.paper.width));
  sheet.style.setProperty("--paper-height-ratio", String(preview.paper.height));

  const paper = document.createElement("div");
  paper.className = "preview-paper";

  const layout = document.createElement("div");
  layout.className = "id-layout";
  layout.appendChild(buildFaceBlock("正面", preview.front, preview.watermark, preview.id, "front", preview.frontRotate));
  layout.appendChild(buildFaceBlock("反面", preview.back, preview.watermark, preview.id, "back", preview.backRotate));
  paper.appendChild(layout);
  sheet.appendChild(paper);

  article.appendChild(head);
  article.appendChild(sheet);
  return article;
}

function buildFaceBlock(label, imageInfo, watermarkText, previewId, side, rotate = 0) {
  const face = document.createElement("section");
  face.className = "id-slot";

  const sideLabel = document.createElement("span");
  sideLabel.className = "slot-label";
  sideLabel.textContent = label;

  const frame = document.createElement("div");
  frame.className = "id-card";

  const img = document.createElement("img");
  img.src = imageInfo.url;
  img.alt = `${label}-${imageInfo.name}`;
  img.dataset.action = "rotate-face";
  img.dataset.id = previewId;
  img.dataset.side = side;
  img.title = "点击旋转 180°";
  if (rotate === 180) {
    img.classList.add("is-rotated");
  }

  frame.appendChild(img);

  if (watermarkText) {
    const watermarkLayer = document.createElement("div");
    watermarkLayer.className = "watermark-layer";
    watermarkLayer.style.backgroundImage = buildWatermarkPattern(watermarkText);
    frame.appendChild(watermarkLayer);
  }

  const fileName = document.createElement("p");
  fileName.className = "slot-file";
  fileName.textContent = imageInfo.name;

  face.appendChild(sideLabel);
  face.appendChild(frame);
  face.appendChild(fileName);

  return face;
}

function buildWatermarkPattern(text) {
  const safe = escapeForSvg(text.slice(0, 24));
  const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='220' height='148' viewBox='0 0 220 148'><g transform='rotate(-24 110 74)'><text x='8' y='80' fill='rgba(175,44,29,0.22)' font-size='21' font-family='Avenir Next, PingFang SC, Noto Sans SC, sans-serif'>${safe}</text></g></svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
}

function escapeForSvg(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/\"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function handlePreviewActions(event) {
  const rotateTarget = event.target.closest("[data-action='rotate-face']");
  if (rotateTarget) {
    rotatePreviewFace(rotateTarget);
    return;
  }

  const paperSelect = event.target.closest("[data-action='change-paper']");
  if (paperSelect) {
    changePreviewPaper(paperSelect.dataset.id, paperSelect.value);
    return;
  }

  const applyWatermark = event.target.closest("[data-action='apply-watermark']");
  if (applyWatermark) {
    applyPreviewWatermark(applyWatermark.dataset.id);
    return;
  }

  const trigger = event.target.closest("[data-action='remove-preview']");
  if (!trigger) return;
  removePreview(trigger.dataset.id);
}

function rotatePreviewFace(targetEl) {
  const previewId = targetEl?.dataset?.id;
  const side = targetEl?.dataset?.side;
  if (!previewId || (side !== "front" && side !== "back")) return;
  const preview = state.previews.find((item) => item.id === previewId);
  if (!preview) return;

  const key = side === "front" ? "frontRotate" : "backRotate";
  preview[key] = preview[key] === 180 ? 0 : 180;
  targetEl.classList.toggle("is-rotated", preview[key] === 180);
}

function changePreviewPaper(previewId, paperKey) {
  if (!previewId) return;
  const preview = state.previews.find((item) => item.id === previewId);
  if (!preview) return;

  const nextPaper = PAPER_SPECS[paperKey];
  if (!nextPaper) return;
  preview.paper = nextPaper;

  const card = previewList.querySelector(`.preview-card[data-id="${previewId}"]`);
  if (!card) {
    renderPreviews();
    return;
  }

  const sheet = card.querySelector(".preview-sheet");
  const meta = card.querySelector("[data-role='preview-meta']");
  if (sheet) {
    sheet.style.setProperty("--paper-width-mm", String(nextPaper.width));
    sheet.style.setProperty("--paper-height-mm", String(nextPaper.height));
    sheet.style.setProperty("--paper-width-ratio", String(nextPaper.width));
    sheet.style.setProperty("--paper-height-ratio", String(nextPaper.height));
  }
  if (meta) {
    meta.textContent = `${formatDateTime(preview.createdAt)} · ${nextPaper.label}`;
  }
}

function applyPreviewWatermark(previewId) {
  if (!previewId) return;
  const preview = state.previews.find((item) => item.id === previewId);
  if (!preview) return;

  const input = previewList.querySelector(`input[data-role='watermark-input'][data-id='${previewId}']`);
  const value = input ? input.value.trim().slice(0, 24) : "";
  preview.watermark = value;
  renderPreviews();
}

function getPaperKeyByLabel(label) {
  for (const [key, spec] of Object.entries(PAPER_SPECS)) {
    if (spec.label === label) return key;
  }
  return "A4";
}

function removePreview(previewId) {
  const idx = state.previews.findIndex((item) => item.id === previewId);
  if (idx < 0) return;

  const [removed] = state.previews.splice(idx, 1);
  revokeUrl(removed.front.url);
  revokeUrl(removed.back.url);
  renderPreviews();
  setStatus(`已删除打印预览 #${removed.index}。`, "");
}

function clearPreviews() {
  if (!state.previews.length) {
    setStatus("当前没有可清空的预览。", "warn");
    return;
  }

  state.previews.forEach((item) => {
    revokeUrl(item.front.url);
    revokeUrl(item.back.url);
  });
  state.previews = [];
  removeDynamicPrintStyle();

  renderPreviews();
  setStatus("打印预览已清空。", "");
}

function updateGenerateState() {
  selectedCount.textContent = String(state.selected.length);
  const ready = state.selected.length === 2;
  generateBtn.disabled = !ready;
  generateBtn.textContent = ready ? "生成打印预览" : "请选择 2 张图片";
}

function createEmpty(text) {
  const empty = document.createElement("div");
  empty.className = "empty-state";
  empty.textContent = text;
  return empty;
}

function formatDateTime(time) {
  return time.toLocaleString("zh-CN", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit"
  });
}

function setStatus(message, type = "") {
  statusText.textContent = message;
  statusText.classList.remove("warn", "ok");
  if (type === "warn") {
    statusText.classList.add("warn");
  } else if (type === "ok") {
    statusText.classList.add("ok");
  }
}

function revokeUrl(url) {
  if (!url) return;
  try {
    URL.revokeObjectURL(url);
  } catch (err) {
    console.warn("revokeObjectURL failed", err);
  }
}

function cleanupAllObjectUrls() {
  const allUrls = new Set();
  state.pending.forEach((item) => allUrls.add(item.url));
  state.previews.forEach((item) => {
    allUrls.add(item.front.url);
    allUrls.add(item.back.url);
  });
  allUrls.forEach((url) => revokeUrl(url));
}

function preparePrintAndPrint({ mode = "print" } = {}) {
  syncAllDraftWatermarks();
  printPreviewsInFrame(mode);
}

function handleAfterPrint() {
  document.body.classList.remove("is-printing");
}

function syncAllDraftWatermarks() {
  const inputs = previewList.querySelectorAll("input[data-role='watermark-input'][data-id]");
  inputs.forEach((input) => {
    const preview = state.previews.find((item) => item.id === input.dataset.id);
    if (!preview) return;
    preview.watermark = input.value.trim().slice(0, 24);
  });
  renderPreviews();
}

function applyDynamicPrintPageRule() {
  if (!state.previews.length) {
    removeDynamicPrintStyle();
    return;
  }

  const first = state.previews[0].paper;
  const samePaper = state.previews.every(
    (item) => item.paper && item.paper.width === first.width && item.paper.height === first.height
  );

  if (!samePaper) {
    ensureDynamicPrintStyle("@media print { @page { margin: 0; } }");
    setStatus("检测到多种纸张尺寸，将按页面内容打印；请在打印对话框确认纸型。", "warn");
    return;
  }

  ensureDynamicPrintStyle(
    `@media print { @page { size: ${first.width}mm ${first.height}mm; margin: 0; } }`
  );
}

function ensureDynamicPrintStyle(cssText) {
  let styleEl = document.getElementById(dynamicPrintStyleId);
  if (!styleEl) {
    styleEl = document.createElement("style");
    styleEl.id = dynamicPrintStyleId;
    document.head.appendChild(styleEl);
  }
  styleEl.textContent = cssText;
}

function removeDynamicPrintStyle() {
  const styleEl = document.getElementById(dynamicPrintStyleId);
  if (styleEl) styleEl.remove();
}

function buildPrintDocumentHtml() {
  const first = state.previews[0]?.paper;
  const samePaper = first && state.previews.every(
    (item) => item.paper && item.paper.width === first.width && item.paper.height === first.height
  );
  const pageRule = samePaper
    ? `@page { size: ${first.width}mm ${first.height}mm; margin: 0; }`
    : "@page { margin: 0; }";

  const pages = state.previews
    .map((preview, index) => {
      const watermarkFront = preview.watermark
        ? `<div class="watermark-layer" style="background-image:${buildWatermarkPattern(preview.watermark)}"></div>`
        : "";
      const watermarkBack = preview.watermark
        ? `<div class="watermark-layer" style="background-image:${buildWatermarkPattern(preview.watermark)}"></div>`
        : "";
      const frontRotClass = preview.frontRotate === 180 ? "is-rotated" : "";
      const backRotClass = preview.backRotate === 180 ? "is-rotated" : "";
      const lastClass = index === state.previews.length - 1 ? " last" : "";
      return `
        <section class="print-page${lastClass}" style="--paper-width-mm:${preview.paper.width};--paper-height-mm:${preview.paper.height};width:${preview.paper.width}mm;height:${preview.paper.height}mm;">
          <div class="preview-paper">
            <div class="id-layout">
              <section class="id-slot">
                <div class="id-card">
                  <img class="${frontRotClass}" src="${escapeHtml(preview.front.url)}" alt="">
                  ${watermarkFront}
                </div>
              </section>
              <section class="id-slot">
                <div class="id-card">
                  <img class="${backRotClass}" src="${escapeHtml(preview.back.url)}" alt="">
                  ${watermarkBack}
                </div>
              </section>
            </div>
          </div>
        </section>
      `;
    })
    .join("");

  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>print</title>
  <style>
    ${pageRule}
    * { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    html, body { margin: 0; padding: 0; background: #fff; }
    body { font-family: "Avenir Next", "PingFang SC", "Noto Sans SC", sans-serif; }
    .print-page {
      display: block;
      margin: 0;
      padding: 0;
      overflow: hidden;
      break-after: page;
      page-break-after: always;
      break-inside: avoid;
      page-break-inside: avoid;
    }
    .print-page.last {
      break-after: auto;
      page-break-after: auto;
    }
    .preview-paper {
      width: 100%;
      height: 100%;
      margin: 0;
      position: relative;
      background: #fff;
    }
    .id-layout {
      position: absolute;
      inset: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12mm;
    }
    .id-card {
      position: relative;
      width: 85.6mm;
      height: 54mm;
      border-radius: 3.18mm;
      overflow: hidden;
      border: 0.35mm solid rgba(73, 60, 44, 0.45);
      background: #fff;
    }
    .id-card img {
      width: 100%;
      height: 100%;
      object-fit: cover;
      transform-origin: center center;
    }
    .id-card img.is-rotated { transform: rotate(180deg); }
    .watermark-layer {
      position: absolute;
      inset: 0;
      pointer-events: none;
      background-repeat: repeat;
      background-size: 220px 148px;
    }
  </style>
</head>
<body>${pages}</body>
</html>`;
}

function printPreviewsInFrame(mode = "print") {
  if (activePrintFrame) {
    activePrintFrame.remove();
    activePrintFrame = null;
  }

  const iframe = document.createElement("iframe");
  iframe.style.position = "fixed";
  iframe.style.right = "0";
  iframe.style.bottom = "0";
  iframe.style.width = "0";
  iframe.style.height = "0";
  iframe.style.border = "0";
  iframe.setAttribute("aria-hidden", "true");
  document.body.appendChild(iframe);
  activePrintFrame = iframe;

  const doc = iframe.contentWindow?.document;
  if (!doc) {
    setStatus("打印失败：无法创建打印文档。", "warn");
    iframe.remove();
    activePrintFrame = null;
    return;
  }

  doc.open();
  doc.write(buildPrintDocumentHtml());
  doc.close();

  const first = state.previews[0]?.paper;
  const samePaper = first && state.previews.every(
    (item) => item.paper && item.paper.width === first.width && item.paper.height === first.height
  );
  if (!samePaper) {
    setStatus("当前包含多种纸张尺寸，建议按纸型分别打印以获得准确尺寸。", "warn");
  }

  const frameWindow = iframe.contentWindow;
  if (!frameWindow) {
    setStatus("打印失败：无法访问打印窗口。", "warn");
    iframe.remove();
    activePrintFrame = null;
    return;
  }

  waitFrameImagesLoaded(doc).then(() => {
    if (mode === "pdf") {
      setStatus("正在打开打印窗口，请选择“另存为PDF”进行保存。", "ok");
    } else {
      setStatus("正在打开打印窗口，请确认纸张大小与边距设置。", "");
    }
    frameWindow.focus();
    frameWindow.print();
    setTimeout(() => {
      iframe.remove();
      if (activePrintFrame === iframe) activePrintFrame = null;
    }, 300);
  });
}

function waitFrameImagesLoaded(doc) {
  const imgs = Array.from(doc.images || []);
  if (!imgs.length) return Promise.resolve();
  return Promise.all(
    imgs.map((img) => new Promise((resolve) => {
      if (img.complete) {
        resolve();
        return;
      }
      const done = () => resolve();
      img.addEventListener("load", done, { once: true });
      img.addEventListener("error", done, { once: true });
    }))
  ).then(() => undefined);
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("图片加载失败"));
    img.src = src;
  });
}

function matToBlob(mat, type = "image/jpeg", quality = 0.95) {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement("canvas");
    canvas.width = mat.cols;
    canvas.height = mat.rows;
    cv.imshow(canvas, mat);
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error("canvas.toBlob failed"));
        return;
      }
      resolve(blob);
    }, type, quality);
  });
}

function detectIdQuadByScheme1(srcBgr) {
  let proc = srcBgr;
  let scaled = null;
  let scale = 1;
  const longSide = Math.max(srcBgr.cols, srcBgr.rows);

  if (longSide > DETECT_MAX_SIDE) {
    scale = DETECT_MAX_SIDE / longSide;
    scaled = new cv.Mat();
    cv.resize(
      srcBgr,
      scaled,
      new cv.Size(Math.round(srcBgr.cols * scale), Math.round(srcBgr.rows * scale)),
      0,
      0,
      cv.INTER_AREA
    );
    proc = scaled;
  }

  let quad = null;
  try {
    quad = approxCardByContours(proc);
    if (!quad) return null;

    if (scale < 1) {
      quad = quad.map((p) => ({ x: p.x / scale, y: p.y / scale }));
    }

    const refined = refineQuadByWarpEdge(srcBgr, quad);
    if (refined) {
      quad = refined;
    }

    const ordered = orientByLongEdge(orderPointsClockwise(quad));
    return isReasonableQuad(ordered, srcBgr.cols, srcBgr.rows) ? ordered : null;
  } finally {
    if (scaled) scaled.delete();
  }
}

function refineQuadByWarpEdge(src, quad) {
  const margin = 60;
  const warpW = ID_W + margin * 2;
  const warpH = ID_H + margin * 2;
  const dstQuad = [
    { x: margin, y: margin },
    { x: margin + ID_W - 1, y: margin },
    { x: margin + ID_W - 1, y: margin + ID_H - 1 },
    { x: margin, y: margin + ID_H - 1 }
  ];

  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, dstQuad.flatMap((p) => [p.x, p.y]));
  const H = cv.getPerspectiveTransform(srcTri, dstTri);
  const Hinv = new cv.Mat();
  cv.invert(H, Hinv);

  const warped = new cv.Mat();
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const edge = new cv.Mat();

  try {
    cv.warpPerspective(src, warped, H, new cv.Size(warpW, warpH), cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
    cv.cvtColor(warped, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    computeDualCannyFromBlur(blur, edge, {
      minLow: 10,
      baseLowFactor: 0.62,
      baseHighFactor: 1.36,
      eqLowFactor: 0.45,
      eqHighFactor: 1.5
    });

    const leftX0 = margin;
    const rightX0 = margin + ID_W - 1;
    const topY0 = margin;
    const bottomY0 = margin + ID_H - 1;
    const span = 70;
    const crop = 35;

    const leftPts = [];
    const rightPts = [];
    for (let y = topY0 + crop; y <= bottomY0 - crop; y += 1) {
      const lx = findNearestEdgeX(edge, y, leftX0 - span, leftX0 + span, leftX0);
      const rx = findNearestEdgeX(edge, y, rightX0 - span, rightX0 + span, rightX0);
      if (lx !== null) leftPts.push({ x: lx, y });
      if (rx !== null) rightPts.push({ x: rx, y });
    }

    const topPts = [];
    const bottomPts = [];
    for (let x = leftX0 + crop; x <= rightX0 - crop; x += 1) {
      const ty = findNearestEdgeY(edge, x, topY0 - span, topY0 + span, topY0);
      const by = findNearestEdgeY(edge, x, bottomY0 - span, bottomY0 + span, bottomY0);
      if (ty !== null) topPts.push({ x, y: ty });
      if (by !== null) bottomPts.push({ x, y: by });
    }

    const leftLine = fitLineAxByC(leftPts);
    const rightLine = fitLineAxByC(rightPts);
    const topLine = fitLineAxByC(topPts);
    const bottomLine = fitLineAxByC(bottomPts);
    if (!leftLine || !rightLine || !topLine || !bottomLine) {
      return null;
    }

    const tl = intersectLines(leftLine, topLine);
    const tr = intersectLines(rightLine, topLine);
    const br = intersectLines(rightLine, bottomLine);
    const bl = intersectLines(leftLine, bottomLine);
    if (!tl || !tr || !br || !bl) {
      return null;
    }

    return mapPointsByH([tl, tr, br, bl], Hinv);
  } catch (_) {
    return null;
  } finally {
    srcTri.delete();
    dstTri.delete();
    H.delete();
    Hinv.delete();
    warped.delete();
    gray.delete();
    blur.delete();
    edge.delete();
  }
}

function findNearestEdgeX(edgeMat, y, xMin, xMax, refX) {
  const start = Math.max(0, Math.min(xMin, xMax));
  const end = Math.min(edgeMat.cols - 1, Math.max(xMin, xMax));
  let bestX = null;
  let bestD = Infinity;
  for (let x = start; x <= end; x += 1) {
    if (edgeMat.ucharPtr(y, x)[0] > 0) {
      const d = Math.abs(x - refX);
      if (d < bestD) {
        bestD = d;
        bestX = x;
      }
    }
  }
  return bestX;
}

function findNearestEdgeY(edgeMat, x, yMin, yMax, refY) {
  const start = Math.max(0, Math.min(yMin, yMax));
  const end = Math.min(edgeMat.rows - 1, Math.max(yMin, yMax));
  let bestY = null;
  let bestD = Infinity;
  for (let y = start; y <= end; y += 1) {
    if (edgeMat.ucharPtr(y, x)[0] > 0) {
      const d = Math.abs(y - refY);
      if (d < bestD) {
        bestD = d;
        bestY = y;
      }
    }
  }
  return bestY;
}

function mapPointsByH(points, H) {
  const srcMat = cv.matFromArray(points.length, 1, cv.CV_32FC2, points.flatMap((p) => [p.x, p.y]));
  const dstMat = new cv.Mat();

  try {
    cv.perspectiveTransform(srcMat, dstMat, H);
    const out = [];
    for (let i = 0; i < dstMat.rows; i += 1) {
      out.push({ x: dstMat.data32F[i * 2], y: dstMat.data32F[i * 2 + 1] });
    }
    return out;
  } finally {
    srcMat.delete();
    dstMat.delete();
  }
}

function approxCardByContours(srcBgr) {
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const edges = new cv.Mat();
  const morph = new cv.Mat();
  const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(9, 9));
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();

  try {
    cv.cvtColor(srcBgr, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    computeDualCannyFromBlur(blur, edges, {
      minLow: 14,
      baseLowFactor: 0.66,
      baseHighFactor: 1.33,
      eqLowFactor: 0.5,
      eqHighFactor: 1.45
    });

    cv.morphologyEx(edges, morph, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), 2);
    cv.dilate(morph, morph, kernel, new cv.Point(-1, -1), 1);

    cv.findContours(morph, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    if (contours.size() === 0) return null;

    const imgArea = srcBgr.rows * srcBgr.cols;
    const imgDiag = Math.hypot(srcBgr.cols, srcBgr.rows);
    let best = null;
    let bestScore = -Infinity;

    for (let i = 0; i < contours.size(); i += 1) {
      const c = contours.get(i);
      const area = cv.contourArea(c);
      if (area < imgArea * 0.04) {
        c.delete();
        continue;
      }

      const rect = cv.minAreaRect(c);
      const box = cv.RotatedRect.points(rect);
      const rw = rect.size.width;
      const rh = rect.size.height;
      const ar = Math.max(rw, rh) / Math.max(1e-6, Math.min(rw, rh));
      const rectArea = Math.max(1e-6, rw * rh);
      const areaRatio = area / imgArea;
      const fillRatio = area / rectArea;
      const arScore = clamp01(1 - Math.abs(ar - ID_AR) / (ID_AR * 0.35));
      const fillScore = clamp01((fillRatio - 0.35) / 0.55);
      const areaScore = areaRatio <= 0.4
        ? clamp01(areaRatio / 0.4)
        : clamp01(1 - (areaRatio - 0.4) / 0.45);
      const centerDist = Math.hypot(rect.center.x - srcBgr.cols * 0.5, rect.center.y - srcBgr.rows * 0.5);
      const centerScore = clamp01(1 - centerDist / (imgDiag * 0.65));
      let score = 0.45 * arScore + 0.23 * fillScore + 0.22 * areaScore + 0.1 * centerScore;

      const edgeFitQuad = quadFromContourEdgeIntersections(c, box);
      let quad = edgeFitQuad;
      if (edgeFitQuad) {
        const rightAngleScore = quadRightAngleScore(quad);
        score += 0.22 + 0.14 * rightAngleScore;
      } else {
        quad = box.map((p) => ({ x: p.x, y: p.y }));
        score -= 0.08;
      }

      if (score > bestScore) {
        bestScore = score;
        best = quad;
      }

      c.delete();
    }

    return best;
  } finally {
    gray.delete();
    blur.delete();
    edges.delete();
    morph.delete();
    kernel.delete();
    contours.delete();
    hierarchy.delete();
  }
}

function lineFromSegmentAxByC(x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const norm = Math.hypot(dx, dy);
  if (norm < 1e-6) return null;
  const a = dy / norm;
  const b = -dx / norm;
  const c = -(a * x1 + b * y1);
  return { a, b, c };
}

function fitLineAxByC(points) {
  if (!points || points.length < 20) return null;

  const mat = cv.matFromArray(points.length, 1, cv.CV_32FC2, points.flatMap((p) => [p.x, p.y]));
  const line = new cv.Mat();

  try {
    cv.fitLine(mat, line, cv.DIST_L2, 0, 0.01, 0.01);
    const vx = line.data32F[0];
    const vy = line.data32F[1];
    const x0 = line.data32F[2];
    const y0 = line.data32F[3];

    const a = vy;
    const b = -vx;
    const c = -(a * x0 + b * y0);
    const norm = Math.hypot(a, b);
    if (norm < 1e-6) return null;
    return { a: a / norm, b: b / norm, c: c / norm };
  } finally {
    mat.delete();
    line.delete();
  }
}

function pointLineDistance(line, p) {
  return Math.abs(line.a * p.x + line.b * p.y + line.c);
}

function percentile(values, q) {
  if (!values || values.length === 0) return 0;
  const arr = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.min(arr.length - 1, Math.floor((arr.length - 1) * q)));
  return arr[idx];
}

function fitRobustLineAxByC(points, minPoints = 20) {
  if (!points || points.length < minPoints) return null;
  let subset = points;
  let line = null;

  for (let iter = 0; iter < 2; iter += 1) {
    line = fitLineAxByC(subset);
    if (!line) return null;
    const dists = subset.map((p) => pointLineDistance(line, p));
    const q75 = percentile(dists, 0.75);
    const thr = Math.max(1.6, q75 * 1.35);
    const filtered = subset.filter((p) => pointLineDistance(line, p) <= thr);
    if (filtered.length < minPoints) break;
    subset = filtered;
  }

  return fitLineAxByC(subset);
}

function intersectLines(l1, l2) {
  const d = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(d) < 1e-6) return null;
  const x = (l1.b * l2.c - l2.b * l1.c) / d;
  const y = (l1.c * l2.a - l2.c * l1.a) / d;
  return { x, y };
}

function quadFromContourEdgeIntersections(contour, rectBox) {
  const box = orientByLongEdge(orderPointsClockwise(rectBox.map((p) => ({ x: p.x, y: p.y }))));
  const center = {
    x: (box[0].x + box[1].x + box[2].x + box[3].x) * 0.25,
    y: (box[0].y + box[1].y + box[2].y + box[3].y) * 0.25
  };

  const w = (dist(box[0], box[1]) + dist(box[2], box[3])) * 0.5;
  const h = (dist(box[1], box[2]) + dist(box[3], box[0])) * 0.5;
  if (w < 1 || h < 1) return null;

  const ux = (box[1].x - box[0].x) / Math.max(1e-6, dist(box[1], box[0]));
  const uy = (box[1].y - box[0].y) / Math.max(1e-6, dist(box[1], box[0]));
  const vx = (box[3].x - box[0].x) / Math.max(1e-6, dist(box[3], box[0]));
  const vy = (box[3].y - box[0].y) / Math.max(1e-6, dist(box[3], box[0]));

  const hx = w * 0.5;
  const hy = h * 0.5;
  const bandX = Math.max(6, hx * 0.18);
  const bandY = Math.max(6, hy * 0.2);
  const tolV = Math.max(4, w * 0.055);
  const tolH = Math.max(4, h * 0.075);

  const leftRef = lineFromSegmentAxByC(box[0].x, box[0].y, box[3].x, box[3].y);
  const rightRef = lineFromSegmentAxByC(box[1].x, box[1].y, box[2].x, box[2].y);
  const topRef = lineFromSegmentAxByC(box[0].x, box[0].y, box[1].x, box[1].y);
  const bottomRef = lineFromSegmentAxByC(box[3].x, box[3].y, box[2].x, box[2].y);
  if (!leftRef || !rightRef || !topRef || !bottomRef) return null;

  const leftPts = [];
  const rightPts = [];
  const topPts = [];
  const bottomPts = [];

  for (let i = 0; i < contour.rows; i += 1) {
    const p = contour.intPtr(i, 0);
    const px = p[0];
    const py = p[1];
    const dx = px - center.x;
    const dy = py - center.y;
    const lx = dx * ux + dy * uy;
    const ly = dx * vx + dy * vy;

    const pObj = { x: px, y: py };
    if (Math.abs(ly) <= hy * 0.88) {
      const dl = pointLineDistance(leftRef, pObj);
      const dr = pointLineDistance(rightRef, pObj);
      if (dl <= dr && dl <= tolV) leftPts.push(pObj);
      else if (dr < dl && dr <= tolV) rightPts.push(pObj);
    }

    if (Math.abs(lx) <= hx * 0.88) {
      const dt = pointLineDistance(topRef, pObj);
      const db = pointLineDistance(bottomRef, pObj);
      if (dt <= db && dt <= tolH) topPts.push(pObj);
      else if (db < dt && db <= tolH) bottomPts.push(pObj);
    }
  }

  if (leftPts.length < 20 || rightPts.length < 20 || topPts.length < 20 || bottomPts.length < 20) {
    for (let i = 0; i < contour.rows; i += 1) {
      const p = contour.intPtr(i, 0);
      const px = p[0];
      const py = p[1];
      const dx = px - center.x;
      const dy = py - center.y;
      const lx = dx * ux + dy * uy;
      const ly = dx * vx + dy * vy;

      if (Math.abs(ly) <= hy * 0.92) {
        if (lx <= -hx + bandX) leftPts.push({ x: px, y: py });
        if (lx >= hx - bandX) rightPts.push({ x: px, y: py });
      }
      if (Math.abs(lx) <= hx * 0.92) {
        if (ly <= -hy + bandY) topPts.push({ x: px, y: py });
        if (ly >= hy - bandY) bottomPts.push({ x: px, y: py });
      }
    }
  }

  const leftLine = fitRobustLineAxByC(leftPts);
  const rightLine = fitRobustLineAxByC(rightPts);
  const topLine = fitRobustLineAxByC(topPts);
  const bottomLine = fitRobustLineAxByC(bottomPts);
  if (!leftLine || !rightLine || !topLine || !bottomLine) return null;

  const tl = intersectLines(leftLine, topLine);
  const tr = intersectLines(rightLine, topLine);
  const br = intersectLines(rightLine, bottomLine);
  const bl = intersectLines(leftLine, bottomLine);
  if (!tl || !tr || !br || !bl) return null;

  return orientByLongEdge(orderPointsClockwise([tl, tr, br, bl]));
}

function quadRightAngleScore(quad) {
  if (!quad || quad.length !== 4) return 0;

  let sum = 0;
  for (let i = 0; i < 4; i += 1) {
    const p0 = quad[(i + 3) % 4];
    const p1 = quad[i];
    const p2 = quad[(i + 1) % 4];
    const v1x = p0.x - p1.x;
    const v1y = p0.y - p1.y;
    const v2x = p2.x - p1.x;
    const v2y = p2.y - p1.y;
    const n1 = Math.hypot(v1x, v1y);
    const n2 = Math.hypot(v2x, v2y);
    if (n1 < 1e-6 || n2 < 1e-6) continue;
    const cos = Math.abs((v1x * v2x + v1y * v2y) / (n1 * n2));
    sum += 1 - Math.min(1, cos);
  }

  return sum / 4;
}

function computeDualCannyFromBlur(blurGray, edgesOut, cfg = {}) {
  const minLow = cfg.minLow ?? 12;
  const baseLowFactor = cfg.baseLowFactor ?? 0.66;
  const baseHighFactor = cfg.baseHighFactor ?? 1.33;
  const eqLowFactor = cfg.eqLowFactor ?? 0.5;
  const eqHighFactor = cfg.eqHighFactor ?? 1.45;

  const eq = new cv.Mat();
  const edgesBase = new cv.Mat();
  const edgesEq = new cv.Mat();

  try {
    const medBase = medianGray(blurGray);
    const lowBase = Math.max(minLow, Math.floor(baseLowFactor * medBase));
    const highBase = Math.min(255, Math.floor(baseHighFactor * medBase));
    cv.Canny(blurGray, edgesBase, lowBase, highBase, 3, true);

    cv.equalizeHist(blurGray, eq);
    const medEq = medianGray(eq);
    const lowEq = Math.max(minLow, Math.floor(eqLowFactor * medEq));
    const highEq = Math.min(255, Math.floor(eqHighFactor * medEq));
    cv.Canny(eq, edgesEq, lowEq, highEq, 3, true);

    cv.bitwise_or(edgesBase, edgesEq, edgesOut);
    return { lowBase, highBase, lowEq, highEq, medBase, medEq };
  } finally {
    eq.delete();
    edgesBase.delete();
    edgesEq.delete();
  }
}

function medianGray(grayMat) {
  const hist = new Array(256).fill(0);
  for (let y = 0; y < grayMat.rows; y += 1) {
    for (let x = 0; x < grayMat.cols; x += 1) {
      const v = grayMat.ucharPtr(y, x)[0];
      hist[v] += 1;
    }
  }

  const half = (grayMat.rows * grayMat.cols) / 2;
  let cum = 0;
  for (let i = 0; i < 256; i += 1) {
    cum += hist[i];
    if (cum >= half) return i;
  }

  return 127;
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  if (v < 0) return 0;
  if (v > 1) return 1;
  return v;
}

function orderPointsClockwise(points) {
  const pts = points.map((p) => ({ x: p.x, y: p.y }));
  const center = pts.reduce((acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), { x: 0, y: 0 });
  center.x /= pts.length;
  center.y /= pts.length;

  pts.sort((a, b) => Math.atan2(a.y - center.y, a.x - center.x) - Math.atan2(b.y - center.y, b.x - center.x));

  let start = 0;
  let minSum = Infinity;
  for (let i = 0; i < pts.length; i += 1) {
    const s = pts[i].x + pts[i].y;
    if (s < minSum) {
      minSum = s;
      start = i;
    }
  }

  const ordered = [];
  for (let i = 0; i < 4; i += 1) ordered.push(pts[(start + i) % 4]);
  return ordered;
}

function orientByLongEdge(quad) {
  const candidates = [
    quad,
    [quad[1], quad[2], quad[3], quad[0]],
    [quad[2], quad[3], quad[0], quad[1]],
    [quad[3], quad[0], quad[1], quad[2]]
  ];

  let best = candidates[0];
  let bestScore = -Infinity;

  for (const q of candidates) {
    const w = (dist(q[0], q[1]) + dist(q[2], q[3])) / 2;
    const h = (dist(q[1], q[2]) + dist(q[3], q[0])) / 2;
    const ratio = w / Math.max(h, 1e-6);
    const score = 1 - Math.abs(ratio - ID_AR) / ID_AR;
    if (score > bestScore) {
      bestScore = score;
      best = q;
    }
  }

  return best;
}

function dist(p1, p2) {
  return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}

function isReasonableQuad(quad, width, height) {
  if (!quad || quad.length !== 4) return false;
  const borderX = width * 0.25;
  const borderY = height * 0.25;

  for (const p of quad) {
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
    if (p.x < -borderX || p.x > width + borderX) return false;
    if (p.y < -borderY || p.y > height + borderY) return false;
  }

  const ord = orientByLongEdge(orderPointsClockwise(quad));
  const w = (dist(ord[0], ord[1]) + dist(ord[2], ord[3])) * 0.5;
  const h = (dist(ord[1], ord[2]) + dist(ord[3], ord[0])) * 0.5;
  if (w < 40 || h < 40) return false;

  const ar = w / Math.max(1e-6, h);
  return ar > 1.25 && ar < 1.95;
}

function warpCard(src, quad) {
  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
    0, 0,
    ID_W - 1, 0,
    ID_W - 1, ID_H - 1,
    0, ID_H - 1
  ]);
  const matrix = cv.getPerspectiveTransform(srcTri, dstTri);
  const dst = new cv.Mat();

  try {
    cv.warpPerspective(src, dst, matrix, new cv.Size(ID_W, ID_H), cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
    return dst;
  } finally {
    srcTri.delete();
    dstTri.delete();
    matrix.delete();
  }
}
