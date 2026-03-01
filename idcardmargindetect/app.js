const ID_W = 856;
const ID_H = 540;
const ID_AR = ID_W / ID_H;
const DETECT_MAX_SIDE = 900;
const ID_CORNER_RADIUS_MM = 3.18;
const ID_HEIGHT_MM = 54.0;
const ID_CORNER_RADIUS_PX = Math.round((ID_CORNER_RADIUS_MM / ID_HEIGHT_MM) * ID_H);
const ORIENT_EVAL_MAX_SIDE = 360;
const ORIENT_SAMPLE_STEP = 1;

const state = {
  ready: false,
  imageEl: null,
  imageName: ""
};

const fileInput = document.getElementById("fileInput");
const runBtn = document.getElementById("runBtn");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const clearLogBtn = document.getElementById("clearLogBtn");
const logContentEl = document.getElementById("logContent");
const inputCanvas = document.getElementById("inputCanvas");
const outputCanvas = document.getElementById("outputCanvas");

const MAX_LOG_LINES = 300;
const logLines = [];
const debugViews = {};
document.querySelectorAll("[data-debug-key]").forEach((el) => {
  const key = el.getAttribute("data-debug-key");
  if (!key) return;
  debugViews[key] = {
    canvas: el.querySelector("canvas"),
    meta: el.querySelector("pre")
  };
});

window.addEventListener("opencv-ready", () => {
  state.ready = true;
  status("OpenCV.js 已加载，可开始处理图片。");
});

if (clearLogBtn) {
  clearLogBtn.addEventListener("click", () => {
    clearLogs();
    logInfo("日志已清空。");
  });
}

clearDebugViews();

fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  await loadImage(url, file.name);
  URL.revokeObjectURL(url);
});

document.querySelectorAll("button[data-demo]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const name = btn.getAttribute("data-demo");
    const label = btn.getAttribute("data-demo-label") || name;
    if (!name) return;
    await loadImage(`./${name}`, label);
  });
});

runBtn.addEventListener("click", () => {
  if (!state.ready || !state.imageEl) return;
  processCurrentImage();
});

function status(text) {
  statusEl.textContent = text;
  logInfo(text);
}

function nowString() {
  return new Date().toLocaleTimeString("zh-CN", { hour12: false });
}

function appendLog(level, message) {
  const line = `[${nowString()}] [${level}] ${message}`;
  logLines.push(line);
  if (logLines.length > MAX_LOG_LINES) {
    logLines.splice(0, logLines.length - MAX_LOG_LINES);
  }
  if (logContentEl) {
    logContentEl.textContent = logLines.join("\n");
    logContentEl.scrollTop = logContentEl.scrollHeight;
  }
}

function logInfo(message) {
  appendLog("INFO", message);
}

function logWarn(message) {
  appendLog("WARN", message);
}

function logError(message) {
  appendLog("ERROR", message);
}

function clearLogs() {
  logLines.length = 0;
  if (logContentEl) {
    logContentEl.textContent = "";
  }
}

async function loadImage(src, name) {
  logInfo(`开始加载图片：${name}`);
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      state.imageEl = img;
      state.imageName = name;
      drawToCanvas(inputCanvas, img);
      clearCanvas(outputCanvas);
      clearDebugViews();
      resultEl.textContent = "图片已加载，点击“开始识别”。";
      runBtn.disabled = !state.ready;
      status(`已加载：${name}`);
      logInfo(`图片尺寸：${img.naturalWidth}x${img.naturalHeight}`);
    };
    img.onerror = () => {
      status(`加载失败：${name}`);
      logError(`图片加载失败：${name}`);
    };
    img.src = src;
  } catch (err) {
    status(`加载异常：${String(err)}`);
    logError(`加载异常：${String(err)}`);
  }
}

function drawToCanvas(canvas, img) {
  const ctx = canvas.getContext("2d");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
}

function clearCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

function clearDebugViews() {
  for (const key of Object.keys(debugViews)) {
    const item = debugViews[key];
    if (item.meta) item.meta.textContent = "暂无数据";
    if (item.canvas) clearCanvas(item.canvas);
  }
}

function setDebugMeta(key, text) {
  const item = debugViews[key];
  if (!item || !item.meta) return;
  item.meta.textContent = text;
}

function setSchemeSkipped(prefix, reason) {
  for (const key of Object.keys(debugViews)) {
    if (key.startsWith(`${prefix}-`)) setDebugMeta(key, reason);
  }
}

function showDebugMat(key, mat, metaText = "") {
  const item = debugViews[key];
  if (!item || !item.canvas) return;
  cv.imshow(item.canvas, mat);
  if (metaText) setDebugMeta(key, metaText);
}

function matToRgba(src) {
  const out = new cv.Mat();
  if (src.channels() === 4) {
    src.copyTo(out);
  } else if (src.channels() === 3) {
    cv.cvtColor(src, out, cv.COLOR_RGB2RGBA);
  } else {
    cv.cvtColor(src, out, cv.COLOR_GRAY2RGBA);
  }
  return out;
}

function processCurrentImage() {
  status("处理中：检测身份证区域...");
  logInfo(`开始识别：${state.imageName || "未命名图片"}`);
  clearDebugViews();
  const t0 = performance.now();

  const src = cv.imread(state.imageEl);
  const draw = src.clone();

  try {
    const quad = detectIdQuad(src);
    if (!quad) {
      resultEl.textContent = "未检测到身份证四边形，请更换图片或增强光照。";
      status("处理完成：未检测到身份证区域。");
      logWarn("识别结束：未检测到有效身份证边缘。");
      return;
    }

    drawQuad(draw, quad);
    cv.imshow(inputCanvas, draw);

    const warped = warpCard(src, quad);
    const orientation = estimateCardSideAndRotation(warped);
    const side = orientation.side;
    const rotate = orientation.rotate;
    const corrected = applyRotation(warped, rotate);

    cv.imshow(outputCanvas, corrected);
    applyRoundedCardMask(outputCanvas, ID_CORNER_RADIUS_PX);

    resultEl.innerHTML = [
      `图片：<b>${escapeHtml(state.imageName)}</b>`,
      `身份证面别：<b>${side.label}</b>`,
      `方向校正：<b>${rotate}°</b>`,
      `方向置信度：<b>${orientation.confidence.toFixed(2)}</b>`,
      `方向诊断：<b>${escapeHtml(formatOrientationDebug(orientation.debug))}</b>`,
      `提取结果：<b>${ID_W} × ${ID_H}</b>`,
      `处理耗时：<b>${Math.round(performance.now() - t0)} ms</b>`
    ].join("<br>");
    status("处理完成。已输出身份证平面矫正图。");
    logInfo(
      `识别成功：面别=${side.label}，旋转=${rotate}°，置信度=${orientation.confidence.toFixed(2)}，耗时=${Math.round(performance.now() - t0)}ms`
    );

    warped.delete();
    corrected.delete();
  } catch (err) {
    resultEl.textContent = `处理失败：${String(err)}`;
    status("处理失败，请检查控制台。");
    logError(`处理失败：${String(err)}`);
    console.error(err);
  } finally {
    src.delete();
    draw.delete();
  }
}

function detectIdQuad(srcBgr) {
  let proc = srcBgr;
  let scaled = null;
  let scale = 1;
  const longSide = Math.max(srcBgr.cols, srcBgr.rows);
  logInfo(`检测输入尺寸：${srcBgr.cols}x${srcBgr.rows}`);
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
    logInfo(`图像已缩放用于检测，scale=${scale.toFixed(3)}，尺寸=${proc.cols}x${proc.rows}`);
  }
  setDebugMeta("s1-final", `输入尺寸: ${proc.cols}x${proc.rows}\nscale: ${scale.toFixed(3)}`);

  logInfo("尝试方案1：轮廓检测。");
  let hitMethod = "";
  let quad = approxCardByContours(proc);
  if (quad) hitMethod = "s1";
  if (!quad) {
    logWarn("方案1失败，尝试方案2：边缘投影+直线拟合。");
    quad = cardByEdgeProjectionAndFitLine(proc);
    if (quad) hitMethod = "s2";
  } else {
    setSchemeSkipped("s2", "未执行：方案1已命中");
    setSchemeSkipped("s3", "未执行：方案1已命中");
    setSchemeSkipped("s4", "未执行：方案1已命中");
  }
  if (!quad) {
    logWarn("方案2失败，尝试方案3：Hough 长线段检测。");
    quad = cardByHoughLongLines(proc);
    if (quad) hitMethod = "s3";
  } else if (hitMethod === "s2") {
    setSchemeSkipped("s3", "未执行：方案2已命中");
    setSchemeSkipped("s4", "未执行：方案2已命中");
  }
  if (!quad) {
    logWarn("方案3失败，尝试方案4：边缘点 minAreaRect 拟合。");
    quad = cardByMinAreaRectFromEdges(proc);
    if (quad) hitMethod = "s4";
  } else if (hitMethod === "s3") {
    setSchemeSkipped("s4", "未执行：方案3已命中");
  }
  if (scaled) scaled.delete();
  if (!quad) {
    logWarn("所有检测方案均未找到身份证四边形。");
    return null;
  }
  logInfo("已检测到身份证四边形，进入边缘精修。");

  if (scale < 1) {
    quad = quad.map((p) => ({ x: p.x / scale, y: p.y / scale }));
  }

  const refined = refineQuadByWarpEdge(srcBgr, quad);
  if (refined) {
    quad = refined;
    logInfo("边缘精修成功。");
  } else {
    logWarn("边缘精修失败，使用初始四边形结果。");
  }
  let ordered = orderPointsClockwise(quad);
  ordered = orientByLongEdge(ordered);
  return ordered;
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
    showDebugMat("rf-warp", warped, `warp尺寸: ${warpW}x${warpH}`);
    cv.cvtColor(warped, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);
    const rfCanny = computeDualCannyFromBlur(blur, edge, {
      minLow: 10,
      baseLowFactor: 0.62,
      baseHighFactor: 1.36,
      eqLowFactor: 0.45,
      eqHighFactor: 1.50
    });
    showDebugMat(
      "rf-edge",
      edge,
      `Canny(原图): ${rfCanny.lowBase}/${rfCanny.highBase}\nCanny(均衡): ${rfCanny.lowEq}/${rfCanny.highEq}`
    );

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
      showDebugMat(
        "rf-final",
        edge,
        `边缘点数量: L=${leftPts.length}, R=${rightPts.length}, T=${topPts.length}, B=${bottomPts.length}\n状态: 直线拟合失败`
      );
      return null;
    }

    const tl = intersectLines(leftLine, topLine);
    const tr = intersectLines(rightLine, topLine);
    const br = intersectLines(rightLine, bottomLine);
    const bl = intersectLines(leftLine, bottomLine);
    if (!tl || !tr || !br || !bl) {
      showDebugMat(
        "rf-final",
        edge,
        `边缘点数量: L=${leftPts.length}, R=${rightPts.length}, T=${topPts.length}, B=${bottomPts.length}\n状态: 交点计算失败`
      );
      return null;
    }

    const refinedWarp = [tl, tr, br, bl];
    const refineDbg = matToRgba(edge);
    drawQuad(refineDbg, refinedWarp);
    showDebugMat(
      "rf-final",
      refineDbg,
      `边缘点数量: L=${leftPts.length}, R=${rightPts.length}, T=${topPts.length}, B=${bottomPts.length}\n状态: 精修成功`
    );
    refineDbg.delete();
    return mapPointsByH(refinedWarp, Hinv);
  } catch (_) {
    setDebugMeta("rf-final", "状态: 精修异常");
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
  let s1ContoursDbg = null;

  try {
    cv.cvtColor(srcBgr, gray, cv.COLOR_RGBA2GRAY);
    showDebugMat("s1-gray", gray, `尺寸: ${gray.cols}x${gray.rows}`);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    const canny = computeDualCannyFromBlur(blur, edges, {
      minLow: 14,
      baseLowFactor: 0.66,
      baseHighFactor: 1.33,
      eqLowFactor: 0.50,
      eqHighFactor: 1.45
    });
    showDebugMat(
      "s1-edges",
      edges,
      `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}`
    );

    cv.morphologyEx(edges, morph, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), 2);
    cv.dilate(morph, morph, kernel, new cv.Point(-1, -1), 1);
    showDebugMat("s1-morph", morph, "闭运算x2 + 膨胀x1");

    cv.findContours(morph, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    s1ContoursDbg = matToRgba(morph);
    if (contours.size() === 0) {
      showDebugMat("s1-contours", s1ContoursDbg, "findContours外轮廓数: 0");
      showDebugMat(
        "s1-final",
        morph,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓数: 0`
      );
      s1ContoursDbg.delete();
      s1ContoursDbg = null;
      return null;
    }

    const imgArea = srcBgr.rows * srcBgr.cols;
    const imgDiag = Math.hypot(srcBgr.cols, srcBgr.rows);
    let best = null;
    let bestScore = -Infinity;
    let bestMeta = null;
    let accepted = 0;
    let usedEdgeFit = false;

    for (let i = 0; i < contours.size(); i += 1) {
      const c = contours.get(i);
      drawContourPolyline(s1ContoursDbg, c, new cv.Scalar(255, 180, 0, 255), 2);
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
      const areaScore = areaRatio <= 0.40
        ? clamp01(areaRatio / 0.40)
        : clamp01(1 - (areaRatio - 0.40) / 0.45);
      const centerDist = Math.hypot(rect.center.x - srcBgr.cols * 0.5, rect.center.y - srcBgr.rows * 0.5);
      const centerScore = clamp01(1 - centerDist / (imgDiag * 0.65));
      let score = 0.45 * arScore + 0.23 * fillScore + 0.22 * areaScore + 0.10 * centerScore;
      accepted += 1;

      const edgeFitQuad = quadFromContourEdgeIntersections(c, box);
      let quad = edgeFitQuad;
      if (edgeFitQuad) {
        const rightAngleScore = quadRightAngleScore(quad);
        score += 0.22 + 0.14 * rightAngleScore;
      } else {
        // edge-fit失败时，退回最小外接矩形
        quad = box.map((p) => ({ x: p.x, y: p.y }));
        score -= 0.08;
      }

      if (score > bestScore) {
        bestScore = score;
        best = quad;
        bestMeta = { areaRatio, fillRatio, ar };
        usedEdgeFit = Boolean(edgeFitQuad);
      }

      c.delete();
    }

    showDebugMat("s1-contours", s1ContoursDbg, `findContours外轮廓数: ${contours.size()}`);
    s1ContoursDbg.delete();
    s1ContoursDbg = null;

    const s1Dbg = matToRgba(morph);
    if (best) drawQuad(s1Dbg, orderPointsClockwise(best));
    showDebugMat(
      "s1-final",
      s1Dbg,
      `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 候选数: ${accepted}\nbestScore: ${bestScore > -Infinity ? bestScore.toFixed(3) : "n/a"}\narea=${bestMeta ? bestMeta.areaRatio.toFixed(3) : "n/a"}, fill=${bestMeta ? bestMeta.fillRatio.toFixed(3) : "n/a"}, ar=${bestMeta ? bestMeta.ar.toFixed(3) : "n/a"}\n候选来源: ${usedEdgeFit ? "四边交点(edge-fit)" : "最小外接矩形(fallback)"}`
    );
    s1Dbg.delete();

    return best;
  } finally {
    gray.delete();
    blur.delete();
    edges.delete();
    morph.delete();
    kernel.delete();
    contours.delete();
    hierarchy.delete();
    if (s1ContoursDbg) s1ContoursDbg.delete();
  }
}

function cardByEdgeProjectionAndFitLine(srcBgr) {
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const gx = new cv.Mat();
  const gy = new cv.Mat();
  const absGx = new cv.Mat();
  const absGy = new cv.Mat();
  const mag = new cv.Mat();
  const mask = new cv.Mat();

  try {
    cv.cvtColor(srcBgr, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    cv.Sobel(blur, gx, cv.CV_32F, 1, 0, 3, 1, 0, cv.BORDER_DEFAULT);
    cv.Sobel(blur, gy, cv.CV_32F, 0, 1, 3, 1, 0, cv.BORDER_DEFAULT);
    cv.convertScaleAbs(gx, absGx);
    cv.convertScaleAbs(gy, absGy);
    cv.addWeighted(absGx, 0.5, absGy, 0.5, 0, mag);
    showDebugMat("s2-grad", mag, "Sobel融合梯度幅值");
    cv.threshold(mag, mask, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    showDebugMat("s2-mask", mask, "Otsu二值化mask");

    const rows = gray.rows;
    const cols = gray.cols;
    const vHist = new Float32Array(cols);
    const hHist = new Float32Array(rows);

    const vPts = [];
    const hPts = [];
    for (let y = 0; y < rows; y += 1) {
      for (let x = 0; x < cols; x += 1) {
        if (mask.ucharPtr(y, x)[0] === 0) continue;
        const ax = absGx.ucharPtr(y, x)[0];
        const ay = absGy.ucharPtr(y, x)[0];
        if (ax > ay) {
          vHist[x] += 1;
          vPts.push({ x, y });
        } else if (ay > ax) {
          hHist[y] += 1;
          hPts.push({ x, y });
        }
      }
    }

    const vHistS = smooth1d(vHist, 61);
    const hHistS = smooth1d(hHist, 61);
    const xPair = outermostIndices(vHistS, 0.4);
    const yPair = outermostIndices(hHistS, 0.4);
    if (!xPair || !yPair) {
      showDebugMat(
        "s2-proj",
        mask,
        `mask点数: v=${vPts.length}, h=${hPts.length}\n状态: 投影峰值不足`
      );
      setDebugMeta("s2-final", "状态: 未进入四边形拟合");
      return null;
    }

    const [leftX, rightX] = xPair;
    const [topY, bottomY] = yPair;
    const xWin = 12;
    const yWin = 12;

    const s2Proj = matToRgba(mask);
    cv.line(s2Proj, new cv.Point(leftX, 0), new cv.Point(leftX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Proj, new cv.Point(rightX, 0), new cv.Point(rightX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Proj, new cv.Point(0, topY), new cv.Point(cols - 1, topY), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Proj, new cv.Point(0, bottomY), new cv.Point(cols - 1, bottomY), new cv.Scalar(255, 128, 0, 255), 2);
    showDebugMat(
      "s2-proj",
      s2Proj,
      `mask点数: v=${vPts.length}, h=${hPts.length}\n投影位置: x=[${leftX}, ${rightX}], y=[${topY}, ${bottomY}]`
    );
    s2Proj.delete();

    const leftPts = vPts.filter((p) => Math.abs(p.x - leftX) <= xWin);
    const rightPts = vPts.filter((p) => Math.abs(p.x - rightX) <= xWin);
    const topPts = hPts.filter((p) => Math.abs(p.y - topY) <= yWin);
    const bottomPts = hPts.filter((p) => Math.abs(p.y - bottomY) <= yWin);

    const leftLine = fitLineAxByC(leftPts);
    const rightLine = fitLineAxByC(rightPts);
    const topLine = fitLineAxByC(topPts);
    const bottomLine = fitLineAxByC(bottomPts);
    if (!leftLine || !rightLine || !topLine || !bottomLine) {
      const s2Fail = matToRgba(mask);
      cv.line(s2Fail, new cv.Point(leftX, 0), new cv.Point(leftX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
      cv.line(s2Fail, new cv.Point(rightX, 0), new cv.Point(rightX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
      cv.line(s2Fail, new cv.Point(0, topY), new cv.Point(cols - 1, topY), new cv.Scalar(255, 128, 0, 255), 2);
      cv.line(s2Fail, new cv.Point(0, bottomY), new cv.Point(cols - 1, bottomY), new cv.Scalar(255, 128, 0, 255), 2);
      showDebugMat(
        "s2-final",
        s2Fail,
        `mask点数: v=${vPts.length}, h=${hPts.length}\n窗口点数: L=${leftPts.length}, R=${rightPts.length}, T=${topPts.length}, B=${bottomPts.length}\n状态: 直线拟合失败`
      );
      s2Fail.delete();
      return null;
    }

    const tl = intersectLines(leftLine, topLine);
    const tr = intersectLines(rightLine, topLine);
    const br = intersectLines(rightLine, bottomLine);
    const bl = intersectLines(leftLine, bottomLine);
    if (!tl || !tr || !br || !bl) {
      showDebugMat(
        "s2-final",
        mask,
        `mask点数: v=${vPts.length}, h=${hPts.length}\n状态: 交点计算失败`
      );
      return null;
    }

    const s2Dbg = matToRgba(mask);
    cv.line(s2Dbg, new cv.Point(leftX, 0), new cv.Point(leftX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Dbg, new cv.Point(rightX, 0), new cv.Point(rightX, rows - 1), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Dbg, new cv.Point(0, topY), new cv.Point(cols - 1, topY), new cv.Scalar(255, 128, 0, 255), 2);
    cv.line(s2Dbg, new cv.Point(0, bottomY), new cv.Point(cols - 1, bottomY), new cv.Scalar(255, 128, 0, 255), 2);
    drawQuad(s2Dbg, [tl, tr, br, bl]);
    showDebugMat(
      "s2-final",
      s2Dbg,
      `mask点数: v=${vPts.length}, h=${hPts.length}\n窗口点数: L=${leftPts.length}, R=${rightPts.length}, T=${topPts.length}, B=${bottomPts.length}\n状态: 命中`
    );
    s2Dbg.delete();

    return [tl, tr, br, bl];
  } finally {
    gray.delete();
    blur.delete();
    gx.delete();
    gy.delete();
    absGx.delete();
    absGy.delete();
    mag.delete();
    mask.delete();
  }
}

function cardByHoughLongLines(srcBgr) {
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const edges = new cv.Mat();
  const morph = new cv.Mat();
  const lines = new cv.Mat();
  const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));

  try {
    cv.cvtColor(srcBgr, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    const canny = computeDualCannyFromBlur(blur, edges, {
      minLow: 10,
      baseLowFactor: 0.50,
      baseHighFactor: 1.60,
      eqLowFactor: 0.40,
      eqHighFactor: 1.70
    });
    showDebugMat(
      "s3-edges",
      edges,
      `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}`
    );

    cv.morphologyEx(edges, morph, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), 2);
    cv.dilate(morph, morph, kernel, new cv.Point(-1, -1), 1);
    showDebugMat("s3-morph", morph, "闭运算x2 + 膨胀x1");

    const dim = Math.max(srcBgr.cols, srcBgr.rows);
    const minLineLength = Math.max(60, Math.round(dim * 0.35));
    const maxLineGap = Math.max(10, Math.round(dim * 0.03));
    const threshold = Math.max(28, Math.round(dim * 0.07));
    cv.HoughLinesP(morph, lines, 1, Math.PI / 180, threshold, minLineLength, maxLineGap);

    if (lines.rows < 4) {
      showDebugMat(
        "s3-final",
        morph,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\nHough线段: ${lines.rows}\n状态: 线段过少`
      );
      logWarn(`方案3失败：Hough 线段过少（${lines.rows}）。`);
      return null;
    }

    const segments = [];
    const angleBins = 36;
    const angleHist = new Float32Array(angleBins);
    for (let i = 0; i < lines.rows; i += 1) {
      const x1 = lines.data32S[i * 4 + 0];
      const y1 = lines.data32S[i * 4 + 1];
      const x2 = lines.data32S[i * 4 + 2];
      const y2 = lines.data32S[i * 4 + 3];
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len < minLineLength * 0.8) continue;

      const line = lineFromSegmentAxByC(x1, y1, x2, y2);
      if (!line) continue;
      const theta = normalizeAngle0Pi(Math.atan2(dy, dx));
      const mx = (x1 + x2) * 0.5;
      const my = (y1 + y2) * 0.5;
      segments.push({ theta, mx, my, len, line });

      const bin = Math.min(angleBins - 1, Math.max(0, Math.floor((theta / Math.PI) * angleBins)));
      angleHist[bin] += len;
    }

    if (segments.length < 4) {
      showDebugMat(
        "s3-final",
        morph,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\n状态: 有效长线不足`
      );
      logWarn(`方案3失败：有效长线不足（${segments.length}）。`);
      return null;
    }

    let bestBin = 0;
    let bestVal = -1;
    for (let i = 0; i < angleHist.length; i += 1) {
      if (angleHist[i] > bestVal) {
        bestVal = angleHist[i];
        bestBin = i;
      }
    }

    const thetaMain = ((bestBin + 0.5) / angleBins) * Math.PI;
    const thetaOrtho = normalizeAngle0Pi(thetaMain + Math.PI * 0.5);
    const angleTol = (22 * Math.PI) / 180;

    const familyA = segments.filter((s) => angleDistance0Pi(s.theta, thetaMain) <= angleTol);
    const familyB = segments.filter((s) => angleDistance0Pi(s.theta, thetaOrtho) <= angleTol);
    const s3Dbg = matToRgba(morph);
    for (const s of familyA) {
      const p1 = segmentEndsByMidTheta(s.mx, s.my, s.theta, s.len * 0.5);
      cv.line(
        s3Dbg,
        new cv.Point(Math.round(p1.x1), Math.round(p1.y1)),
        new cv.Point(Math.round(p1.x2), Math.round(p1.y2)),
        new cv.Scalar(255, 120, 0, 255),
        2,
        cv.LINE_AA
      );
    }
    for (const s of familyB) {
      const p1 = segmentEndsByMidTheta(s.mx, s.my, s.theta, s.len * 0.5);
      cv.line(
        s3Dbg,
        new cv.Point(Math.round(p1.x1), Math.round(p1.y1)),
        new cv.Point(Math.round(p1.x2), Math.round(p1.y2)),
        new cv.Scalar(0, 200, 255, 255),
        2,
        cv.LINE_AA
      );
    }
    if (familyA.length < 2 || familyB.length < 2) {
      showDebugMat(
        "s3-lines",
        s3Dbg,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 正交分组不足`
      );
      setDebugMeta("s3-final", "状态: 未进入四边形求交");
      s3Dbg.delete();
      logWarn(
        `方案3失败：两组正交长线不足，A=${familyA.length}，B=${familyB.length}。`
      );
      return null;
    }

    const aPair = pickOuterLinePairByTheta(familyA, thetaMain, Math.min(srcBgr.cols, srcBgr.rows) * 0.22);
    const bPair = pickOuterLinePairByTheta(familyB, thetaOrtho, Math.min(srcBgr.cols, srcBgr.rows) * 0.22);
    if (!aPair || !bPair) {
      showDebugMat(
        "s3-lines",
        s3Dbg,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 外侧线对选择失败`
      );
      setDebugMeta("s3-final", "状态: 外侧线对选择失败");
      s3Dbg.delete();
      logWarn("方案3失败：无法稳定选出外侧线对。");
      return null;
    }

    const [lineA0, lineA1] = aPair[0].pos <= aPair[1].pos
      ? [aPair[0].line, aPair[1].line]
      : [aPair[1].line, aPair[0].line];
    const [lineB0, lineB1] = bPair[0].pos <= bPair[1].pos
      ? [bPair[0].line, bPair[1].line]
      : [bPair[1].line, bPair[0].line];

    const p00 = intersectLines(lineA0, lineB0);
    const p10 = intersectLines(lineA1, lineB0);
    const p11 = intersectLines(lineA1, lineB1);
    const p01 = intersectLines(lineA0, lineB1);
    const raw = [p00, p10, p11, p01];
    if (raw.some((p) => !p)) {
      showDebugMat(
        "s3-final",
        s3Dbg,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 交点计算失败`
      );
      s3Dbg.delete();
      logWarn("方案3失败：直线交点计算失败。");
      return null;
    }

    const ordered = orientByLongEdge(orderPointsClockwise(raw));
    const tl = ordered[0];
    const tr = ordered[1];
    const br = ordered[2];
    const bl = ordered[3];
    if (!tl || !tr || !br || !bl) {
      showDebugMat(
        "s3-final",
        s3Dbg,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 点排序失败`
      );
      s3Dbg.delete();
      logWarn("方案3失败：直线交点计算失败。");
      return null;
    }

    const quad = [tl, tr, br, bl];
    if (!isReasonableQuad(quad, srcBgr.cols, srcBgr.rows)) {
      drawQuad(s3Dbg, quad);
      showDebugMat(
        "s3-final",
        s3Dbg,
        `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 几何约束不满足`
      );
      s3Dbg.delete();
      logWarn("方案3失败：四边形几何约束不满足。");
      return null;
    }

    showDebugMat(
      "s3-lines",
      s3Dbg,
      `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}`
    );
    drawQuad(s3Dbg, quad);
    showDebugMat(
      "s3-final",
      s3Dbg,
      `Hough线段: ${lines.rows}, 有效长线: ${segments.length}\nA组: ${familyA.length}, B组: ${familyB.length}\n状态: 命中`
    );
    s3Dbg.delete();
    logInfo(`方案3命中：Hough线段=${lines.rows}，A组=${familyA.length}，B组=${familyB.length}。`);
    return quad;
  } catch (err) {
    setDebugMeta("s3-final", `状态: 方案3异常\n${String(err)}`);
    logWarn(`方案3异常：${String(err)}`);
    return null;
  } finally {
    gray.delete();
    blur.delete();
    edges.delete();
    morph.delete();
    lines.delete();
    kernel.delete();
  }
}

function cardByMinAreaRectFromEdges(srcBgr) {
  const gray = new cv.Mat();
  const blur = new cv.Mat();
  const edges = new cv.Mat();
  const morph = new cv.Mat();
  const kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  let s4Dbg = null;

  try {
    cv.cvtColor(srcBgr, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);

    const canny = computeDualCannyFromBlur(blur, edges, {
      minLow: 8,
      baseLowFactor: 0.45,
      baseHighFactor: 1.45,
      eqLowFactor: 0.36,
      eqHighFactor: 1.60
    });
    showDebugMat(
      "s4-edges",
      edges,
      `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}`
    );
    cv.morphologyEx(edges, morph, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), 2);
    cv.dilate(morph, morph, kernel, new cv.Point(-1, -1), 1);
    showDebugMat("s4-morph", morph, "闭运算x2 + 膨胀x1");
    cv.findContours(morph, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    s4Dbg = matToRgba(morph);
    const imgArea = srcBgr.cols * srcBgr.rows;
    const imgDiag = Math.hypot(srcBgr.cols, srcBgr.rows);
    let bestQuad = null;
    let bestScore = -Infinity;
    let bestMeta = null;
    let contourCands = 0;
    for (let i = 0; i < contours.size(); i += 1) {
      const c = contours.get(i);
      const area = cv.contourArea(c);
      if (area < imgArea * 0.01) {
        c.delete();
        continue;
      }

      const rect = cv.minAreaRect(c);
      const rw = rect.size.width;
      const rh = rect.size.height;
      const rectArea = rw * rh;
      const areaRatio = rectArea / imgArea;
      if (rectArea < imgArea * 0.03 || rectArea > imgArea * 0.85) {
        c.delete();
        continue;
      }

      const ar = Math.max(rw, rh) / Math.max(1e-6, Math.min(rw, rh));
      if (ar < 1.20 || ar > 2.00) {
        c.delete();
        continue;
      }

      const fillRatio = area / Math.max(1e-6, rectArea);
      const arScore = clamp01(1 - Math.abs(ar - ID_AR) / (ID_AR * 0.45));
      const fillScore = clamp01((fillRatio - 0.08) / 0.68);
      const areaScore = areaRatio <= 0.55
        ? clamp01(areaRatio / 0.55)
        : clamp01(1 - (areaRatio - 0.55) / 0.30);
      const centerDist = Math.hypot(rect.center.x - srcBgr.cols * 0.5, rect.center.y - srcBgr.rows * 0.5);
      const centerScore = clamp01(1 - centerDist / (imgDiag * 0.55));
      const score = 0.50 * arScore + 0.20 * fillScore + 0.20 * areaScore + 0.10 * centerScore;
      contourCands += 1;

      if (score > bestScore) {
        const box = cv.RotatedRect.points(rect).map((p) => ({ x: p.x, y: p.y }));
        const quad = orientByLongEdge(orderPointsClockwise(box));
        bestScore = score;
        bestQuad = quad;
        bestMeta = { areaRatio, ar, fillRatio };
      }

      c.delete();
    }

    if (bestQuad && isReasonableQuad(bestQuad, srcBgr.cols, srcBgr.rows)) {
      drawQuad(s4Dbg, bestQuad);
      showDebugMat(
        "s4-contour",
        s4Dbg,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\nscore=${bestScore.toFixed(3)}, area=${bestMeta.areaRatio.toFixed(3)}, ar=${bestMeta.ar.toFixed(3)}, fill=${bestMeta.fillRatio.toFixed(3)}\n状态: 轮廓命中`
      );
      showDebugMat(
        "s4-final",
        s4Dbg,
        `最终采用: 轮廓候选\nscore=${bestScore.toFixed(3)}, area=${bestMeta.areaRatio.toFixed(3)}, ar=${bestMeta.ar.toFixed(3)}`
      );
      s4Dbg.delete();
      s4Dbg = null;
      logInfo(
        `方案4命中(轮廓)：score=${bestScore.toFixed(3)}，面积占比=${bestMeta.areaRatio.toFixed(3)}，ar=${bestMeta.ar.toFixed(3)}，fill=${bestMeta.fillRatio.toFixed(3)}。`
      );
      return bestQuad;
    }

    const points = [];
    for (let y = 0; y < morph.rows; y += 2) {
      for (let x = 0; x < morph.cols; x += 2) {
        if (morph.ucharPtr(y, x)[0] > 0) {
          points.push(x, y);
        }
      }
    }
    const pointCount = points.length / 2;
    if (pointCount < 120) {
      showDebugMat(
        "s4-final",
        s4Dbg,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n边缘点数: ${pointCount}\n状态: 候选无效且点数不足`
      );
      setDebugMeta("s4-contour", `轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n状态: 无可用候选`);
      s4Dbg.delete();
      s4Dbg = null;
      logWarn(`方案4失败：轮廓候选无效且边缘点不足（${pointCount}）。`);
      return null;
    }

    const ptsMat = cv.matFromArray(pointCount, 1, cv.CV_32FC2, points);
    let rect;
    try {
      rect = cv.minAreaRect(ptsMat);
    } finally {
      ptsMat.delete();
    }

    const rw = rect.size.width;
    const rh = rect.size.height;
    const rectArea = rw * rh;
    const ar = Math.max(rw, rh) / Math.max(1e-6, Math.min(rw, rh));
    if (rectArea < imgArea * 0.04 || rectArea > imgArea * 0.75) {
      showDebugMat(
        "s4-final",
        s4Dbg,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n点云面积占比: ${(rectArea / imgArea).toFixed(3)}, ar=${ar.toFixed(3)}\n状态: 点云面积异常`
      );
      setDebugMeta("s4-contour", `轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n状态: 轮廓候选未命中`);
      s4Dbg.delete();
      s4Dbg = null;
      logWarn(`方案4失败：矩形面积异常（占比=${(rectArea / imgArea).toFixed(3)}）。`);
      return null;
    }
    if (ar < 1.20 || ar > 2.00) {
      showDebugMat(
        "s4-final",
        s4Dbg,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n点云面积占比: ${(rectArea / imgArea).toFixed(3)}, ar=${ar.toFixed(3)}\n状态: 点云长宽比异常`
      );
      setDebugMeta("s4-contour", `轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n状态: 轮廓候选未命中`);
      s4Dbg.delete();
      s4Dbg = null;
      logWarn(`方案4失败：长宽比异常（ar=${ar.toFixed(3)}）。`);
      return null;
    }

    const box = cv.RotatedRect.points(rect).map((p) => ({ x: p.x, y: p.y }));
    const quad = orientByLongEdge(orderPointsClockwise(box));
    if (!isReasonableQuad(quad, srcBgr.cols, srcBgr.rows)) {
      drawQuad(s4Dbg, quad);
      showDebugMat(
        "s4-final",
        s4Dbg,
        `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n点云面积占比: ${(rectArea / imgArea).toFixed(3)}, ar=${ar.toFixed(3)}\n状态: 几何约束不满足`
      );
      setDebugMeta("s4-contour", `轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n状态: 轮廓候选未命中`);
      s4Dbg.delete();
      s4Dbg = null;
      logWarn("方案4失败：四边形几何约束不满足。");
      return null;
    }

    drawQuad(s4Dbg, quad);
    showDebugMat(
      "s4-final",
      s4Dbg,
      `Canny(原图): ${canny.lowBase}/${canny.highBase}\nCanny(均衡): ${canny.lowEq}/${canny.highEq}\n轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n点云面积占比: ${(rectArea / imgArea).toFixed(3)}, ar=${ar.toFixed(3)}\n状态: 点云兜底命中`
    );
    setDebugMeta(
      "s4-contour",
      `轮廓总数: ${contours.size()}, 有效候选: ${contourCands}\n状态: 轮廓候选未命中，转点云兜底`
    );
    s4Dbg.delete();
    s4Dbg = null;
    logInfo(`方案4命中(点云兜底)：边缘点=${pointCount}，面积占比=${(rectArea / imgArea).toFixed(3)}，ar=${ar.toFixed(3)}。`);
    return quad;
  } catch (err) {
    setDebugMeta("s4-final", `状态: 方案4异常\n${String(err)}`);
    logWarn(`方案4异常：${String(err)}`);
    return null;
  } finally {
    gray.delete();
    blur.delete();
    edges.delete();
    morph.delete();
    kernel.delete();
    contours.delete();
    hierarchy.delete();
    if (s4Dbg) s4Dbg.delete();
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

function normalizeAngle0Pi(theta) {
  let t = theta % Math.PI;
  if (t < 0) t += Math.PI;
  return t;
}

function angleDistance0Pi(a, b) {
  const d = Math.abs(normalizeAngle0Pi(a) - normalizeAngle0Pi(b));
  return Math.min(d, Math.PI - d);
}

function segmentEndsByMidTheta(mx, my, theta, halfLen) {
  const dx = Math.cos(theta) * halfLen;
  const dy = Math.sin(theta) * halfLen;
  return {
    x1: mx - dx,
    y1: my - dy,
    x2: mx + dx,
    y2: my + dy
  };
}

function pickOuterLinePairByTheta(candidates, theta, minSep) {
  if (!candidates || candidates.length < 2) return null;

  const nx = -Math.sin(theta);
  const ny = Math.cos(theta);
  const enriched = candidates.map((c) => ({
    ...c,
    pos: c.mx * nx + c.my * ny
  }));

  const sorted = enriched.sort((a, b) => a.pos - b.pos);
  let best = null;
  let bestScore = -Infinity;
  for (let i = 0; i < sorted.length - 1; i += 1) {
    for (let j = i + 1; j < sorted.length; j += 1) {
      const sep = Math.abs(sorted[j].pos - sorted[i].pos);
      if (sep < minSep) continue;
      const score = sep + 0.08 * (sorted[i].len + sorted[j].len);
      if (score > bestScore) {
        bestScore = score;
        best = [sorted[i], sorted[j]];
      }
    }
  }
  return best;
}

function pickOuterLinePair(candidates, minSep) {
  if (!candidates || candidates.length < 2) return null;
  const sorted = [...candidates].sort((a, b) => a.pos - b.pos);
  let best = null;
  let bestScore = -Infinity;
  for (let i = 0; i < sorted.length - 1; i += 1) {
    for (let j = i + 1; j < sorted.length; j += 1) {
      const sep = Math.abs(sorted[j].pos - sorted[i].pos);
      if (sep < minSep) continue;
      const score = sep + 0.1 * (sorted[i].len + sorted[j].len);
      if (score > bestScore) {
        bestScore = score;
        best = [sorted[i], sorted[j]];
      }
    }
  }
  return best;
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

function warpCard(src, quad) {
  const srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, quad.flatMap((p) => [p.x, p.y]));
  const dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
    0, 0,
    ID_W - 1, 0,
    ID_W - 1, ID_H - 1,
    0, ID_H - 1
  ]);
  const M = cv.getPerspectiveTransform(srcTri, dstTri);
  const dst = new cv.Mat();
  cv.warpPerspective(src, dst, M, new cv.Size(ID_W, ID_H), cv.INTER_LINEAR, cv.BORDER_REPLICATE, new cv.Scalar());
  srcTri.delete();
  dstTri.delete();
  M.delete();
  return dst;
}

function estimateCardSideAndRotation(warped) {
  const m0 = calcOrientationMetrics(warped);
  const rot180 = new cv.Mat();
  cv.rotate(warped, rot180, cv.ROTATE_180);

  let m180;
  try {
    m180 = calcOrientationMetrics(rot180);
  } finally {
    rot180.delete();
  }

  const frontBest = m0.frontScore >= m180.frontScore
    ? { score: m0.frontScore, rotate: 0, metrics: m0 }
    : { score: m180.frontScore, rotate: 180, metrics: m180 };

  const backBest = m0.backScore >= m180.backScore
    ? { score: m0.backScore, rotate: 0, metrics: m0 }
    : { score: m180.backScore, rotate: 180, metrics: m180 };

  const frontEvidence = frontBest.score
    + 0.10 * Math.max(0, frontBest.metrics.blueBias)
    + 0.12 * Math.max(0, frontBest.metrics.portraitBias);
  const backEvidence = backBest.score + 0.25 * backBest.metrics.emblemScore;

  const strongFrontCue = (
    frontBest.metrics.blueBias > 0.08
    || frontBest.metrics.portraitBias > 0.08
    || frontBest.metrics.skinBias > 0.08
  );
  const backGate = (
    backBest.metrics.redRatio > 0.007
    && backBest.metrics.emblemScore > 0.20
    && backBest.metrics.topRedBias > 0.08
  );
  const neededMargin = strongFrontCue ? 0.10 : -0.01;
  const chooseBack = backGate && backEvidence >= frontEvidence + neededMargin;

  if (chooseBack) {
    return {
      rotate: backBest.rotate,
      confidence: Math.abs(backEvidence - frontEvidence),
      debug: {
        frontEvidence,
        backEvidence,
        frontScore: frontBest.score,
        backScore: backBest.score,
        emblemScore: backBest.metrics.emblemScore,
        redRatio: backBest.metrics.redRatio
      },
      side: {
        type: "back",
        label: "国徽面（反面）",
        redRatio: backBest.metrics.redRatio,
        topRedBias: backBest.metrics.topRedBias,
        emblemScore: backBest.metrics.emblemScore
      }
    };
  }

  return {
    rotate: frontBest.rotate,
    confidence: Math.abs(frontEvidence - backEvidence),
    debug: {
      frontEvidence,
      backEvidence,
      frontScore: frontBest.score,
      backScore: backBest.score,
      blueBias: frontBest.metrics.blueBias,
      portraitBias: frontBest.metrics.portraitBias
    },
    side: {
      type: "front",
      label: "人像面（正面）",
      redRatio: frontBest.metrics.redRatio,
      skinBias: frontBest.metrics.skinBias,
      blueBias: frontBest.metrics.blueBias,
      portraitBias: frontBest.metrics.portraitBias
    }
  };
}

function calcOrientationMetrics(card) {
  const rgb = new cv.Mat();
  if (card.channels() === 4) {
    cv.cvtColor(card, rgb, cv.COLOR_RGBA2RGB);
  } else if (card.channels() === 3) {
    card.copyTo(rgb);
  } else {
    cv.cvtColor(card, rgb, cv.COLOR_GRAY2RGB);
  }

  const small = new cv.Mat();
  const gray = new cv.Mat();
  const hsv = new cv.Mat();
  const ycrcb = new cv.Mat();
  let redMask = null;
  let contours = null;
  let hierarchy = null;

  try {
    const longSide = Math.max(rgb.cols, rgb.rows);
    const scale = longSide > ORIENT_EVAL_MAX_SIDE ? ORIENT_EVAL_MAX_SIDE / longSide : 1;
    if (scale < 1) {
      cv.resize(
        rgb,
        small,
        new cv.Size(Math.round(rgb.cols * scale), Math.round(rgb.rows * scale)),
        0,
        0,
        cv.INTER_AREA
      );
    } else {
      rgb.copyTo(small);
    }

    cv.cvtColor(small, gray, cv.COLOR_RGB2GRAY);
    cv.cvtColor(small, hsv, cv.COLOR_RGB2HSV);
    cv.cvtColor(small, ycrcb, cv.COLOR_RGB2YCrCb);
    redMask = cv.Mat.zeros(hsv.rows, hsv.cols, cv.CV_8UC1);

    const halfX = Math.floor(gray.cols / 2);
    const topBandStart = Math.floor(gray.rows * 0.12);
    const topBandEnd = Math.floor(gray.rows * 0.36);
    const bottomBandStart = Math.floor(gray.rows * 0.64);
    const bottomBandEnd = Math.floor(gray.rows * 0.9);
    const portraitY0 = Math.floor(gray.rows * 0.20);
    const portraitY1 = Math.floor(gray.rows * 0.86);
    const leftX0 = Math.floor(gray.cols * 0.08);
    const leftX1 = Math.floor(gray.cols * 0.44);
    const rightX0 = Math.floor(gray.cols * 0.56);
    const rightX1 = Math.floor(gray.cols * 0.92);

    let sampleCount = 0;
    let redCount = 0;
    let topRed = 0;
    let bottomRed = 0;
    let topCenterRed = 0;
    let leftBlue = 0;
    let rightBlue = 0;
    let leftDark = 0;
    let rightDark = 0;
    let leftSkin = 0;
    let rightSkin = 0;
    let leftTexture = 0;
    let rightTexture = 0;
    let topBandDark = 0;
    let bottomBandDark = 0;
    let leftPN = 0;
    let leftPMean = 0;
    let leftPM2 = 0;
    let rightPN = 0;
    let rightPMean = 0;
    let rightPM2 = 0;

    const step = ORIENT_SAMPLE_STEP;
    for (let y = 1; y < gray.rows - 1; y += step) {
      for (let x = 1; x < gray.cols - 1; x += step) {
        sampleCount += 1;

        const g = gray.ucharPtr(y, x)[0];
        if (g < 120) {
          if (x < halfX) leftDark += 1;
          else rightDark += 1;

          if (x > gray.cols * 0.12 && x < gray.cols * 0.88) {
            if (y >= topBandStart && y <= topBandEnd) topBandDark += 1;
            else if (y >= bottomBandStart && y <= bottomBandEnd) bottomBandDark += 1;
          }
        }

        const yc = ycrcb.ucharPtr(y, x);
        const yy = yc[0];
        const cr = yc[1];
        const cb = yc[2];
        if (yy > 70 && cr >= 133 && cr <= 173 && cb >= 77 && cb <= 127) {
          if (x < halfX) leftSkin += 1;
          else rightSkin += 1;
        }

        const hv = hsv.ucharPtr(y, x);
        const h = hv[0];
        const s = hv[1];
        const v = hv[2];
        const isBlue = h >= 85 && h <= 140 && s >= 45 && v >= 45;
        if (isBlue) {
          if (x < halfX) leftBlue += 1;
          else rightBlue += 1;
        }

        const isRed = (h <= 10 || h >= 170) && s >= 115 && v >= 65;
        if (isRed) {
          redCount += 1;
          redMask.ucharPtr(y, x)[0] = 255;
          if (y < gray.rows * 0.5) {
            topRed += 1;
            if (x > gray.cols * 0.15 && x < gray.cols * 0.8) topCenterRed += 1;
          } else {
            bottomRed += 1;
          }
        }

        const gx = Math.abs(gray.ucharPtr(y, x + 1)[0] - gray.ucharPtr(y, x - 1)[0]);
        const gy = Math.abs(gray.ucharPtr(y + 1, x)[0] - gray.ucharPtr(y - 1, x)[0]);
        const grad = gx + gy;
        if (x < halfX) leftTexture += grad;
        else rightTexture += grad;

        if (y >= portraitY0 && y <= portraitY1) {
          if (x >= leftX0 && x <= leftX1) {
            leftPN += 1;
            const dl = g - leftPMean;
            leftPMean += dl / leftPN;
            leftPM2 += dl * (g - leftPMean);
          } else if (x >= rightX0 && x <= rightX1) {
            rightPN += 1;
            const dr = g - rightPMean;
            rightPMean += dr / rightPN;
            rightPM2 += dr * (g - rightPMean);
          }
        }
      }
    }

    const redRatio = redCount / Math.max(1, sampleCount);
    const blueBias = signedBalance(leftBlue, rightBlue);
    const darkBias = signedBalance(rightDark, leftDark);
    const skinBias = signedBalance(rightSkin, leftSkin);
    const textureBias = signedBalance(rightTexture, leftTexture);
    const bottomTextBias = signedBalance(bottomBandDark, topBandDark);
    const topRedBias = signedBalance(topRed, bottomRed);
    const topCenterShare = topRed > 0 ? topCenterRed / topRed : 0;
    const leftPortraitVar = leftPN > 1 ? leftPM2 / (leftPN - 1) : 0;
    const rightPortraitVar = rightPN > 1 ? rightPM2 / (rightPN - 1) : 0;
    const portraitBias = signedBalance(rightPortraitVar, leftPortraitVar);
    const redStrength = clamp01((redRatio - 0.006) / 0.03);
    const redPenaltyForFront = clamp01((redRatio - 0.012) / 0.02);

    let emblemScore = 0;
    if (redCount > 8) {
      contours = new cv.MatVector();
      hierarchy = new cv.Mat();
      cv.findContours(redMask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      const imgArea = Math.max(1, gray.cols * gray.rows);
      for (let i = 0; i < contours.size(); i += 1) {
        const c = contours.get(i);
        const area = cv.contourArea(c);
        if (area < 8) {
          c.delete();
          continue;
        }

        const m = cv.moments(c, false);
        let cx = 0.5;
        let cy = 0.5;
        if (Math.abs(m.m00) > 1e-6) {
          cx = m.m10 / m.m00 / gray.cols;
          cy = m.m01 / m.m00 / gray.rows;
        }
        const rect = cv.boundingRect(c);
        const rectArea = Math.max(1, rect.width * rect.height);
        const fillRatio = area / rectArea;
        const aspect = rect.width / Math.max(1, rect.height);
        const perimeter = cv.arcLength(c, true);
        const circularity = perimeter > 1e-3 ? (4 * Math.PI * area) / (perimeter * perimeter) : 0;
        const areaNorm = area / imgArea;

        const posX = clamp01(1 - Math.abs(cx - 0.5) / 0.18);
        const posY = clamp01((0.54 - cy) / 0.34);
        const positionScore = posX * posY;
        const shapeScore = (
          clamp01(1 - Math.abs(aspect - 1) / 0.55)
          * clamp01((fillRatio - 0.25) / 0.55)
          * clamp01((circularity - 0.35) / 0.45)
        );
        const sizeScore = clamp01(1 - Math.abs(areaNorm - 0.013) / 0.018);
        const candidate = redStrength * (
          0.40 * positionScore
          + 0.33 * shapeScore
          + 0.27 * sizeScore
        );
        if (candidate > emblemScore) emblemScore = candidate;
        c.delete();
      }
    }

    const frontScore = (
      0.34 * skinBias
      + 0.22 * portraitBias
      + 0.20 * blueBias
      + 0.14 * textureBias
      + 0.12 * bottomTextBias
      + 0.05 * darkBias
      - 0.32 * redPenaltyForFront
      - 0.20 * emblemScore
    );

    const backScore = (
      0.22 * topRedBias
      + 0.08 * (topCenterShare * 2 - 1)
      + 0.16 * bottomTextBias
      + 0.08 * redStrength
      + 0.52 * emblemScore
      - 0.20 * Math.max(0, skinBias)
      - 0.15 * Math.max(0, blueBias)
    );

    return {
      frontScore,
      backScore,
      redRatio,
      skinBias,
      topRedBias,
      blueBias,
      portraitBias,
      emblemScore
    };
  } finally {
    rgb.delete();
    small.delete();
    gray.delete();
    hsv.delete();
    ycrcb.delete();
    if (redMask) redMask.delete();
    if (contours) contours.delete();
    if (hierarchy) hierarchy.delete();
  }
}

function applyRotation(src, deg) {
  if (deg === 0) return src.clone();
  const dst = new cv.Mat();
  if (deg === 180) {
    cv.rotate(src, dst, cv.ROTATE_180);
    return dst;
  }
  if (deg === 90) {
    cv.rotate(src, dst, cv.ROTATE_90_CLOCKWISE);
    return dst;
  }
  if (deg === 270) {
    cv.rotate(src, dst, cv.ROTATE_90_COUNTERCLOCKWISE);
    return dst;
  }
  return src.clone();
}

function drawQuad(mat, quad) {
  const pts = quad.map((p) => new cv.Point(Math.round(p.x), Math.round(p.y)));
  for (let i = 0; i < 4; i += 1) {
    cv.line(mat, pts[i], pts[(i + 1) % 4], new cv.Scalar(20, 220, 20, 255), 4, cv.LINE_AA);
    cv.circle(mat, pts[i], 6, new cv.Scalar(255, 80, 20, 255), -1, cv.LINE_AA);
  }
}

function drawContourPolyline(mat, contour, color, thickness = 1) {
  if (!contour || contour.rows < 2) return;
  for (let i = 0; i < contour.rows; i += 1) {
    const p1 = contour.intPtr(i, 0);
    const p2 = contour.intPtr((i + 1) % contour.rows, 0);
    cv.line(
      mat,
      new cv.Point(p1[0], p1[1]),
      new cv.Point(p2[0], p2[1]),
      color,
      thickness,
      cv.LINE_AA
    );
  }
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
  const bandY = Math.max(6, hy * 0.20);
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

  // 如果距离分组点数不足，回退到旧的band分组补点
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

function orderPointsClockwise(points) {
  const pts = points.map((p) => ({ x: p.x, y: p.y }));
  const c = pts.reduce((acc, p) => ({ x: acc.x + p.x, y: acc.y + p.y }), { x: 0, y: 0 });
  c.x /= pts.length;
  c.y /= pts.length;

  pts.sort((a, b) => Math.atan2(a.y - c.y, a.x - c.x) - Math.atan2(b.y - c.y, b.x - c.x));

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
  const cands = [
    quad,
    [quad[1], quad[2], quad[3], quad[0]],
    [quad[2], quad[3], quad[0], quad[1]],
    [quad[3], quad[0], quad[1], quad[2]]
  ];

  let best = cands[0];
  let bestScore = -Infinity;

  for (const q of cands) {
    const w = (dist(q[0], q[1]) + dist(q[2], q[3])) / 2;
    const h = (dist(q[1], q[2]) + dist(q[3], q[0])) / 2;
    const ratio = w / Math.max(h, 1e-6);
    const score = 1 - Math.abs(ratio - ID_AR) / ID_AR;
    if (score > bestScore) {
      best = q;
      bestScore = score;
    }
  }

  return best;
}

function dist(p1, p2) {
  return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}

function matToPoints(mat) {
  const out = [];
  for (let i = 0; i < mat.rows; i += 1) {
    const x = mat.intPtr(i, 0)[0];
    const y = mat.intPtr(i, 0)[1];
    out.push({ x, y });
  }
  return out;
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

function computeDualCannyFromBlur(blurGray, edgesOut, cfg = {}) {
  const minLow = cfg.minLow ?? 12;
  const baseLowFactor = cfg.baseLowFactor ?? 0.66;
  const baseHighFactor = cfg.baseHighFactor ?? 1.33;
  const eqLowFactor = cfg.eqLowFactor ?? 0.50;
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

function smooth1d(arr, k = 61) {
  const kernel = Math.max(3, k | 1);
  const radius = Math.floor(kernel / 2);
  const out = new Float32Array(arr.length);

  for (let i = 0; i < arr.length; i += 1) {
    let sum = 0;
    let cnt = 0;
    for (let j = i - radius; j <= i + radius; j += 1) {
      if (j >= 0 && j < arr.length) {
        sum += arr[j];
        cnt += 1;
      }
    }
    out[i] = sum / Math.max(1, cnt);
  }

  return out;
}

function outermostIndices(hist, minSepRatio = 0.4) {
  let maxV = 0;
  for (let i = 0; i < hist.length; i += 1) maxV = Math.max(maxV, hist[i]);
  if (maxV <= 0) return null;

  const minSep = Math.floor(hist.length * minSepRatio);
  const alphas = [0.5, 0.4, 0.3, 0.2];

  for (const alpha of alphas) {
    let left = -1;
    let right = -1;
    const t = maxV * alpha;

    for (let i = 0; i < hist.length; i += 1) {
      if (hist[i] >= t) {
        left = i;
        break;
      }
    }
    for (let i = hist.length - 1; i >= 0; i -= 1) {
      if (hist[i] >= t) {
        right = i;
        break;
      }
    }

    if (left >= 0 && right >= 0 && right - left >= minSep) {
      return [left, right];
    }
  }

  return null;
}

function formatOrientationDebug(debug) {
  if (!debug) return "n/a";
  const keys = Object.keys(debug);
  const parts = [];
  for (const k of keys) {
    const v = debug[k];
    if (typeof v === "number" && Number.isFinite(v)) {
      parts.push(`${k}:${v.toFixed(3)}`);
    }
  }
  return parts.join(" | ");
}

function escapeHtml(s) {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function signedBalance(pos, neg) {
  return (pos - neg) / Math.max(1, pos + neg);
}

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function applyRoundedCardMask(canvas, radius) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const r = Math.max(0, Math.min(radius, Math.floor(Math.min(w, h) / 2)));

  const img = ctx.getImageData(0, 0, w, h);
  ctx.clearRect(0, 0, w, h);
  ctx.save();
  ctx.beginPath();
  roundedRectPath(ctx, 0, 0, w, h, r);
  ctx.clip();
  ctx.putImageData(img, 0, 0);
  ctx.restore();
}

function roundedRectPath(ctx, x, y, w, h, r) {
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.arcTo(x + w, y, x + w, y + r, r);
  ctx.lineTo(x + w, y + h - r);
  ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
  ctx.lineTo(x + r, y + h);
  ctx.arcTo(x, y + h, x, y + h - r, r);
  ctx.lineTo(x, y + r);
  ctx.arcTo(x, y, x + r, y, r);
  ctx.closePath();
}
