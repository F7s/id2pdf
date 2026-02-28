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
const inputCanvas = document.getElementById("inputCanvas");
const outputCanvas = document.getElementById("outputCanvas");

window.addEventListener("opencv-ready", () => {
  state.ready = true;
  status("OpenCV.js 已加载，可开始处理图片。");
});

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
}

async function loadImage(src, name) {
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      state.imageEl = img;
      state.imageName = name;
      drawToCanvas(inputCanvas, img);
      clearCanvas(outputCanvas);
      resultEl.textContent = "图片已加载，点击“开始识别”。";
      runBtn.disabled = !state.ready;
      status(`已加载：${name}`);
    };
    img.onerror = () => {
      status(`加载失败：${name}`);
    };
    img.src = src;
  } catch (err) {
    status(`加载异常：${String(err)}`);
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

function processCurrentImage() {
  status("处理中：检测身份证区域...");
  const t0 = performance.now();

  const src = cv.imread(state.imageEl);
  const draw = src.clone();

  try {
    const quad = detectIdQuad(src);
    if (!quad) {
      resultEl.textContent = "未检测到身份证四边形，请更换图片或增强光照。";
      status("处理完成：未检测到身份证区域。");
      src.delete();
      draw.delete();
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

    warped.delete();
    corrected.delete();
  } catch (err) {
    resultEl.textContent = `处理失败：${String(err)}`;
    status("处理失败，请检查控制台。");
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

  let quad = approxCardByContours(proc);
  if (!quad) {
    quad = cardByEdgeProjectionAndFitLine(proc);
  }
  if (scaled) scaled.delete();
  if (!quad) return null;

  if (scale < 1) {
    quad = quad.map((p) => ({ x: p.x / scale, y: p.y / scale }));
  }

  quad = refineQuadByWarpEdge(srcBgr, quad) || quad;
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
    cv.cvtColor(warped, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0, 0, cv.BORDER_DEFAULT);
    cv.Canny(blur, edge, 50, 150, 3, true);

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
    if (!leftLine || !rightLine || !topLine || !bottomLine) return null;

    const tl = intersectLines(leftLine, topLine);
    const tr = intersectLines(rightLine, topLine);
    const br = intersectLines(rightLine, bottomLine);
    const bl = intersectLines(leftLine, bottomLine);
    if (!tl || !tr || !br || !bl) return null;

    const refinedWarp = [tl, tr, br, bl];
    return mapPointsByH(refinedWarp, Hinv);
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

    const med = medianGray(blur);
    const low = Math.max(20, Math.floor(0.66 * med));
    const high = Math.min(255, Math.floor(1.33 * med));
    cv.Canny(blur, edges, low, high, 3, true);

    cv.morphologyEx(edges, morph, cv.MORPH_CLOSE, kernel, new cv.Point(-1, -1), 2);
    cv.dilate(morph, morph, kernel, new cv.Point(-1, -1), 1);

    cv.findContours(morph, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    if (contours.size() === 0) return null;

    const imgArea = srcBgr.rows * srcBgr.cols;
    let best = null;
    let bestScore = -Infinity;

    for (let i = 0; i < contours.size(); i += 1) {
      const c = contours.get(i);
      const area = cv.contourArea(c);
      if (area < imgArea * 0.04) {
        c.delete();
        continue;
      }

      const peri = cv.arcLength(c, true);
      const approx = new cv.Mat();
      cv.approxPolyDP(c, approx, 0.02 * peri, true);

      const rect = cv.minAreaRect(c);
      const box = cv.RotatedRect.points(rect);
      const rw = rect.size.width;
      const rh = rect.size.height;
      const ar = Math.max(rw, rh) / Math.max(1e-6, Math.min(rw, rh));
      const arScore = 1 - Math.abs(ar - ID_AR) / ID_AR;
      let score = area / imgArea + 0.8 * arScore;

      let quad;
      if (approx.rows === 4 && cv.isContourConvex(approx)) {
        quad = matToPoints(approx);
        score += 0.3;
      } else {
        quad = box.map((p) => ({ x: p.x, y: p.y }));
      }

      if (score > bestScore) {
        bestScore = score;
        best = quad;
      }

      approx.delete();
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
    cv.threshold(mag, mask, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);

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
    if (!xPair || !yPair) return null;

    const [leftX, rightX] = xPair;
    const [topY, bottomY] = yPair;
    const xWin = 12;
    const yWin = 12;

    const leftPts = vPts.filter((p) => Math.abs(p.x - leftX) <= xWin);
    const rightPts = vPts.filter((p) => Math.abs(p.x - rightX) <= xWin);
    const topPts = hPts.filter((p) => Math.abs(p.y - topY) <= yWin);
    const bottomPts = hPts.filter((p) => Math.abs(p.y - bottomY) <= yWin);

    const leftLine = fitLineAxByC(leftPts);
    const rightLine = fitLineAxByC(rightPts);
    const topLine = fitLineAxByC(topPts);
    const bottomLine = fitLineAxByC(bottomPts);
    if (!leftLine || !rightLine || !topLine || !bottomLine) return null;

    const tl = intersectLines(leftLine, topLine);
    const tr = intersectLines(rightLine, topLine);
    const br = intersectLines(rightLine, bottomLine);
    const bl = intersectLines(leftLine, bottomLine);
    if (!tl || !tr || !br || !bl) return null;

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
