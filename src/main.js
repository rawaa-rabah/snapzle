import {
  HandLandmarker,
  FilesetResolver,
} from "@mediapipe/tasks-vision";

const statusEl = document.getElementById("status");
const video = document.getElementById("webcam");
const canvas = document.getElementById("output");
const ctx = canvas.getContext("2d");

let handLandmarker;
let running = false;

const GRID_SIZE = 3; // 3x3 = 9 pieces
const PINCH_RATIO = 0.42; // lower = stricter pinch (relative to hand size)
const OTHER_FINGER_MIN_RATIO = 0.6; // middle fingertip must stay at least this far from the thumb to count as a clean pinch
const BOTH_PINCH_HOLD_MS = 250; // both hands must stay pinched this long before the countdown starts
const COUNTDOWN_SECONDS = 3;
const SNAP_DISTANCE_RATIO = 0.8; // higher = easier snapping
const HOLD_BEFORE_FADE_MS = 500; // brief pause showing the finished puzzle before it fades
const FADE_DURATION_MS = 1300; // how long the full image + grid takes to fade out
const DRAG_SMOOTHING = 0.35; // 0 = very smooth/slow, 1 = no smoothing
const PICKUP_PADDING_RATIO = 0.25; // extra margin around each tile to make grabbing easier

// appState: "tracking" | "countdown" | "puzzle" | "complete"
let appState = "tracking";
let countdownStartTime = null;
let capturedCanvas = null; // صورة الالتقاط (offscreen)
let puzzle = null; // { boardBox, tileSize, tiles: [...] }
let completeStartTime = null;
let bothPinchStartTime = null; // متى بلش القرص المزدوج (عشان الـ debounce)

// تتبع حالة القرص لكل يد (عشان نعرف لحظة البدء واللحظة يلي بترخي فيها)
const prevPinchByHand = {}; // { Left: bool, Right: bool }
const dragByHand = {}; // { Left: tileIndex, Right: tileIndex }

async function createHandLandmarker() {
  statusEl.textContent = "Loading hand-tracking model…";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
  });

  statusEl.textContent = "Model ready ✅";
}

async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: false,
    });
    video.srcObject = stream;

    video.addEventListener("loadedmetadata", () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      running = true;
      predictLoop();
    });
  } catch (err) {
    statusEl.textContent = "Couldn't access camera: " + err.message;
    console.error(err);
  }
}

// -------------------- أدوات مساعدة --------------------

function computeBoardBox() {
  const size = Math.min(canvas.width, canvas.height) * 0.7;
  const x = (canvas.width - size) / 2;
  const y = (canvas.height - size) / 2;
  return { x, y, size };
}

// حجم مرجعي لليد (المسافة بين الرسغ وقاعدة الوسطى) - بيتغيّر حسب بعد إيدك عن الكاميرا
function handScale(landmarks) {
  const wrist = landmarks[0];
  const middleMcp = landmarks[9];
  const dx = wrist.x - middleMcp.x;
  const dy = wrist.y - middleMcp.y;
  return Math.sqrt(dx * dx + dy * dy) || 0.0001;
}

function normalizedDistance(landmarks, indexA, indexB) {
  const a = landmarks[indexA];
  const b = landmarks[indexB];
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy) / handScale(landmarks);
}

function pinchRatio(landmarks) {
  return normalizedDistance(landmarks, 4, 8); // thumb tip <-> index tip
}

// قرص "نظيف" = الإبهام والسبابة قريبين من بعض، بس الوسطى واضح إنها بعيدة عن
// الإبهام. هيك منفرّق بين قرص حقيقي وأي إشارة تانية (لايك، قبضة...) وين كل
// الأصابع قريبة من بعض.
function isPinching(landmarks) {
  const pinchDist = pinchRatio(landmarks);
  const middleDist = normalizedDistance(landmarks, 4, 12); // thumb tip <-> middle tip
  return pinchDist < PINCH_RATIO && middleDist > OTHER_FINGER_MIN_RATIO;
}

function pinchMidpointPx(landmarks) {
  const thumbTip = landmarks[4];
  const indexTip = landmarks[8];
  return {
    x: ((thumbTip.x + indexTip.x) / 2) * canvas.width,
    y: ((thumbTip.y + indexTip.y) / 2) * canvas.height,
  };
}

function drawHand(landmarks) {
  ctx.fillStyle = "#00ff88";
  ctx.strokeStyle = "#00ff88";
  ctx.lineWidth = 2;

  for (const point of landmarks) {
    const x = point.x * canvas.width;
    const y = point.y * canvas.height;
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
    [5, 9], [9, 13], [13, 17],
  ];

  for (const [a, b] of connections) {
    const pa = landmarks[a];
    const pb = landmarks[b];
    ctx.beginPath();
    ctx.moveTo(pa.x * canvas.width, pa.y * canvas.height);
    ctx.lineTo(pb.x * canvas.width, pb.y * canvas.height);
    ctx.stroke();
  }
}

// -------------------- مرحلة العد التنازلي --------------------

function drawCountdownOverlay(boardBox) {
  ctx.strokeStyle = "#ffd23f";
  ctx.lineWidth = 3;
  ctx.strokeRect(boardBox.x, boardBox.y, boardBox.size, boardBox.size);

  const elapsed = (performance.now() - countdownStartTime) / 1000;
  const secondsLeft = COUNTDOWN_SECONDS - Math.floor(elapsed);

  if (secondsLeft > 0) {
    ctx.fillStyle = "#ffd23f";
    ctx.font = "bold 90px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      secondsLeft,
      boardBox.x + boardBox.size / 2,
      boardBox.y + boardBox.size / 2
    );
    statusEl.textContent = `Get ready… ${secondsLeft}`;
  } else {
    capturePuzzleFrame(boardBox);
  }
}

function capturePuzzleFrame(boardBox) {
  capturedCanvas = document.createElement("canvas");
  capturedCanvas.width = boardBox.size;
  capturedCanvas.height = boardBox.size;
  const cctx = capturedCanvas.getContext("2d");
  cctx.drawImage(
    video,
    boardBox.x,
    boardBox.y,
    boardBox.size,
    boardBox.size,
    0,
    0,
    boardBox.size,
    boardBox.size
  );

  createPuzzle(boardBox);
  appState = "puzzle";
}

// -------------------- مرحلة البازل --------------------

function createPuzzle(boardBox) {
  const tileSize = boardBox.size / GRID_SIZE;
  const tiles = [];

  for (let row = 0; row < GRID_SIZE; row++) {
    for (let col = 0; col < GRID_SIZE; col++) {
      tiles.push({
        correctRow: row,
        correctCol: col,
        currentRow: row,
        currentCol: col,
        dragging: false,
        placed: false,
      });
    }
  }

  // خلط عشوائي لمواقع القطع (Fisher-Yates) على مستوى currentRow/currentCol
  let positions = tiles.map((t) => ({ row: t.currentRow, col: t.currentCol }));
  do {
    for (let i = positions.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [positions[i], positions[j]] = [positions[j], positions[i]];
    }
  } while (positions.every((p, i) => p.row === tiles[i].correctRow && p.col === tiles[i].correctCol));

  tiles.forEach((t, i) => {
    t.currentRow = positions[i].row;
    t.currentCol = positions[i].col;
    t.placed = t.currentRow === t.correctRow && t.currentCol === t.correctCol;
  });

  puzzle = { boardBox, tileSize, tiles };
}

function tileScreenRect(tile) {
  const { boardBox, tileSize } = puzzle;
  return {
    x: boardBox.x + tile.currentCol * tileSize,
    y: boardBox.y + tile.currentRow * tileSize,
    size: tileSize,
  };
}

function findTileAtPoint(px, py) {
  let bestIndex = -1;
  let bestDist = Infinity;

  for (let i = 0; i < puzzle.tiles.length; i++) {
    const tile = puzzle.tiles[i];
    if (tile.placed || tile.dragging) continue;
    const rect = tileScreenRect(tile);
    const pad = rect.size * PICKUP_PADDING_RATIO;
    if (
      px >= rect.x - pad &&
      px <= rect.x + rect.size + pad &&
      py >= rect.y - pad &&
      py <= rect.y + rect.size + pad
    ) {
      // إذا في أكثر من قطعة بمنطقة الالتقاط، اختار الأقرب لمركز الإصبع
      const cx = rect.x + rect.size / 2;
      const cy = rect.y + rect.size / 2;
      const dist = Math.hypot(px - cx, py - cy);
      if (dist < bestDist) {
        bestDist = dist;
        bestIndex = i;
      }
    }
  }
  return bestIndex;
}

function drawPuzzle() {
  const { boardBox, tileSize, tiles } = puzzle;
  const inset = 2; // فراغ بسيط بين القطع

  // القطع الثابتة (مش عم تنسحب حالياً)
  tiles.forEach((tile, i) => {
    if (tile.dragging) return;
    const rect = tileScreenRect(tile);
    ctx.drawImage(
      capturedCanvas,
      tile.correctCol * tileSize,
      tile.correctRow * tileSize,
      tileSize,
      tileSize,
      rect.x + inset / 2,
      rect.y + inset / 2,
      tileSize - inset,
      tileSize - inset
    );
    ctx.strokeStyle = tile.placed ? "#00ff88" : "#666";
    ctx.lineWidth = tile.placed ? 2 : 1;
    ctx.strokeRect(rect.x + inset / 2, rect.y + inset / 2, tileSize - inset, tileSize - inset);
  });

  // خطوط الشبكة
  ctx.strokeStyle = "#ffd23f";
  ctx.lineWidth = 2;
  ctx.strokeRect(boardBox.x, boardBox.y, boardBox.size, boardBox.size);
  for (let i = 1; i < GRID_SIZE; i++) {
    ctx.beginPath();
    ctx.moveTo(boardBox.x + i * tileSize, boardBox.y);
    ctx.lineTo(boardBox.x + i * tileSize, boardBox.y + boardBox.size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(boardBox.x, boardBox.y + i * tileSize);
    ctx.lineTo(boardBox.x + boardBox.size, boardBox.y + i * tileSize);
    ctx.stroke();
  }

  // القطعة يلي عم تنسحب حالياً (نرسمها فوق الكل)
  tiles.forEach((tile) => {
    if (!tile.dragging) return;
    const size = tileSize;
    const cx = tile.dragCenter.x;
    const cy = tile.dragCenter.y;
    ctx.save();
    ctx.shadowColor = "#ffd23f";
    ctx.shadowBlur = 15;
    ctx.drawImage(
      capturedCanvas,
      tile.correctCol * tileSize,
      tile.correctRow * tileSize,
      tileSize,
      tileSize,
      cx - size / 2,
      cy - size / 2,
      size,
      size
    );
    ctx.strokeStyle = "#ffd23f";
    ctx.lineWidth = 3;
    ctx.strokeRect(cx - size / 2, cy - size / 2, size, size);
    ctx.restore();
  });

  const placedCount = tiles.filter((t) => t.placed).length;
  statusEl.textContent = `${placedCount} / ${tiles.length} pieces placed`;

  if (placedCount === tiles.length) {
    appState = "complete";
    completeStartTime = performance.now();
  }
}

// دوال عامة لمسك/سحب/إفلات قطعة - بتنستخدم من نظام اليد (pinch) ومن الماوس بنفس الوقت
function pickupTile(label, point) {
  const tileIndex = findTileAtPoint(point.x, point.y);
  if (tileIndex !== -1) {
    const tile = puzzle.tiles[tileIndex];
    tile.dragging = true;
    tile.dragCenter = point;
    tile.originRow = tile.currentRow;
    tile.originCol = tile.currentCol;
    dragByHand[label] = tileIndex;
  }
}

function dragTileTo(label, point) {
  const idx = dragByHand[label];
  if (idx === undefined) return;
  const tile = puzzle.tiles[idx];
  if (!tile) return;
  if (!tile.dragCenter) {
    tile.dragCenter = point;
  } else {
    tile.dragCenter = {
      x: tile.dragCenter.x + (point.x - tile.dragCenter.x) * DRAG_SMOOTHING,
      y: tile.dragCenter.y + (point.y - tile.dragCenter.y) * DRAG_SMOOTHING,
    };
  }
}

function releaseTile(label, point) {
  const idx = dragByHand[label];
  if (idx === undefined) return;
  const tile = puzzle.tiles[idx];
  if (tile) dropTile(tile, point);
  delete dragByHand[label];
}

function handlePuzzleDrag(handLabel, hand, pinching) {
  const wasPinching = prevPinchByHand[handLabel] || false;
  const midpoint = pinchMidpointPx(hand);

  if (pinching && !wasPinching) pickupTile(handLabel, midpoint);
  if (pinching) dragTileTo(handLabel, midpoint);
  if (!pinching && wasPinching) releaseTile(handLabel, midpoint);

  prevPinchByHand[handLabel] = pinching;
}

function dropTile(tile, dropPoint) {
  const { boardBox, tileSize } = puzzle;
  tile.dragging = false;

  let col = Math.floor((dropPoint.x - boardBox.x) / tileSize);
  let row = Math.floor((dropPoint.y - boardBox.y) / tileSize);
  col = Math.max(0, Math.min(GRID_SIZE - 1, col));
  row = Math.max(0, Math.min(GRID_SIZE - 1, row));

  const cellCenterX = boardBox.x + col * tileSize + tileSize / 2;
  const cellCenterY = boardBox.y + row * tileSize + tileSize / 2;
  const dist = Math.hypot(dropPoint.x - cellCenterX, dropPoint.y - cellCenterY);
  const snapThreshold = tileSize * SNAP_DISTANCE_RATIO;

  if (dist > snapThreshold) {
    // بعيد كتير عن أي خانة معقولة -> رجّعها لمكانها الأصلي
    tile.currentRow = tile.originRow;
    tile.currentCol = tile.originCol;
    return;
  }

  // إذا في قطعة تانية بنفس الخانة، بادلها لمكان القطعة المسحوبة
  const occupying = puzzle.tiles.find(
    (t) => t !== tile && !t.dragging && t.currentRow === row && t.currentCol === col
  );
  if (occupying) {
    occupying.currentRow = tile.originRow;
    occupying.currentCol = tile.originCol;
    occupying.placed =
      occupying.currentRow === occupying.correctRow &&
      occupying.currentCol === occupying.correctCol;
  }

  tile.currentRow = row;
  tile.currentCol = col;
  tile.placed = tile.currentRow === tile.correctRow && tile.currentCol === tile.correctCol;
}

// -------------------- مرحلة الاكتمال --------------------

function drawCompleteOverlay() {
  const { boardBox, tileSize } = puzzle;
  const elapsed = performance.now() - completeStartTime;

  const drawFrame = () => {
    ctx.drawImage(capturedCanvas, boardBox.x, boardBox.y, boardBox.size, boardBox.size);
    ctx.strokeStyle = "#ffd23f";
    ctx.lineWidth = 2;
    ctx.strokeRect(boardBox.x, boardBox.y, boardBox.size, boardBox.size);
    for (let i = 1; i < GRID_SIZE; i++) {
      ctx.beginPath();
      ctx.moveTo(boardBox.x + i * tileSize, boardBox.y);
      ctx.lineTo(boardBox.x + i * tileSize, boardBox.y + boardBox.size);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(boardBox.x, boardBox.y + i * tileSize);
      ctx.lineTo(boardBox.x + boardBox.size, boardBox.y + i * tileSize);
      ctx.stroke();
    }
  };

  if (elapsed < HOLD_BEFORE_FADE_MS) {
    // لحظة توقف قصيرة تعرض البازل كامل قبل ما يبلش يتلاشى
    drawFrame();
    statusEl.textContent = "✨ Puzzle complete!";
    return;
  }

  const fadeElapsed = elapsed - HOLD_BEFORE_FADE_MS;
  const progress = Math.min(1, fadeElapsed / FADE_DURATION_MS);
  const alpha = 1 - progress;

  ctx.save();
  ctx.globalAlpha = alpha;
  drawFrame();
  ctx.restore();

  statusEl.textContent = "✨ Puzzle complete!";

  if (progress >= 1) {
    resetToTracking();
  }
}

function resetToTracking() {
  appState = "tracking";
  countdownStartTime = null;
  capturedCanvas = null;
  puzzle = null;
  completeStartTime = null;
  bothPinchStartTime = null;
  for (const key in dragByHand) delete dragByHand[key];
  for (const key in prevPinchByHand) delete prevPinchByHand[key];
}

// -------------------- الحلقة الرئيسية --------------------

let lastTime = -1;

function predictLoop() {
  if (!running || !handLandmarker) {
    requestAnimationFrame(predictLoop);
    return;
  }

  const nowMs = performance.now();
  if (video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    const result = handLandmarker.detectForVideo(video, nowMs);

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const hands = result.landmarks || [];
    const handednesses = result.handednesses || [];

    // ارسم كل الأيادي دايماً (إلا بمرحلة الاكتمال، ما في داعي)
    if (appState !== "complete") {
      hands.forEach((hand) => drawHand(hand));
    }

    if (appState === "tracking") {
      const pinchFlags = hands.map((h) => isPinching(h));
      const bothPinching = hands.length === 2 && pinchFlags[0] && pinchFlags[1];

      if (bothPinching) {
        if (bothPinchStartTime === null) bothPinchStartTime = performance.now();
        const heldFor = performance.now() - bothPinchStartTime;

        if (heldFor >= BOTH_PINCH_HOLD_MS) {
          appState = "countdown";
          countdownStartTime = performance.now();
          bothPinchStartTime = null;
        } else {
          statusEl.textContent = "Hold the pinch… 🤏🤏";
        }
      } else {
        bothPinchStartTime = null;
        if (hands.length > 0) {
          // Debug ratio: closer to 0 = tighter pinch. If it never drops below
          // PINCH_RATIO even when your fingers touch, raise PINCH_RATIO above.
          const ratios = hands.map((h) => pinchRatio(h).toFixed(2)).join(" / ");
          statusEl.textContent = `Pinch both hands or click to start 🤏🖱️  (${ratios})`;
        } else {
          statusEl.textContent = "Show your hand or click to start 👋🖱️";
        }
      }
    } else if (appState === "countdown") {
      const boardBox = computeBoardBox();
      drawCountdownOverlay(boardBox);
    } else if (appState === "puzzle") {
      hands.forEach((hand, i) => {
        const label = handednesses[i]?.[0]?.categoryName || `hand${i}`;
        handlePuzzleDrag(label, hand, isPinching(hand));
      });
      drawPuzzle();
    } else if (appState === "complete") {
      drawCompleteOverlay();
    }
  }

  requestAnimationFrame(predictLoop);
}

async function main() {
  await createHandLandmarker();
  await startCamera();
  setupMouseControls();
}

// -------------------- التحكم بالماوس --------------------

const MOUSE_LABEL = "mouse";
let mouseIsDown = false;

// الكانفاس معكوس بصرياً (transform: scaleX(-1))، فلازم نعكس إحداثية X
// عشان مكان الماوس يطابق نفس نظام إحداثيات نقاط اليد
function getCanvasPoint(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const rawX = (e.clientX - rect.left) * scaleX;
  const y = (e.clientY - rect.top) * scaleY;
  const x = canvas.width - rawX; // عكس أفقي عشان المرايا
  return { x, y };
}

function setupMouseControls() {
  canvas.style.cursor = "pointer";

  canvas.addEventListener("mousedown", (e) => {
    const point = getCanvasPoint(e);

    if (appState === "tracking") {
      // بالماوس: دوسة وحدة كفاية للبدء (بدل قرص الإيدين الاثنتين)
      appState = "countdown";
      countdownStartTime = performance.now();
      return;
    }

    if (appState === "puzzle") {
      mouseIsDown = true;
      pickupTile(MOUSE_LABEL, point);
    }
  });

  canvas.addEventListener("mousemove", (e) => {
    if (appState !== "puzzle" || !mouseIsDown) return;
    dragTileTo(MOUSE_LABEL, getCanvasPoint(e));
  });

  window.addEventListener("mouseup", (e) => {
    if (mouseIsDown && appState === "puzzle") {
      releaseTile(MOUSE_LABEL, getCanvasPoint(e));
    }
    mouseIsDown = false;
  });
}

main();