# Snapzle 🤏

A hand-tracking puzzle game that runs entirely in the browser. Pinch to select, pinch to drag — no mouse required (though mouse control works too).

## How it works

1. Show your hand to the camera.
2. Pinch **both hands** together to start a 3-2-1 countdown.
3. A snapshot of your face is split into a 3×3 puzzle, scrambled across a grid.
4. Pinch a piece with one hand and drag it to its correct spot — it snaps into place automatically when close enough.
5. Complete all 9 pieces and watch the picture fade away.

## Tech stack

- Vanilla JavaScript + Vite
- [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe) for real-time hand tracking
- HTML5 Canvas for rendering

## Run locally

```bash
npm install
npm run dev
```

Then open the local URL shown in the terminal and allow camera access.

## Controls

- 🤏 Pinch (thumb + index finger) to grab and drag puzzle pieces
- 🖱️ Mouse click-and-drag also works as a fallback
