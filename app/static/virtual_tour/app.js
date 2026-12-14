import * as THREE from 'three';
import * as GaussianSplats3D from '@mkkellogg/gaussian-splats-3d';

const SPLAT_URL = './assets/gsp_ugm_box.ply';

const viewportEl = document.getElementById('viewport');
const loaderEl = document.getElementById('loader');
const progressBarEl = document.getElementById('progress-bar');
const progressTextEl = document.getElementById('progress-text');
const fpsBadgeEl = document.getElementById('fps-badge');
const gamepadBadgeEl = document.getElementById('gamepad-badge');

const btnMono = document.getElementById('btn-mono');
const btnReset = document.getElementById('btn-reset');
const btnTop = document.getElementById('btn-top');
const btnStreet = document.getElementById('btn-street');

// Initialize GaussianSplats3D Viewer
const viewer = new GaussianSplats3D.Viewer({
  rootElement: viewportEl,
  cameraUp: [0, -1, 0],
  initialCameraPosition: [-1.1, -1.55, 3.9],
  initialCameraLookAt: [0, -0.30, 0],
  sharedMemoryForWorkers: false,
  gpuAcceleratedSort: false,
  dynamicScene: false,
  sphericalHarmonicsDegree: 0,
  antialiased: true,
});

// Load the cleaned 90-deg box PLY model
viewer.addSplatScene(SPLAT_URL, {
  splatAlphaRemovalThreshold: 10,
  showLoadingUI: false,
  onProgress: (percent, message) => {
    const pct = Math.min(100, Math.max(0, Math.round(percent)));
    progressBarEl.style.width = `${pct}%`;
    progressTextEl.textContent = message ? `${pct}% — ${message}` : `${pct}% — gsp_ugm_box.ply`;
  },
})
  .then(() => {
    progressBarEl.style.width = '100%';
    loaderEl.classList.add('hidden');
    if (viewer.controls) {
      viewer.controls.enableDamping = true;
      viewer.controls.dampingFactor = 0.06;
      viewer.controls.minDistance = 1.0;
      viewer.controls.maxDistance = 12.0;
      viewer.controls.maxPolarAngle = Math.PI * 0.49;
    }
    viewer.start();
  })
  .catch((err) => {
    console.error(err);
    progressTextEl.textContent = `Gagal memuat model: ${err?.message || err}`;
  });

// Camera helper
function setCamera(pos, lookAt) {
  if (!viewer.camera || !viewer.controls) return;
  viewer.camera.position.set(...pos);
  viewer.controls.target.set(...lookAt);
  viewer.controls.update();
}

btnReset.addEventListener('click', () => setCamera([-1.1, -1.55, 3.9], [0, -0.30, 0]));
btnTop.addEventListener('click', () => setCamera([0, -8.5, 0.01], [0, 0, 0]));
btnStreet.addEventListener('click', () => setCamera([0, -0.85, 3.3], [0, -0.35, 0]));

// Monochrome toggle (off by default so GSP renders in original color)
let isMono = false;
btnMono.addEventListener('click', () => {
  isMono = !isMono;
  viewportEl.classList.toggle('monochrome', isMono);
  btnMono.classList.toggle('active', isMono);
  btnMono.textContent = isMono ? 'MONOCHROME: ON' : 'MONOCHROME: OFF';
});

// WASD keyboard movement + FPS + Gamepad status loop
const keys = new Set();
window.addEventListener('keydown', (e) => keys.add(e.code));
window.addEventListener('keyup', (e) => keys.delete(e.code));

let frames = 0;
let lastFpsTime = performance.now();
const forward = new THREE.Vector3();
const right = new THREE.Vector3();

function loop() {
  requestAnimationFrame(loop);

  // Keyboard WASD pan/move
  if (viewer.camera && viewer.controls && keys.size > 0) {
    const speed = 0.08;
    viewer.camera.getWorldDirection(forward);
    right.crossVectors(forward, viewer.camera.up).normalize();

    const delta = new THREE.Vector3();
    if (keys.has('KeyW') || keys.has('ArrowUp')) delta.addScaledVector(forward, speed);
    if (keys.has('KeyS') || keys.has('ArrowDown')) delta.addScaledVector(forward, -speed);
    if (keys.has('KeyD') || keys.has('ArrowRight')) delta.addScaledVector(right, speed);
    if (keys.has('KeyA') || keys.has('ArrowLeft')) delta.addScaledVector(right, -speed);

    if (delta.lengthSq() > 0) {
      viewer.camera.position.add(delta);
      viewer.controls.target.add(delta);
      viewer.controls.update();
    }
  }

  // FPS counter
  frames++;
  const now = performance.now();
  if (now - lastFpsTime >= 500) {
    const fps = Math.round((frames * 1000) / (now - lastFpsTime));
    fpsBadgeEl.textContent = `${fps} FPS`;
    frames = 0;
    lastFpsTime = now;

    // Check steering wheel / gamepad connection
    const pads = navigator.getGamepads ? Array.from(navigator.getGamepads()).filter(Boolean) : [];
    if (pads.length > 0) {
      gamepadBadgeEl.textContent = `WHEEL: CONNECTED`;
      gamepadBadgeEl.classList.add('connected');
    } else {
      gamepadBadgeEl.textContent = `WHEEL: STANDBY`;
      gamepadBadgeEl.classList.remove('connected');
    }
  }
}

requestAnimationFrame(loop);
