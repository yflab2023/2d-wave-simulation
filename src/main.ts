const canvas = document.getElementById("canvas") as HTMLCanvasElement;
const ctx = canvas.getContext("2d")!;
const startBtn = document.getElementById("startButton")!;
const resetBtn = document.getElementById("resetButton")!;
const scoreEl = document.getElementById("score")!;
const stateEl = document.getElementById("state")!;
const maxValEl = document.getElementById("maxVal")!;

const nx = 400;
const ny = 400;
const dx = 1;
const dt = 0.5;
const c = 1.0;
const coeff = (c * dt / dx) ** 2;

const r = c * dt / dx;
const murCoeff = (r - 1) / (r + 1);

let u_prev = Array.from({ length: ny }, () => new Float32Array(nx));
let u = Array.from({ length: ny }, () => new Float32Array(nx));
let u_next = Array.from({ length: ny }, () => new Float32Array(nx));
let wall = Array.from({ length: ny }, () => new Uint8Array(nx));

const source = { x: 100, y: 300 };
const obs = { x: 300, y: 300 };

let running = false;
let t = 0;

// --- 観測点ヒストリー ---
const historySize = 256; // FFTサイズは2の累乗
let obsHistory: number[] = [];

// let ampHistory: number[] = []; // ToDo: fix this

// --- 初期壁 ---
function initWall() {
  for (let y = 0; y < ny; y++) wall[y].fill(0);
  for (let y = 200; y < ny; y++) wall[y][200] = 1;
}

// --- 自作Radix-2 FFT（実数入力用） ---
function fftReIm(x: number[]): {re:number[], im:number[]} {
  const N = x.length;
  if ((N & (N-1)) !== 0) throw "FFT length must be power of 2";
  let re = x.slice();
  let im = new Array(N).fill(0);

  function _fft(re: number[], im: number[]): void {
    const N = re.length;
    if (N <= 1) return;
    const evenRe = [], evenIm = [], oddRe = [], oddIm = [];
    for (let i=0;i<N/2;i++){
      evenRe.push(re[i*2]); evenIm.push(im[i*2]);
      oddRe.push(re[i*2+1]); oddIm.push(im[i*2+1]);
    }
    _fft(evenRe, evenIm);
    _fft(oddRe, oddIm);
    for (let k=0;k<N/2;k++){
      const tRe = Math.cos(-2*Math.PI*k/N)*oddRe[k] - Math.sin(-2*Math.PI*k/N)*oddIm[k];
      const tIm = Math.sin(-2*Math.PI*k/N)*oddRe[k] + Math.cos(-2*Math.PI*k/N)*oddIm[k];
      re[k] = evenRe[k] + tRe;
      im[k] = evenIm[k] + tIm;
      re[k+N/2] = evenRe[k] - tRe;
      im[k+N/2] = evenIm[k] - tIm;
    }
  }
  _fft(re, im);
  return {re, im};
}

// --- 波動方程式更新 ---
function updateWave() {
  for (let y = 1; y < ny - 1; y++) {
    for (let x = 1; x < nx - 1; x++) {
      if (wall[y][x]) { u_next[y][x] = 0; continue; }
      const lap =
        u[y][x - 1] + u[y][x + 1] +
        u[y - 1][x] + u[y + 1][x] -
        4 * u[y][x];
      u_next[y][x] = 2 * u[y][x] - u_prev[y][x] + coeff * lap;
    }
  }

  // Mur 2次境界
  for (let x = 1; x < nx - 1; x++) {
    u_next[0][x] = u[1][x] + murCoeff * (u_next[1][x] - u[0][x]);
    u_next[ny - 1][x] = u[ny - 2][x] + murCoeff * (u_next[ny - 2][x] - u[ny - 1][x]);
  }
  for (let y = 1; y < ny - 1; y++) {
    u_next[y][0] = u[y][1] + murCoeff * (u_next[y][1] - u[y][0]);
    u_next[y][nx - 1] = u[y][nx - 2] + murCoeff * (u_next[y][nx - 2] - u[y][nx - 1]);
  }

  // 定常波点波源
//   const omega = 0.02;
  const omega = 0.08;
  u_next[source.y][source.x] += Math.sin(omega * t);

  [u_prev, u, u_next] = [u, u_next, u_prev];
  t++;

  // --- 観測点ヒストリー更新 ---
  const obsVal = u[obs.y][obs.x];
  obsHistory.push(obsVal);
  if (obsHistory.length > historySize) obsHistory.shift();

  // --- ヒストリー最大値表示 ---
  const maxAbs = Math.max(...obsHistory.map(v => Math.abs(v)));
  maxValEl.textContent = `ヒストリー最大値: ${maxAbs.toFixed(3)}`;

  // --- 自作FFTで定常判定 ---
  if(obsHistory.length === historySize){
    const {re, im} = fftReIm(obsHistory);
    const amp = re.map((r,i)=>Math.sqrt(r*r+im[i]*im[i]));
    // 支配周波数（最大振幅のインデックス）
    const peakIdx = amp.indexOf(Math.max(...amp.slice(1, amp.length/2)));
    // 近似的に過去5ステップの支配振幅変化をチェック
    // const recentAmp = amp[peakIdx];
    const recentAmp = amp[peakIdx]/(historySize/2);
    // ampHistory.push(recentAmp);
    // if (ampHistory.length > historySize) ampHistory.shift();
    if(!updateWave['prevPeak']) updateWave['prevPeak'] = recentAmp;
    const diff = Math.abs(recentAmp - updateWave['prevPeak']);
    updateWave['prevPeak'] = recentAmp;
    const threshold = 0.01;
    if(diff < threshold){
      stateEl.textContent = "Steady (FFT)";
      stateEl.style.color = "lime";
    } else {
      stateEl.textContent = "Unsteady (FFT)";
      stateEl.style.color = "orange";
    }
  }

  scoreEl.textContent = `観測点値: ${obsVal.toFixed(3)}`;
}

// --- 描画 ---
function drawField() {
  const img = ctx.createImageData(nx, ny);
  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const idx = (y * nx + x) * 4;
      if (wall[y][x]) img.data.set([100,100,100,255], idx);
      else {
        const val = u[y][x];
        const col = Math.max(0, Math.min(255, 128 + 128 * val));
        img.data.set([col, col, 255-col, 255], idx);
      }
    }
  }
  ctx.putImageData(img, 0, 0);

  // 波源と観測点
  ctx.fillStyle = "red";
  ctx.fillRect(source.x-2, source.y-2, 4, 4);
  ctx.strokeStyle = "white";
  ctx.strokeRect(obs.x-3, obs.y-3, 6, 6);
}

// --- マウスで壁編集 ---
let mouseDown = false;
let rightClick = false;

canvas.addEventListener("mousedown", e => {
  mouseDown = true;
  rightClick = e.button === 2;
  modifyWall(e);
});
canvas.addEventListener("mousemove", e => { if(mouseDown) modifyWall(e); });
canvas.addEventListener("mouseup", () => mouseDown = false);
canvas.addEventListener("contextmenu", e => e.preventDefault());

function modifyWall(e: MouseEvent) {
  const rect = canvas.getBoundingClientRect();
  const x = Math.floor((e.clientX - rect.left)/rect.width*nx);
  const y = Math.floor((e.clientY - rect.top)/rect.height*ny);
  const size = 3;
  for (let j=-size;j<=size;j++){
    for (let i=-size;i<=size;i++){
      const xx = x+i, yy=y+j;
      if(xx>=0&&xx<nx&&yy>=0&&yy<ny){
        wall[yy][xx] = rightClick ? 0 : 1;
      }
    }
  }
  drawField();
}

// --- ループ ---
function loop() {
  if(running) updateWave();
  drawField();
  requestAnimationFrame(loop);
}

// --- ボタン ---
startBtn.addEventListener("click", ()=>{ running=true; t=0; stateEl.textContent="Running"; stateEl.style.color="yellow"; });
resetBtn.addEventListener("click", ()=>{
  running=false; t=0; obsHistory=[]; 
  u_prev = Array.from({length:ny},()=>new Float32Array(nx));
  u = Array.from({length:ny},()=>new Float32Array(nx));
  u_next = Array.from({length:ny},()=>new Float32Array(nx));
  wall = Array.from({length:ny},()=>new Uint8Array(nx));
  for(let y=200;y<ny;y++) wall[y][200]=1;
  stateEl.textContent="Reset"; stateEl.style.color="white";
  drawField();
});

// 初期化
initWall();
drawField();
loop();
