// Parity test: the unified-policy runtime of web/mj-sim.js / web/policy-sim.js (polControlU) must build the same 74-dim observation (68 + the accelerometer block; the 68-dim layout of older policies is its prefix), the same commanded pose and the same
// accelerometer state, servo set-point / ctrl sequence (whole degrees, speed envelope, linear move over 1.05 x period) as rl/alpha2_env.py.
//   python rl/dump_parity.py /tmp/parity.json && node web/tools/test-policy.mjs /tmp/parity.json [mj-sim.js | policy-sim.js]
// mj-sim.js is loaded in a vm sandbox with a DOM stub and a mocked physics state / ONNX session (no wasm needed).
import fs from 'node:fs'; import vm from 'node:vm'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const PKG = path.dirname(path.dirname(path.dirname(fileURLToPath(import.meta.url))));
const P = JSON.parse(fs.readFileSync(process.argv[2] || '/tmp/parity.json', 'utf8'));
const el = () => ({ style: {}, setAttribute() {}, addEventListener() {}, classList: { toggle() {} } });
const win = { ort: { Tensor: function (type, data, dims) { this.type = type; this.data = data; this.dims = dims; } } };
const sb = { window: win, document: { currentScript: null, getElementById: () => null, addEventListener() {}, createElement: el, head: { appendChild() {} } }, location: { href: 'http://x/web/ubx-player.html', protocol: 'http:' },
  console, Math, Float32Array, Float64Array, Array, Promise, JSON, URL, Blob: class {}, Uint8Array, isFinite, parseFloat, String, Object, Date,
  I18N: {}, T: (k) => k, applyLang() {}, $: () => null, log() {}, requestAnimationFrame() {}, FK: { links: [] } };
sb.window.MJSIM = undefined; sb.self = sb.window; vm.createContext(sb);
vm.runInContext(fs.readFileSync(path.join(PKG, 'web', process.argv[3] || 'mj-sim.js'), 'utf8'), sb, { filename: process.argv[3] || 'mj-sim.js' });
const S = win.MJSIM, POL = S.pol, UNI = S.UNI; if (!S || !POL) throw new Error('MJSIM not exported');
const C = P.consts;
UNI.cdt = C.cdt; UNI.decim = C.decim; UNI.moveSteps = C.move_steps; UNI.stepDeg = C.step_deg; UNI.gait = C.gait;   // run at the control period the dump was made with (0.2 default, 0.02/0.05/0.1 for smooth policies)
if (UNI.cdt !== C.cdt || UNI.decim !== C.decim || UNI.moveSteps !== C.move_steps || UNI.stepDeg !== C.step_deg || UNI.gait !== C.gait) throw new Error('constants differ: js ' + JSON.stringify([UNI.cdt, UNI.decim, UNI.moveSteps, UNI.stepDeg, UNI.gait]) + ' py ' + JSON.stringify(C));
let n = 0, worstObs = 0, worstCtrl = 0, worstSeq = 0, worstAcc = 0;
async function runRow(T, r, nobs) {
  const qp = new Float64Array(7 + 20); for (let k = 0; k < 20; k++) qp[7 + k] = r.qpos[k];      // free joint (7) + 20 joints
  const xmat = new Float64Array(18); for (let i = 0; i < 9; i++) xmat[9 + i] = r.xmat[i];        // body 1 = base_link
  const ctrl = new Float64Array(20), cr = new Float64Array(40); for (let k = 0; k < 20; k++) { cr[2 * k] = r.lo[k]; cr[2 * k + 1] = r.hi[k]; }
  const seq = []; S.mj = { mj_step() { seq.push(Float64Array.from(ctrl)); } }; S.m = { actuator_ctrlrange: cr, sensor_adr: [0] };
  S.d = { qpos: qp, xmat, ctrl, xfrc_applied: new Float64Array(12), sensordata: Float64Array.from(r.sensor_out) };   // the accelerometer sample at the end of the step (head frame, m/s^2)
  S.bid = { base_link: 1 }; S.act = Array.from({ length: 20 }, (_, k) => k); S.qadr = Array.from({ length: 20 }, (_, k) => 7 + k); S.q0 = P.q0;
  POL.sess = { run: async () => ({ action: { data: Float32Array.from(r.action) }, delta: { data: Float32Array.from(r.delta) } }) };
  POL.uni = true; POL.nobs = nobs; POL.cdt = UNI.cdt; POL.ref = T.ref; POL.k = r.k; POL.cmd = r.cmd; for (let k = 0; k < 20; k++) POL.prev[k] = r.prev[k]; POL.pending = null;
  POL.entry = r.lib ? r.lib.entry_pre : 0; POL.k0 = r.lib ? r.lib.k0_pre : 0; POL.bfrom = r.lib ? r.lib.bfrom_pre : null;   // walk_lib: the selection state BEFORE this control step; the JS must switch exactly where rl/ did
  POL.cur = Float64Array.from(r.cur); POL.sp = Float64Array.from(r.sp); POL.gdir = r.gdir.slice(); POL.accel = r.accel.slice(); POL.accelPrev = r.accel_prev.slice();
  await S.polControl();
  return { o: POL.obs, seq };
}
for (const [task, T] of Object.entries(P.tasks)) {
  UNI.gait = T.gait || C.gait;
  for (const r of T.rows) {
    const { o, seq } = await runRow(T, r, UNI.nobsAcc); if (o.length !== 74) throw new Error('obs length ' + o.length);
    let e = 0; for (let i = 0; i < 74; i++) e = Math.max(e, Math.abs(o[i] - r.obs[i]));
    let c = 0; for (let k = 0; k < 20; k++) c = Math.max(c, Math.abs(POL.cur[k] - r.cmd_out[k]), Math.abs(POL.sp[k] - r.sp_out[k]));   // commanded pose (whole degrees) + set-point after the step
    let sq = 0; if (seq.length !== C.decim) throw new Error('physics steps ' + seq.length);
    P.seq_idx.forEach((si, ix) => { for (let k = 0; k < 20; k++) sq = Math.max(sq, Math.abs(seq[si][k] - r.ctrl_seq[ix][k])); });   // ctrl written before physics steps 0, 1, 49, 50, 98, 99
    for (let k = 0; k < 20; k++) if (!Number.isInteger(POL.cur[k])) throw new Error('commanded pose not in whole degrees');
    if (r.lib && (POL.entry !== r.lib.entry || POL.k0 !== r.lib.k0)) { console.error(`MISMATCH ${task} k=${r.k}: entry js ${POL.entry}/${POL.k0} py ${r.lib.entry}/${r.lib.k0}`); process.exit(1); }
    let ac = 0; for (let k = 0; k < 3; k++) ac = Math.max(ac, Math.abs(POL.accel[k] - r.accel_out[k]), Math.abs(POL.accelPrev[k] - r.accel_prev_out[k]), Math.abs(POL.gdir[k] - r.gdir_out[k]));   // accelerometer state after the step
    // older 68-dim policies: the same observation without the accelerometer block
    const o68 = (await runRow(T, r, UNI.nobs)).o; if (o68.length !== 68) throw new Error('obs68 length ' + o68.length); let e68 = 0; for (let i = 0; i < 68; i++) e68 = Math.max(e68, Math.abs(o68[i] - r.obs[i]));
    if (e > 2e-6 || e68 > 2e-6 || c > 2e-6 || sq > 2e-6 || ac > 2e-6) { console.error(`MISMATCH ${task} k=${r.k}: obs ${e.toExponential(2)} obs68 ${e68.toExponential(2)} cmd/sp ${c.toExponential(2)} ctrl seq ${sq.toExponential(2)} accel ${ac.toExponential(2)}`); for (let i = 0; i < 74; i++) if (Math.abs(o[i] - r.obs[i]) > 2e-6) console.error(' obs[' + i + '] js ' + o[i] + ' py ' + r.obs[i]); process.exit(1); }
    worstObs = Math.max(worstObs, e); worstCtrl = Math.max(worstCtrl, c); worstSeq = Math.max(worstSeq, sq); worstAcc = Math.max(worstAcc, ac); n++;
  }
  console.log(`${task}: ${T.rows.length} states ok`);
}
console.log(`JS == Python for ${n} states: max |obs| diff ${worstObs.toExponential(2)}, max |cmd/set-point| diff ${worstCtrl.toExponential(2)}, max |ctrl sequence| diff ${worstSeq.toExponential(2)}, max |accelerometer state| diff ${worstAcc.toExponential(2)}`);
