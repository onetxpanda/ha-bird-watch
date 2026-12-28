const state = {
  overview: null,
  sightings: [],
  zones: [],
  species: [],
  activeSighting: null,
  drawing: null,
};

const $ = id => document.getElementById(id);
const fmtTime = ts => ts ? new Date(ts * 1000).toLocaleString([], { month:'short', day:'numeric', hour:'numeric', minute:'2-digit', second:'2-digit' }) : '—';
const pct = v => `${Math.round((Number(v) || 0) * 100)}%`;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  const txt = await r.text();
  let data = null;
  try { data = JSON.parse(txt); } catch { data = { raw: txt }; }
  if (!r.ok) throw new Error(data?.error || `HTTP ${r.status}`);
  return data;
}

// Tabs
document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'tab-' + btn.dataset.tab));
    if (btn.dataset.tab === 'zones') loadLiveFrame();
    if (btn.dataset.tab === 'species') { loadSpecies(); loadAudio(); }
    if (btn.dataset.tab === 'worker') loadOverview();
  };
});

async function loadOverview() {
  const ov = await api('api/overview');
  state.overview = ov;
  state.zones = ov.zones || [];
  $('verBadge').textContent = 'v' + ov.version;

  const onlineW = (ov.workers || []).filter(w => w.online);
  const pw = $('pillWorker');
  if (onlineW.length) {
    const dev = onlineW[0].device || 'online';
    pw.textContent = `Worker: ${dev}`;
    pw.className = 'pill ok';
  } else {
    pw.textContent = 'Worker: offline';
    pw.className = 'pill warn';
  }
  const pb = $('pillBirdnet');
  pb.textContent = ov.birdnet?.last_error ? 'BirdNET-Go: error' : `BirdNET-Go: ${ov.birdnet?.species_synced || 0} spp`;
  pb.className = ov.birdnet?.last_error ? 'pill warn' : 'pill ok';
  const pm = $('pillMqtt');
  pm.textContent = ov.mqtt?.connected ? 'MQTT: connected' : 'MQTT: offline';
  pm.className = ov.mqtt?.connected ? 'pill ok' : 'pill warn';

  renderKpis(ov.stats);
  renderZoneFilter();
  renderWorkers(ov.workers || []);
  renderZoneList();
  drawZones();
}

function renderKpis(st) {
  const latest = st?.latest;
  $('kpiRow').innerHTML = `
    <div class="kpi"><div class="lbl">Visits Today</div><div class="val">${st?.today_sightings ?? 0}</div></div>
    <div class="kpi"><div class="lbl">Species Today</div><div class="val">${st?.unique_species_today ?? 0}</div></div>
    <div class="kpi"><div class="lbl">Total Sightings</div><div class="val">${st?.total_sightings ?? 0}</div></div>
    <div class="kpi"><div class="lbl">Audio-Confirmed</div><div class="val">${st?.audio_confirmed_total ?? 0}</div></div>
    <div class="kpi"><div class="lbl">Last Seen</div><div class="val" style="font-size:15px">${latest ? `${latest.effective_species}` : 'None yet'}</div></div>
  `;
}

function renderZoneFilter() {
  const sel = $('fZone');
  const cur = sel.value;
  sel.innerHTML = '<option value="">All Zones</option>' +
    state.zones.filter(z => z.kind === 'nest').map(z => `<option value="${z.id}">${z.name}</option>`).join('');
  sel.value = cur;
}

async function loadSightings() {
  const q = new URLSearchParams();
  if ($('fZone').value) q.set('zone_id', $('fZone').value);
  if ($('fSpecies').value) q.set('species', $('fSpecies').value);
  if ($('fShowFp').checked) q.set('include_fp', '1');
  const d = await api('api/sightings?' + q.toString());
  state.sightings = d.sightings || [];

  // Populate species filter from stats
  const spSel = $('fSpecies');
  const curSp = spSel.value;
  const spp = (state.overview?.stats?.species_breakdown || []).map(x => x.sp);
  spSel.innerHTML = '<option value="">All Species</option>' + spp.map(s => `<option value="${s}">${s}</option>`).join('');
  spSel.value = curSp;

  const grid = $('sightingGrid');
  if (!state.sightings.length) {
    grid.innerHTML = '<div class="empty" style="grid-column:1/-1">No bird sightings recorded yet. Once the GPU worker is running, nest visits will appear here automatically.</div>';
    return;
  }
  grid.innerHTML = state.sightings.map(s => {
    const img = s.crop_path ? `media/${s.crop_path}` : (s.full_path ? `media/${s.full_path}` : '');
    const top3 = (s.visual_top || []).slice(0, 3).map(t =>
      `<div class="top3-row"><span>${t.common_name}</span><span>${pct(t.score)}</span></div>`
    ).join('');
    return `
      <div class="card">
        <div class="thumb-wrap" data-sid="${s.id}">
          ${img ? `<img src="${img}" loading="lazy"/>` : ''}
          <div class="thumb-badges">
            <span class="badge">${s.zone_name || 'Porch'}</span>
            <span style="display:flex;gap:4px">
              ${s.audio_confirmed ? `<span class="badge audio">Audio ✓ ${s.audio_delta_s ?? 0}s</span>` : ''}
              ${s.manual_species ? `<span class="badge manual">Relabeled</span>` : ''}
              ${s.clip_path ? `<span class="badge">Clip</span>` : ''}
            </span>
          </div>
        </div>
        <div class="cbody">
          <div>
            <div class="sp-name">${s.effective_species}${s.false_positive ? ' (FP)' : ''}</div>
            <div class="sp-sci">${s.effective_scientific || ''}</div>
          </div>
          <div class="meta">
            <span>${fmtTime(s.ts)}</span>
            <span>Fused ${pct(s.fused_confidence)}</span>
            <span>YOLO ${pct(s.yolo_confidence)}</span>
            <span>${s.frames_voted}f</span>
          </div>
          ${s.audio_confirmed ? `<div style="font-size:11.5px;color:#86efac">Heard: ${s.audio_species} (${pct(s.audio_confidence)}) on ${s.audio_source || 'BirdNET-Go'}</div>` : ''}
          ${top3 ? `<div class="top3">${top3}</div>` : ''}
          <div class="cfoot">
            <button class="btn sm" data-open="${s.id}">Inspect / Relabel</button>
            <button class="btn sm danger" data-del="${s.id}">Delete</button>
          </div>
        </div>
      </div>`;
  }).join('');

  grid.querySelectorAll('[data-sid],[data-open]').forEach(el => {
    el.onclick = () => openModal(Number(el.dataset.sid || el.dataset.open));
  });
  grid.querySelectorAll('[data-del]').forEach(el => {
    el.onclick = async () => {
      if (!confirm('Delete this sighting?')) return;
      await api(`api/sightings/${el.dataset.del}`, { method: 'DELETE' });
      await loadAll();
    };
  });
}

function openModal(sid) {
  const s = state.sightings.find(x => x.id === sid);
  if (!s) return;
  state.activeSighting = s;
  $('mTitle').textContent = `${s.effective_species} — ${s.zone_name || 'Porch'}`;
  $('mSub').textContent = `${fmtTime(s.ts)} · Visual ${pct(s.visual_confidence)} · Fused ${pct(s.fused_confidence)} · YOLO ${pct(s.yolo_confidence)}${s.audio_confirmed ? ` · Audio ✓ (${s.audio_source}, Δ${s.audio_delta_s}s)` : ''}`;
  const blocks = [];
  if (s.crop_path) blocks.push(`<div><div style="font-size:11px;color:var(--muted);margin-bottom:4px">Native 4K Crop</div><img src="media/${s.crop_path}"/></div>`);
  if (s.full_path) blocks.push(`<div><div style="font-size:11px;color:var(--muted);margin-bottom:4px">Full Frame</div><img src="media/${s.full_path}"/></div>`);
  if (s.clip_path) blocks.push(`<div style="grid-column:1/-1"><div style="font-size:11px;color:var(--muted);margin-bottom:4px">Visit Clip</div><video src="media/${s.clip_path}" controls autoplay loop muted playsinline></video></div>`);
  $('mMedia').innerHTML = blocks.join('');
  $('mSpeciesInput').value = s.manual_species || s.species || '';
  $('mToggleFp').textContent = s.false_positive ? 'Unmark False Positive' : 'Mark False Positive';
  $('detailModal').classList.add('open');
}

$('mClose').onclick = () => $('detailModal').classList.remove('open');
$('detailModal').onclick = e => { if (e.target.id === 'detailModal') $('detailModal').classList.remove('open'); };
$('mSaveLabel').onclick = async () => {
  if (!state.activeSighting) return;
  await api(`api/sightings/${state.activeSighting.id}`, {
    method: 'PATCH', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ manual_species: $('mSpeciesInput').value.trim(), false_positive: false })
  });
  $('detailModal').classList.remove('open');
  await loadAll();
};
$('mToggleFp').onclick = async () => {
  if (!state.activeSighting) return;
  await api(`api/sightings/${state.activeSighting.id}`, {
    method: 'PATCH', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ false_positive: !state.activeSighting.false_positive })
  });
  $('detailModal').classList.remove('open');
  await loadAll();
};
$('mDelete').onclick = async () => {
  if (!state.activeSighting || !confirm('Delete sighting?')) return;
  await api(`api/sightings/${state.activeSighting.id}`, { method: 'DELETE' });
  $('detailModal').classList.remove('open');
  await loadAll();
};

// ---------------- Nest ROI Canvas Editor ----------------
function loadLiveFrame() {
  const img = $('liveImg');
  img.onload = () => drawZones();
  img.src = `api/live.jpg?t=${Date.now()}`;
}

function drawZones(previewRect = null) {
  const img = $('liveImg');
  const cv = $('roiCanvas');
  if (!img.clientWidth || !img.clientHeight) return;
  cv.width = img.clientWidth;
  cv.height = img.clientHeight;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);

  const drawOne = (z, dashed = false) => {
    const x = (z.x1 / 100) * cv.width;
    const y = (z.y1 / 100) * cv.height;
    const w = ((z.x2 - z.x1) / 100) * cv.width;
    const h = ((z.y2 - z.y1) / 100) * cv.height;
    const isEx = z.kind === 'exclude';
    ctx.save();
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.fillStyle = isEx ? 'rgba(239,68,68,0.18)' : 'rgba(34,197,94,0.16)';
    ctx.strokeStyle = isEx ? '#ef4444' : '#22c55e';
    ctx.lineWidth = z.enabled === false ? 1 : 2.5;
    if (z.enabled === false) ctx.globalAlpha = 0.35;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    ctx.font = 'bold 12px system-ui';
    const label = z.name || z.id;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = isEx ? 'rgba(239,68,68,0.9)' : 'rgba(22,163,74,0.9)';
    ctx.fillRect(x, Math.max(0, y - 20), tw, 19);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 5, Math.max(13, y - 6));
    ctx.restore();
  };

  for (const z of state.zones) drawOne(z);
  if (previewRect) drawOne(previewRect, true);
}

const roiCanvas = $('roiCanvas');
roiCanvas.onmousedown = e => {
  const r = roiCanvas.getBoundingClientRect();
  state.drawing = {
    x1: ((e.clientX - r.left) / r.width) * 100,
    y1: ((e.clientY - r.top) / r.height) * 100,
  };
};
roiCanvas.onmousemove = e => {
  if (!state.drawing) return;
  const r = roiCanvas.getBoundingClientRect();
  const x2 = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
  const y2 = Math.max(0, Math.min(100, ((e.clientY - r.top) / r.height) * 100));
  drawZones({
    name: 'New Zone', kind: $('drawKind').value,
    x1: Math.min(state.drawing.x1, x2), y1: Math.min(state.drawing.y1, y2),
    x2: Math.max(state.drawing.x1, x2), y2: Math.max(state.drawing.y1, y2),
    enabled: true,
  });
};
roiCanvas.onmouseup = e => {
  if (!state.drawing) return;
  const r = roiCanvas.getBoundingClientRect();
  const x2 = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
  const y2 = Math.max(0, Math.min(100, ((e.clientY - r.top) / r.height) * 100));
  const x1 = Math.min(state.drawing.x1, x2), y1 = Math.min(state.drawing.y1, y2);
  const bx2 = Math.max(state.drawing.x1, x2), by2 = Math.max(state.drawing.y1, y2);
  state.drawing = null;
  if (bx2 - x1 > 2 && by2 - y1 > 2) {
    const kind = $('drawKind').value;
    const idx = state.zones.length + 1;
    state.zones.push({
      id: `${kind}_${idx}_${Date.now() % 1000}`,
      name: kind === 'exclude' ? `Exclude ${idx}` : `Nest ${idx}`,
      kind, x1: +x1.toFixed(1), y1: +y1.toFixed(1), x2: +bx2.toFixed(1), y2: +by2.toFixed(1),
      enabled: true,
    });
    renderZoneList();
  }
  drawZones();
};

function renderZoneList() {
  const el = $('zoneList');
  el.innerHTML = state.zones.map((z, idx) => `
    <div class="zone-item">
      <div class="zone-head">
        <input type="text" value="${z.name}" data-zname="${idx}" style="flex:1"/>
        <select data-zkind="${idx}">
          <option value="nest" ${z.kind==='nest'?'selected':''}>Nest ROI</option>
          <option value="exclude" ${z.kind==='exclude'?'selected':''}>Exclude</option>
        </select>
      </div>
      <div class="zone-head" style="font-size:11.5px;color:var(--muted)">
        <label style="display:inline-flex;gap:5px;align-items:center">
          <input type="checkbox" data-zen="${idx}" ${z.enabled?'checked':''}/> Enabled
        </label>
        <span>${z.x1}%,${z.y1}% → ${z.x2}%,${z.y2}%</span>
        <button class="btn sm danger" data-zdel="${idx}">Remove</button>
      </div>
    </div>`).join('');
  el.querySelectorAll('[data-zname]').forEach(i => i.oninput = () => { state.zones[i.dataset.zname].name = i.value; drawZones(); });
  el.querySelectorAll('[data-zkind]').forEach(s => s.onchange = () => { state.zones[s.dataset.zkind].kind = s.value; drawZones(); });
  el.querySelectorAll('[data-zen]').forEach(c => c.onchange = () => { state.zones[c.dataset.zen].enabled = c.checked; drawZones(); });
  el.querySelectorAll('[data-zdel]').forEach(b => b.onclick = () => { state.zones.splice(Number(b.dataset.zdel), 1); renderZoneList(); drawZones(); });
}

$('btnReloadLive').onclick = loadLiveFrame;
$('btnSaveZones').onclick = async () => {
  await api('api/zones', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ zones: state.zones }) });
  $('zoneMsg').textContent = 'Saved — worker & HA MQTT zones updated!';
  setTimeout(() => $('zoneMsg').textContent = '', 3500);
  await loadOverview();
};

// ---------------- Species & Audio ----------------
async function loadSpecies() {
  const [sp, st] = await Promise.all([api('api/species'), api('api/stats')]);
  state.species = sp.species || [];
  $('chkCount').textContent = state.species.filter(s => s.enabled).length + ' / ' + state.species.length;
  $('speciesDatalist').innerHTML = state.species.map(s => `<option value="${s.common_name}">`).join('');

  $('speciesStatsBody').innerHTML = (st.species_breakdown || []).map(r => `
    <tr>
      <td><b>${r.sp}</b><div style="font-size:11px;color:var(--muted);font-style:italic">${r.sci||''}</div></td>
      <td>${r.visits}</td><td>${r.visits_today}</td><td>${r.audio_matches}</td><td>${pct(r.max_conf)}</td>
    </tr>`).join('') || '<tr><td colspan="5" style="color:var(--muted)">No sightings yet.</td></tr>';

  $('checklistBody').innerHTML = state.species.map((s, idx) => `
    <tr>
      <td><input type="checkbox" data-spen="${idx}" ${s.enabled?'checked':''}/></td>
      <td>${s.common_name}</td>
      <td style="color:var(--muted);font-style:italic">${s.scientific_name||''}</td>
      <td style="color:var(--muted)">${s.source||''}</td>
      <td>${s.audio_count||0}</td>
    </tr>`).join('');
  $('checklistBody').querySelectorAll('[data-spen]').forEach(c => {
    c.onchange = async () => {
      state.species[c.dataset.spen].enabled = c.checked;
      await api('api/species', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ species: state.species }) });
      $('chkCount').textContent = state.species.filter(s => s.enabled).length + ' / ' + state.species.length;
    };
  });
}

$('btnAddSpecies').onclick = async () => {
  const c = $('addCommon').value.trim();
  const sc = $('addSci').value.trim();
  if (!c) return;
  state.species.unshift({ common_name: c, scientific_name: sc, source: 'user', enabled: true, audio_count: 0 });
  await api('api/species', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ species: state.species }) });
  $('addCommon').value = ''; $('addSci').value = '';
  await loadSpecies();
};
$('btnSyncBirdnet').onclick = async () => {
  await api('api/species/sync', { method: 'POST' });
  await loadSpecies();
  await loadOverview();
};

async function loadAudio() {
  const d = await api('api/audio/recent?window_s=3600');
  $('audioBody').innerHTML = (d.events || []).map(e => `
    <tr><td>${fmtTime(e.ts)}</td><td><b>${e.common_name}</b></td><td>${pct(e.confidence)}</td><td style="color:var(--muted)">${e.source||'—'}</td></tr>
  `).join('') || '<tr><td colspan="4" style="color:var(--muted)">No BirdNET-Go audio events in the last hour.</td></tr>';
}

// ---------------- Workers ----------------
function renderWorkers(workers) {
  $('workerBody').innerHTML = workers.map(w => {
    const st = w.status || {};
    return `<tr>
      <td><b>${w.name}</b><div style="font-size:11px;color:var(--muted)">${w.hostname} · ${w.ip}</div></td>
      <td><span class="pill ${w.online?'ok':'warn'}">${w.online?'Online':'Offline'}</span></td>
      <td>${w.device || '—'}<div style="font-size:11px;color:var(--muted)">${st.arbiter_state || ''}</div></td>
      <td>v${w.code_version || '?'}</td>
      <td>${st.frames_checked ?? 0} checked · ${st.corrupt_skipped ?? 0} skipped · ${st.visits_uploaded ?? 0} visits</td>
      <td><button class="btn sm danger" data-wdel="${w.id}">Remove</button></td>
    </tr>`;
  }).join('') || '<tr><td colspan="6" style="color:var(--muted)">No workers paired yet. Click "Generate Install Command" above.</td></tr>';
  $('workerBody').querySelectorAll('[data-wdel]').forEach(b => {
    b.onclick = async () => {
      if (!confirm('Remove worker?')) return;
      await api(`api/workers/${b.dataset.wdel}`, { method: 'DELETE' });
      await loadOverview();
    };
  });
}

$('btnPair').onclick = async () => {
  const res = await api('api/workers/pair', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ name: 'GPU Worker' }) });
  $('pairCmd').textContent = res.install_command;
  $('pairBox').style.display = 'block';
};
$('btnRefresh').onclick = loadAll;
$('btnRefreshAudio').onclick = loadAudio;
$('btnRefreshWorkers').onclick = loadOverview;
$('fZone').onchange = loadSightings;
$('fSpecies').onchange = loadSightings;
$('fShowFp').onchange = loadSightings;
window.addEventListener('resize', () => drawZones());

async function loadAll() {
  await loadOverview();
  await loadSightings();
  await loadSpecies();
}

loadAll();
setInterval(() => { loadOverview(); loadSightings(); }, 15000);
