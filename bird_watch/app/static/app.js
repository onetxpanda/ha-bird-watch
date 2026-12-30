const SECTION_TITLES = {
  zones: 'Nest Zones',
  worker: 'GPU Worker',
  species_stats: 'Species Stats',
  checklist: 'Local Checklist',
  audio: 'BirdNET-Go Audio',
  system: 'Status & Export',
};

const state = {
  overview: null,
  sightings: [],
  zones: [],
  species: [],
  speciesLoaded: false,
  activeTab: 'sightings',
  settingsSection: 'zones',
  settingsDetailOpen: false,
  activeSighting: null,
  selectedZone: -1,
  dragOp: null,
  zonesDirty: false,
  sigSightings: '',
  sigWorkers: '',
  sigZones: '',
  sigStats: '',
  busyPoll: false,
};

const $ = id => document.getElementById(id);
const fmtTime = ts => ts ? new Date(ts * 1000).toLocaleString([], { month:'short', day:'numeric', hour:'numeric', minute:'2-digit' }) : '—';
const fmtTimeFull = ts => ts ? new Date(ts * 1000).toLocaleString([], { month:'short', day:'numeric', hour:'numeric', minute:'2-digit', second:'2-digit' }) : '—';
const fmtHour = h => {
  if (h === null || h === undefined) return '—';
  const ampm = h >= 12 ? 'PM' : 'AM';
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12} ${ampm}`;
};
const pct = v => `${Math.round((Number(v) || 0) * 100)}%`;

function showErr(msg) {
  const b = $('errBanner');
  if (!msg) { b.classList.remove('show'); return; }
  $('errText').textContent = msg;
  b.classList.add('show');
}

async function api(path, opts = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), opts.timeoutMs || 10000);
  try {
    const r = await fetch(path, { ...opts, signal: ctrl.signal, cache: 'no-store' });
    const txt = await r.text();
    let data = null;
    try { data = JSON.parse(txt); } catch { data = { raw: txt }; }
    if (!r.ok) throw new Error(data?.error || `HTTP ${r.status}`);
    showErr('');
    return data;
  } finally {
    clearTimeout(timer);
  }
}

function updateFilterBadge() {
  let n = 0;
  if ($('fZone').value) n++;
  if ($('fSpecies').value) n++;
  if ($('fShowFp').checked) n++;
  const btn = $('btnFilterToggle');
  btn.textContent = n ? `Filter (${n})` : 'Filter';
  btn.classList.toggle('active', n > 0 || $('filterDrawer').classList.contains('open'));
}

$('btnFilterToggle').onclick = () => {
  $('filterDrawer').classList.toggle('open');
  updateFilterBadge();
};

function syncChrome() {
  const inSettings = state.activeTab === 'settings';
  const mobileDrill = inSettings && state.settingsDetailOpen;
  document.body.classList.toggle('mobile-drill', mobileDrill);
  $('settingsShell').classList.toggle('detail-open', state.settingsDetailOpen);
  $('topTitle').textContent = mobileDrill ? SECTION_TITLES[state.settingsSection] : 'Bird Watch';
  $('btnFilterToggle').style.display = state.activeTab === 'sightings' ? '' : 'none';
  if (state.activeTab !== 'sightings') $('filterDrawer').classList.remove('open');

  // Mobile drill-down contextual Save button in top bar for Zones
  const mActs = $('mobileHeaderActions');
  if (mobileDrill && state.settingsSection === 'zones') {
    mActs.style.display = 'inline-flex';
    mActs.innerHTML = `<button class="btn primary sm" id="mTopSaveZones">Save</button>`;
    $('mTopSaveZones').onclick = () => $('btnSaveZones').click();
  } else {
    mActs.style.display = 'none';
    mActs.innerHTML = '';
  }
}

function openSettingsSection(sec, pushMobile = true) {
  state.settingsSection = sec;
  if (pushMobile) state.settingsDetailOpen = true;
  document.querySelectorAll('.sg-row').forEach(r => r.classList.toggle('active', r.dataset.sec === sec));
  document.querySelectorAll('.detail-section').forEach(s => s.classList.toggle('active', s.id === 'sec-' + sec));
  $('detailTitle').textContent = SECTION_TITLES[sec] || sec;
  syncChrome();
  if (sec === 'zones') {
    loadLiveFrame(false);
    setTimeout(() => drawZones(), 60);
  }
  if (sec === 'species_stats' || sec === 'checklist') loadSpecies().catch(e => showErr(e.message));
  if (sec === 'audio') loadAudio().catch(e => showErr(e.message));
  if (sec === 'worker' || sec === 'system') loadOverview().catch(e => showErr(e.message));
}

// Main Tabs (Sightings / Settings)
document.querySelectorAll('.nav-tab').forEach(btn => {
  btn.onclick = () => {
    state.activeTab = btn.dataset.tab;
    if (state.activeTab === 'settings') state.settingsDetailOpen = false;
    document.querySelectorAll('.nav-tab').forEach(b => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'tab-' + btn.dataset.tab));
    syncChrome();
    if (state.activeTab === 'settings') {
      // On desktop (>=768), ensure the currently selected section has loaded data
      if (window.innerWidth >= 768) openSettingsSection(state.settingsSection, false);
    }
  };
});

document.querySelectorAll('.sg-row').forEach(row => {
  row.onclick = () => openSettingsSection(row.dataset.sec, true);
});

$('btnMobileBack').onclick = () => {
  state.settingsDetailOpen = false;
  syncChrome();
};

function renderTodWidget(st) {
  const counts = st?.hourly_counts || new Array(24).fill(0);
  const maxC = Math.max(1, ...counts);
  const nowH = new Date().getHours();
  const peakH = st?.peak_hour;
  const startH = st?.active_start_hour;
  const endH = st?.active_end_hour;

  if (peakH !== null && peakH !== undefined && st?.total_sightings > 0) {
    const span = startH === endH ? `${fmtHour(startH)}` : `${fmtHour(startH)}–${fmtHour(endH)}`;
    $('todTitle').innerHTML = `Active <b>${span}</b> · Peak <b>${fmtHour(peakH)}</b>`;
  } else {
    $('todTitle').textContent = 'Bird Activity by Hour';
  }
  const td = st?.today_sightings ?? 0;
  const tot = st?.total_sightings ?? 0;
  $('todCounts').innerHTML = `<b>${td}</b> today · <b>${tot}</b> total`;

  $('todBars').innerHTML = counts.map((c, h) => {
    const pctH = c > 0 ? Math.max(18, Math.round((c / maxC) * 100)) : 8;
    const cls = ['tod-bar'];
    if (c > 0) cls.push(h === peakH ? 'peak' : 'has');
    if (h === nowH) cls.push('now');
    return `<div class="tod-bar-col" title="${fmtHour(h)}: ${c} visit${c === 1 ? '' : 's'}"><div class="${cls.join(' ')}" style="height:${pctH}%"></div></div>`;
  }).join('');
}

async function loadOverview() {
  const ov = await api('api/overview');
  state.overview = ov;
  $('verBadge').textContent = 'v' + ov.version;
  $('valVersion').textContent = 'v' + ov.version;

  const onlineW = (ov.workers || []).filter(w => w.online);
  const wOk = onlineW.length > 0;
  const bnOk = !ov.birdnet?.last_error;
  const mqOk = Boolean(ov.mqtt?.connected);

  const pw = $('pillWorker');
  pw.textContent = wOk ? `${onlineW[0].device || 'online'}` : 'offline';
  pw.className = wOk ? 'pill ok' : 'pill warn';
  $('valWorker').textContent = wOk ? (onlineW[0].device || 'online') : 'offline';

  const pb = $('pillBirdnet');
  pb.textContent = bnOk ? `${ov.birdnet?.species_synced || 0} spp` : 'error';
  pb.className = bnOk ? 'pill ok' : 'pill warn';
  $('valAudio').textContent = bnOk ? `${ov.birdnet?.species_synced || 0} spp` : 'error';

  const pm = $('pillMqtt');
  pm.textContent = mqOk ? 'connected' : 'offline';
  pm.className = mqOk ? 'pill ok' : 'pill warn';

  const dot = $('statusDot');
  dot.className = (wOk && bnOk && mqOk) ? 'status-dot ok' : 'status-dot warn';
  dot.title = `Worker: ${pw.textContent} · BirdNET-Go: ${pb.textContent} · MQTT: ${pm.textContent}`;

  const st = ov.stats || {};
  const statsSig = JSON.stringify([st.today_sightings, st.total_sightings, st.audio_confirmed_total, st.unique_species, st.hourly_counts]);
  if (statsSig !== state.sigStats) {
    state.sigStats = statsSig;
    renderTodWidget(st);
    $('pillTotals').textContent = `${st.total_sightings ?? 0} total · ${st.audio_confirmed_total ?? 0} audio`;
    $('valSpeciesStats').textContent = `${st.unique_species ?? 0} spp`;
  }

  const wSig = JSON.stringify(ov.workers || []);
  if (wSig !== state.sigWorkers) {
    state.sigWorkers = wSig;
    renderWorkers(ov.workers || []);
  }

  if (!state.zonesDirty) {
    const zSig = JSON.stringify(ov.zones || []);
    if (zSig !== state.sigZones) {
      state.sigZones = zSig;
      state.zones = ov.zones || [];
      const nests = state.zones.filter(z => z.kind === 'nest' && z.enabled !== false).length;
      $('valZones').textContent = `${nests} nests`;
      renderZoneFilter();
      renderZoneList();
      if (state.activeTab === 'settings' && state.settingsSection === 'zones') drawZones();
    }
  }
}

function renderZoneFilter() {
  const sel = $('fZone');
  const cur = sel.value;
  sel.innerHTML = '<option value="">All Zones</option>' +
    state.zones.filter(z => z.kind === 'nest').map(z => `<option value="${z.id}">${z.name}</option>`).join('');
  sel.value = cur;
}

function fmtBehavior(s) {
  const b = s.behavior || '';
  if (!b) return '';
  if (b === 'switching_nests') {
    if (s.from_zone && s.to_zone && s.from_zone !== s.to_zone) return `${s.from_zone} → ${s.to_zone}`;
    return 'Switching nests';
  }
  if (b === 'arriving') return 'Arriving';
  if (b === 'leaving') return 'Leaving';
  if (b === 'flying_around') return 'Flying around';
  return b.replace(/_/g, ' ');
}

function behaviorChip(s) {
  const lbl = fmtBehavior(s);
  return lbl ? `<span class="beh-chip ${s.behavior || ''}">${lbl}</span>` : '';
}

async function loadSightings(force = false) {
  const q = new URLSearchParams();
  if ($('fZone').value) q.set('zone_id', $('fZone').value);
  if ($('fSpecies').value) q.set('species', $('fSpecies').value);
  if ($('fShowFp').checked) q.set('include_fp', '1');
  const d = await api('api/sightings?' + q.toString());
  const list = d.sightings || [];

  const spSel = $('fSpecies');
  const curSp = spSel.value;
  const spp = (state.overview?.stats?.species_breakdown || []).map(x => x.sp);
  spSel.innerHTML = '<option value="">All Species</option>' + spp.map(s => `<option value="${s}">${s}</option>`).join('');
  spSel.value = curSp;
  updateFilterBadge();

  const sig = JSON.stringify([list, $('fZone').value, $('fSpecies').value, $('fShowFp').checked]);
  if (!force && sig === state.sigSightings) return;
  state.sigSightings = sig;
  state.sightings = list;

  const grid = $('sightingGrid');
  if (!state.sightings.length) {
    const filtered = Boolean($('fZone').value || $('fSpecies').value);
    const msg = filtered ? 'No sightings match the current filters.' : 'No sightings yet.';
    grid.innerHTML = `<div class="empty" style="grid-column:1/-1">${msg}</div>`;
    return;
  }
  grid.innerHTML = state.sightings.map(s => {
    const img = s.crop_path ? `media/${s.crop_path}` : (s.full_path ? `media/${s.full_path}` : '');
    const needsConfirm = !s.verified && !s.false_positive;
    return `
      <div class="card" data-sid="${s.id}">
        <div class="thumb-wrap">
          ${img ? `<img src="${img}" loading="lazy" decoding="async"/>` : ''}
          <div class="thumb-badges">
            <span class="badge">${s.zone_name || 'Porch'}</span>
            <span style="display:flex;gap:4px">
              ${s.audio_confirmed ? `<span class="badge audio">Audio ✓</span>` : ''}
              ${s.manual_species ? `<span class="badge manual">Relabeled</span>` : ''}
            </span>
          </div>
        </div>
        <div class="cbody">
          <div class="card-top">
            <div class="sp-name">${s.effective_species}${s.false_positive ? ' (FP)' : ''}</div>
            <span class="conf-chip">${pct(s.fused_confidence)}</span>
          </div>
          <div class="meta">
            <span>${fmtTime(s.ts)}</span>
            ${behaviorChip(s) || (s.audio_confirmed ? `<span style="color:#86efac">Heard ${s.audio_source || 'BirdNET'}</span>` : `<span>${s.frames_voted}f</span>`)}
          </div>
          ${needsConfirm ? `<div class="cfoot"><button class="btn sm primary" data-verify="${s.id}">Confirm ✓</button><button class="btn sm" data-fp="${s.id}">Not a bird</button></div>` : ''}
        </div>
      </div>`;
  }).join('');

  grid.querySelectorAll('.card[data-sid]').forEach(el => {
    el.onclick = ev => {
      if (ev.target.closest('button')) return;
      openModal(Number(el.dataset.sid));
    };
  });
  grid.querySelectorAll('[data-verify]').forEach(el => {
    el.onclick = async ev => {
      ev.stopPropagation();
      try {
        await api(`api/sightings/${el.dataset.verify}`, {
          method: 'PATCH', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ verified: true, false_positive: false })
        });
        await loadAll(true);
      } catch (e) { showErr(e.message); }
    };
  });
  grid.querySelectorAll('[data-fp]').forEach(el => {
    el.onclick = async ev => {
      ev.stopPropagation();
      try {
        await api(`api/sightings/${el.dataset.fp}`, {
          method: 'PATCH', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ false_positive: true })
        });
        await loadAll(true);
      } catch (e) { showErr(e.message); }
    };
  });
}

let deleteArmed = false;
let deleteTimer = null;

function resetDeleteArm() {
  deleteArmed = false;
  if (deleteTimer) { clearTimeout(deleteTimer); deleteTimer = null; }
  $('mDelete').textContent = 'Delete';
}

const ICO_PLAY = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>`;
const ICO_PAUSE = `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>`;
const ICO_MUTED = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;
const ICO_SOUND = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;

function fmtVidSec(sec) {
  if (!isFinite(sec) || sec < 0) return '0:00';
  const s = Math.floor(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

let activeVideo = null;
let seekingVid = false;

function detachVideo() {
  if (activeVideo) {
    try { activeVideo.pause(); activeVideo.removeAttribute('src'); activeVideo.load(); } catch {}
    activeVideo = null;
  }
  $('mVidBar').classList.remove('show');
}

function bindVideoBar(v) {
  activeVideo = v;
  const bar = $('mVidBar');
  const playBtn = $('mVidPlay');
  const muteBtn = $('mVidMute');
  const seek = $('mVidSeek');
  const timeEl = $('mVidTime');
  bar.classList.add('show');

  const syncPlay = () => { playBtn.innerHTML = v.paused ? ICO_PLAY : ICO_PAUSE; };
  const syncMute = () => { muteBtn.innerHTML = v.muted ? ICO_MUTED : ICO_SOUND; };
  const syncTime = () => {
    const dur = isFinite(v.duration) && v.duration > 0 ? v.duration : 0;
    const cur = isFinite(v.currentTime) ? v.currentTime : 0;
    timeEl.textContent = `${fmtVidSec(cur)} / ${fmtVidSec(dur)}`;
    if (!seekingVid && dur > 0) seek.value = String(Math.round((cur / dur) * 1000));
  };

  syncPlay();
  syncMute();
  seek.value = '0';
  timeEl.textContent = '0:00 / 0:00';

  v.addEventListener('play', syncPlay);
  v.addEventListener('pause', syncPlay);
  v.addEventListener('volumechange', syncMute);
  v.addEventListener('loadedmetadata', syncTime);
  v.addEventListener('timeupdate', syncTime);
  v.onclick = () => { if (v.paused) v.play().catch(() => {}); else v.pause(); };

  playBtn.onclick = () => { if (v.paused) v.play().catch(() => {}); else v.pause(); };
  muteBtn.onclick = () => { v.muted = !v.muted; syncMute(); };
  seek.oninput = () => {
    seekingVid = true;
    if (isFinite(v.duration) && v.duration > 0) v.currentTime = (Number(seek.value) / 1000) * v.duration;
    syncTime();
  };
  seek.onchange = () => { seekingVid = false; };
  $('mVidFs').onclick = () => {
    if (v.requestFullscreen) v.requestFullscreen().catch(() => {});
    else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
  };
  v.play().catch(() => {});
}

function showModalMedia(s, mode) {
  const stage = $('mMediaStage');
  detachVideo();
  $('mMediaTabs').querySelectorAll('button').forEach(b => b.classList.toggle('active', b.dataset.mm === mode));
  if ((mode === 'clip_crop' && s.clip_crop_path) || (mode === 'clip' && s.clip_path)) {
    const src = mode === 'clip_crop' ? s.clip_crop_path : s.clip_path;
    stage.innerHTML = `<video src="media/${src}" autoplay loop muted playsinline webkit-playsinline preload="auto"></video>`;
    const v = stage.querySelector('video');
    if (v) bindVideoBar(v);
  } else if (s.crop_path) {
    stage.innerHTML = `<img src="media/${s.crop_path}" decoding="async"/>`;
  } else {
    stage.innerHTML = '';
  }
}

function openModal(sid) {
  const s = state.sightings.find(x => x.id === sid);
  if (!s) return;
  if (!state.speciesLoaded) loadSpecies().catch(() => {});
  state.activeSighting = s;
  resetDeleteArm();
  $('mManageFold').classList.remove('open');
  $('mDetailsFold').classList.remove('open');
  $('mManageToggle').classList.remove('active');
  $('mDetailsToggle').classList.remove('active');

  $('mTitle').textContent = s.effective_species + (s.false_positive ? ' (FP)' : '');
  $('mConf').textContent = pct(s.fused_confidence);
  const behHtml = fmtBehavior(s) ? `<span class="beh-chip ${s.behavior || ''}">${fmtBehavior(s)}</span>` : '';
  $('mSub').innerHTML = `<span>${s.zone_name || 'Porch'}</span><span>·</span><span>${fmtTime(s.ts)}</span>${behHtml}${s.audio_confirmed ? `<span class="pill ok" style="padding:1px 7px;font-size:11px">Audio ✓</span>` : ''}`;

  const modes = [];
  if (s.clip_crop_path) modes.push(['clip_crop', 'Close-up Video']);
  if (s.clip_path) modes.push(['clip', 'Full Video']);
  if (s.crop_path) modes.push(['crop', 'Close-up Frame']);
  $('mMediaTabs').innerHTML = modes.map(([k, lbl]) => `<button type="button" data-mm="${k}">${lbl}</button>`).join('');
  $('mMediaTabs').style.gridTemplateColumns = `repeat(${Math.max(1, modes.length)}, minmax(0, 1fr))`;
  $('mMediaTabs').style.display = modes.length > 1 ? 'grid' : 'none';
  $('mMediaTabs').querySelectorAll('button').forEach(b => b.onclick = () => showModalMedia(s, b.dataset.mm));
  showModalMedia(s, modes[0] ? modes[0][0] : 'crop');

  $('mConfirmRow').style.display = (!s.verified && !s.false_positive) ? 'flex' : 'none';
  $('mTechMeta').textContent = `${fmtTimeFull(s.ts)} · Visual ${pct(s.visual_confidence)} · YOLO ${pct(s.yolo_confidence)} · ${s.frames_voted} frames`;

  const al = $('mAudioLine');
  if (s.audio_confirmed) {
    al.textContent = `Heard: ${s.audio_species} (${pct(s.audio_confidence)}) on ${s.audio_source || 'BirdNET-Go'} (Δ${s.audio_delta_s ?? 0}s)`;
    al.style.display = 'block';
  } else {
    al.style.display = 'none';
  }

  const top3 = (s.visual_top || []).slice(0, 3);
  $('mTop3').innerHTML = top3.map(t => `<div class="top3-row"><span>${t.common_name}</span><span>${pct(t.score)}</span></div>`).join('');

  $('mSpeciesInput').value = s.manual_species || s.species || '';
  $('mToggleFp').textContent = s.false_positive ? 'Unmark FP' : 'Not a bird';
  $('detailModal').classList.add('open');
}

function closeModal() {
  resetDeleteArm();
  detachVideo();
  $('detailModal').classList.remove('open');
  $('mMediaStage').innerHTML = '';
}
$('mClose').onclick = closeModal;
$('detailModal').onclick = e => { if (e.target.id === 'detailModal') closeModal(); };
$('mManageToggle').onclick = () => {
  $('mDetailsFold').classList.remove('open');
  $('mDetailsToggle').classList.remove('active');
  const open = $('mManageFold').classList.toggle('open');
  $('mManageToggle').classList.toggle('active', open);
  if (!open) resetDeleteArm();
};
$('mDetailsToggle').onclick = () => {
  $('mManageFold').classList.remove('open');
  $('mManageToggle').classList.remove('active');
  resetDeleteArm();
  const open = $('mDetailsFold').classList.toggle('open');
  $('mDetailsToggle').classList.toggle('active', open);
};
$('mSaveLabel').onclick = async () => {
  if (!state.activeSighting) return;
  try {
    await api(`api/sightings/${state.activeSighting.id}`, {
      method: 'PATCH', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ manual_species: $('mSpeciesInput').value.trim(), verified: true, false_positive: false })
    });
    closeModal();
    await loadAll(true);
  } catch (e) { showErr(e.message); }
};
$('mConfirm').onclick = async () => {
  if (!state.activeSighting) return;
  try {
    await api(`api/sightings/${state.activeSighting.id}`, {
      method: 'PATCH', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ verified: true, false_positive: false })
    });
    closeModal();
    await loadAll(true);
  } catch (e) { showErr(e.message); }
};
$('mToggleFp').onclick = async () => {
  if (!state.activeSighting) return;
  try {
    await api(`api/sightings/${state.activeSighting.id}`, {
      method: 'PATCH', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ false_positive: !state.activeSighting.false_positive })
    });
    closeModal();
    await loadAll(true);
  } catch (e) { showErr(e.message); }
};
$('mDelete').onclick = async () => {
  if (!state.activeSighting) return;
  if (!deleteArmed) {
    deleteArmed = true;
    $('mDelete').textContent = 'Confirm?';
    deleteTimer = setTimeout(resetDeleteArm, 3500);
    return;
  }
  resetDeleteArm();
  try {
    await api(`api/sightings/${state.activeSighting.id}`, { method: 'DELETE' });
    closeModal();
    await loadAll(true);
  } catch (e) { showErr(e.message); }
};

// ---------------- Nest ROI Canvas Editor (Touch + Mouse Pointer Events) ----------------
function loadLiveFrame(fresh = false) {
  const img = $('liveImg');
  img.onload = () => drawZones();
  img.src = `api/live.jpg?preview=1&${fresh ? 'fresh=1&' : ''}t=${Date.now()}`;
}

function zoneHandles(z, w, h) {
  const x1 = (z.x1 / 100) * w, y1 = (z.y1 / 100) * h;
  const x2 = (z.x2 / 100) * w, y2 = (z.y2 / 100) * h;
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  return [
    { id:'nw', x:x1, y:y1, cur:'nwse-resize' },
    { id:'n',  x:mx, y:y1, cur:'ns-resize' },
    { id:'ne', x:x2, y:y1, cur:'nesw-resize' },
    { id:'e',  x:x2, y:my, cur:'ew-resize' },
    { id:'se', x:x2, y:y2, cur:'nwse-resize' },
    { id:'s',  x:mx, y:y2, cur:'ns-resize' },
    { id:'sw', x:x1, y:y2, cur:'nesw-resize' },
    { id:'w',  x:x1, y:my, cur:'ew-resize' },
  ];
}

function hitTestZones(px, py, w, h, hitRadius = 10) {
  const order = [];
  if (state.selectedZone >= 0 && state.selectedZone < state.zones.length) order.push(state.selectedZone);
  for (let i = state.zones.length - 1; i >= 0; i--) if (i !== state.selectedZone) order.push(i);

  for (const idx of order) {
    const hs = zoneHandles(state.zones[idx], w, h);
    for (const hd of hs) {
      if (Math.hypot(px - hd.x, py - hd.y) <= hitRadius) return { type: 'resize', idx, handle: hd.id, cur: hd.cur };
    }
  }
  for (const idx of order) {
    const z = state.zones[idx];
    const x1 = (z.x1 / 100) * w, y1 = (z.y1 / 100) * h;
    const x2 = (z.x2 / 100) * w, y2 = (z.y2 / 100) * h;
    if (px >= x1 && px <= x2 && py >= y1 && py <= y2) return { type: 'move', idx, cur: 'move' };
  }
  return { type: 'draw', cur: 'crosshair' };
}

function drawZones(previewRect = null) {
  const img = $('liveImg');
  const cv = $('roiCanvas');
  const cw = Math.round(img.clientWidth || 0);
  const ch = Math.round(img.clientHeight || 0);
  if (!cw || !ch) return;
  if (cv.width !== cw) cv.width = cw;
  if (cv.height !== ch) cv.height = ch;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);

  const drawOne = (z, idx, dashed = false) => {
    const x = (z.x1 / 100) * cv.width;
    const y = (z.y1 / 100) * cv.height;
    const w = ((z.x2 - z.x1) / 100) * cv.width;
    const h = ((z.y2 - z.y1) / 100) * cv.height;
    const isEx = z.kind === 'exclude';
    const isSel = idx === state.selectedZone;
    ctx.save();
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.fillStyle = isEx ? (isSel ? 'rgba(239,68,68,0.28)' : 'rgba(239,68,68,0.16)') : (isSel ? 'rgba(34,197,94,0.26)' : 'rgba(34,197,94,0.14)');
    ctx.strokeStyle = isSel ? '#38bdf8' : (isEx ? '#ef4444' : '#22c55e');
    ctx.lineWidth = z.enabled === false ? 1 : (isSel ? 3 : 2);
    if (z.enabled === false) ctx.globalAlpha = 0.35;
    ctx.fillRect(x, y, w, h);
    ctx.strokeRect(x, y, w, h);
    ctx.font = 'bold 12px system-ui';
    const label = z.name || z.id;
    const tw = ctx.measureText(label).width + 10;
    ctx.fillStyle = isSel ? '#0284c7' : (isEx ? 'rgba(239,68,68,0.9)' : 'rgba(22,163,74,0.9)');
    ctx.fillRect(x, Math.max(0, y - 20), tw, 19);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, x + 5, Math.max(13, y - 6));

    if (!dashed && idx >= 0) {
      const hs = zoneHandles(z, cv.width, cv.height);
      for (const hd of hs) {
        if (!isSel && hd.id.length === 1) continue;
        const r = isSel ? 5.5 : 3.5;
        ctx.fillStyle = isSel ? '#ffffff' : 'rgba(255,255,255,0.75)';
        ctx.strokeStyle = isSel ? '#0284c7' : (isEx ? '#b91c1c' : '#15803d');
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.rect(hd.x - r, hd.y - r, r * 2, r * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.restore();
  };

  state.zones.forEach((z, idx) => drawOne(z, idx));
  if (previewRect) drawOne(previewRect, -1, true);
}

const roiCanvas = $('roiCanvas');
roiCanvas.addEventListener('pointerdown', e => {
  e.preventDefault();
  try { roiCanvas.setPointerCapture(e.pointerId); } catch {}
  const r = roiCanvas.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  const hitR = e.pointerType === 'touch' ? 20 : 10;
  const hit = hitTestZones(px, py, r.width, r.height, hitR);
  const pctX = Math.max(0, Math.min(100, (px / r.width) * 100));
  const pctY = Math.max(0, Math.min(100, (py / r.height) * 100));
  if (hit.type === 'resize' || hit.type === 'move') {
    state.selectedZone = hit.idx;
    const z = state.zones[hit.idx];
    state.dragOp = { ...hit, pointerId: e.pointerId, startX: pctX, startY: pctY, orig: { x1: z.x1, y1: z.y1, x2: z.x2, y2: z.y2 } };
    renderZoneList();
    drawZones();
  } else {
    state.selectedZone = -1;
    state.dragOp = { type: 'draw', pointerId: e.pointerId, startX: pctX, startY: pctY };
    renderZoneList();
  }
});

roiCanvas.addEventListener('pointermove', e => {
  const r = roiCanvas.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  const pctX = Math.max(0, Math.min(100, (px / r.width) * 100));
  const pctY = Math.max(0, Math.min(100, (py / r.height) * 100));

  if (!state.dragOp) {
    if (e.pointerType !== 'touch') {
      roiCanvas.style.cursor = hitTestZones(px, py, r.width, r.height, 10).cur;
    }
    return;
  }
  e.preventDefault();
  const op = state.dragOp;
  if (op.type === 'draw') {
    drawZones({
      name: 'New Zone', kind: $('drawKind').value,
      x1: Math.min(op.startX, pctX), y1: Math.min(op.startY, pctY),
      x2: Math.max(op.startX, pctX), y2: Math.max(op.startY, pctY),
      enabled: true,
    });
    return;
  }
  const z = state.zones[op.idx];
  const o = op.orig;
  if (op.type === 'move') {
    const w = o.x2 - o.x1, h = o.y2 - o.y1;
    let dx = pctX - op.startX, dy = pctY - op.startY;
    dx = Math.max(-o.x1, Math.min(100 - o.x2, dx));
    dy = Math.max(-o.y1, Math.min(100 - o.y2, dy));
    z.x1 = +(o.x1 + dx).toFixed(1); z.x2 = +(o.x1 + dx + w).toFixed(1);
    z.y1 = +(o.y1 + dy).toFixed(1); z.y2 = +(o.y1 + dy + h).toFixed(1);
  } else if (op.type === 'resize') {
    let { x1, y1, x2, y2 } = o;
    if (op.handle.includes('w')) x1 = Math.min(x2 - 2, pctX);
    if (op.handle.includes('e')) x2 = Math.max(x1 + 2, pctX);
    if (op.handle.includes('n')) y1 = Math.min(y2 - 2, pctY);
    if (op.handle.includes('s')) y2 = Math.max(y1 + 2, pctY);
    z.x1 = +x1.toFixed(1); z.y1 = +y1.toFixed(1); z.x2 = +x2.toFixed(1); z.y2 = +y2.toFixed(1);
  }
  state.zonesDirty = true;
  drawZones();
});

function finishDrag(e) {
  if (!state.dragOp) return;
  const op = state.dragOp;
  state.dragOp = null;
  try { roiCanvas.releasePointerCapture(e.pointerId); } catch {}
  if (op.type === 'draw') {
    const r = roiCanvas.getBoundingClientRect();
    const pctX = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
    const pctY = Math.max(0, Math.min(100, ((e.clientY - r.top) / r.height) * 100));
    const x1 = Math.min(op.startX, pctX), y1 = Math.min(op.startY, pctY);
    const x2 = Math.max(op.startX, pctX), y2 = Math.max(op.startY, pctY);
    if (x2 - x1 > 2 && y2 - y1 > 2) {
      const kind = $('drawKind').value;
      const idx = state.zones.length + 1;
      state.zones.push({
        id: `${kind}_${idx}_${Date.now() % 1000}`,
        name: kind === 'exclude' ? `Exclude ${idx}` : `Nest ${idx}`,
        kind, x1: +x1.toFixed(1), y1: +y1.toFixed(1), x2: +x2.toFixed(1), y2: +y2.toFixed(1),
        enabled: true,
      });
      state.selectedZone = state.zones.length - 1;
      state.zonesDirty = true;
      renderZoneList();
      drawZones();
      return;
    }
  }
  drawZones();
}
roiCanvas.addEventListener('pointerup', finishDrag);
roiCanvas.addEventListener('pointercancel', finishDrag);

function renderZoneList() {
  const el = $('zoneList');
  el.innerHTML = state.zones.map((z, idx) => `
    <div class="zone-item" data-zcard="${idx}" style="${idx===state.selectedZone?'border-color:var(--accent);background:#172740':''}">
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
        <button class="btn sm danger" data-zdel="${idx}">Remove</button>
      </div>
    </div>`).join('');
  el.querySelectorAll('[data-zcard]').forEach(card => card.onclick = ev => {
    if (ev.target.tagName === 'BUTTON') return;
    state.selectedZone = Number(card.dataset.zcard);
    drawZones();
    el.querySelectorAll('[data-zcard]').forEach(c => {
      const sel = Number(c.dataset.zcard) === state.selectedZone;
      c.style.borderColor = sel ? 'var(--accent)' : '';
      c.style.background = sel ? '#172740' : '';
    });
  });
  el.querySelectorAll('[data-zname]').forEach(i => i.oninput = () => { state.zones[i.dataset.zname].name = i.value; state.zonesDirty = true; drawZones(); });
  el.querySelectorAll('[data-zkind]').forEach(s => s.onchange = () => { state.zones[s.dataset.zkind].kind = s.value; state.zonesDirty = true; drawZones(); });
  el.querySelectorAll('[data-zen]').forEach(c => c.onchange = () => { state.zones[c.dataset.zen].enabled = c.checked; state.zonesDirty = true; drawZones(); });
  el.querySelectorAll('[data-zdel]').forEach(b => b.onclick = () => {
    const idx = Number(b.dataset.zdel);
    state.zones.splice(idx, 1);
    if (state.selectedZone === idx) state.selectedZone = -1;
    else if (state.selectedZone > idx) state.selectedZone--;
    state.zonesDirty = true;
    renderZoneList(); drawZones();
  });
}

$('btnReloadLive').onclick = () => loadLiveFrame(true);
$('btnSaveZones').onclick = async () => {
  try {
    await api('api/zones', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ zones: state.zones }) });
    state.zonesDirty = false;
    state.sigZones = '';
    $('zoneMsg').textContent = 'Saved — worker & HA MQTT zones updated!';
    setTimeout(() => $('zoneMsg').textContent = '', 3500);
    await loadOverview();
  } catch (e) { showErr(e.message); }
};

// ---------------- Species & Audio ----------------
async function loadSpecies() {
  const [sp, st] = await Promise.all([api('api/species'), api('api/stats')]);
  state.species = sp.species || [];
  state.speciesLoaded = true;
  const enCnt = state.species.filter(s => s.enabled).length;
  $('chkCount').textContent = `${enCnt} / ${state.species.length}`;
  $('valChecklist').textContent = `${enCnt} spp`;
  $('speciesDatalist').innerHTML = state.species.map(s => `<option value="${s.common_name}">`).join('');

  $('speciesStatsBody').innerHTML = (st.species_breakdown || []).map(r => `
    <tr>
      <td><b>${r.sp}</b><div style="font-size:11px;color:var(--muted);font-style:italic">${r.sci||''}</div></td>
      <td>${r.visits}</td><td>${r.visits_today}</td><td>${r.audio_matches}</td><td>${r.prototype_crops ? `${r.prototype_crops}` : '—'}</td><td>${pct(r.max_conf)}</td>
    </tr>`).join('') || '<tr><td colspan="6" style="color:var(--muted)">No sightings yet.</td></tr>';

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
      try {
        state.species[c.dataset.spen].enabled = c.checked;
        await api('api/species', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ species: state.species }) });
        const en = state.species.filter(s => s.enabled).length;
        $('chkCount').textContent = `${en} / ${state.species.length}`;
        $('valChecklist').textContent = `${en} spp`;
      } catch (e) { showErr(e.message); }
    };
  });
}

$('btnAddSpecies').onclick = async () => {
  const c = $('addCommon').value.trim();
  const sc = $('addSci').value.trim();
  if (!c) return;
  try {
    state.species.unshift({ common_name: c, scientific_name: sc, source: 'user', enabled: true, audio_count: 0 });
    await api('api/species', { method: 'PUT', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ species: state.species }) });
    $('addCommon').value = ''; $('addSci').value = '';
    await loadSpecies();
  } catch (e) { showErr(e.message); }
};
$('btnSyncBirdnet').onclick = async () => {
  try {
    await api('api/species/sync', { method: 'POST' });
    await loadSpecies();
    await loadOverview();
  } catch (e) { showErr(e.message); }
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
      <td>${st.frames_checked ?? 0} checked · ${st.corrupt_skipped ?? 0} skipped · ${st.visits_uploaded ?? 0} visits${(st.prototype_crops || st.fp_crops) ? `<div style="font-size:11px;color:#86efac">Learned: ${st.prototype_species ?? 0} spp (${st.prototype_crops ?? 0} crops)${st.fp_crops ? ` · ${st.fp_crops} FP guards` : ''}</div>` : ''}</td>
      <td><button class="btn sm danger" data-wdel="${w.id}">Remove</button></td>
    </tr>`;
  }).join('') || '<tr><td colspan="6" style="color:var(--muted)">No workers paired yet.</td></tr>';
  $('workerBody').querySelectorAll('[data-wdel]').forEach(b => {
    b.onclick = async () => {
      if (!confirm('Remove worker?')) return;
      try {
        await api(`api/workers/${b.dataset.wdel}`, { method: 'DELETE' });
        await loadOverview();
      } catch (e) { showErr(e.message); }
    };
  });
}

$('btnPair').onclick = async () => {
  try {
    const res = await api('api/workers/pair', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ name: 'GPU Worker' }) });
    $('pairCmd').textContent = res.install_command;
    $('pairBox').style.display = 'block';
  } catch (e) { showErr(e.message); }
};
$('btnRefresh').onclick = () => loadAll(true);
$('btnRetryErr').onclick = () => loadAll(true);
$('btnRefreshAudio').onclick = () => loadAudio().catch(e => showErr(e.message));
$('btnRefreshWorkers').onclick = () => loadOverview().catch(e => showErr(e.message));
$('fZone').onchange = () => loadSightings(true).catch(e => showErr(e.message));
$('fSpecies').onchange = () => loadSightings(true).catch(e => showErr(e.message));
$('fShowFp').onchange = () => loadSightings(true).catch(e => showErr(e.message));
window.addEventListener('resize', () => {
  if (state.activeTab === 'settings' && state.settingsSection === 'zones') drawZones();
});

async function loadAll(force = false) {
  if (state.busyPoll) return;
  state.busyPoll = true;
  try {
    const res = await Promise.allSettled([loadOverview(), loadSightings(force)]);
    const failed = res.find(r => r.status === 'rejected');
    if (failed) showErr(failed.reason?.message || 'Failed to load data');
  } finally {
    state.busyPoll = false;
  }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) loadAll(false);
});

syncChrome();
loadAll(true);
setInterval(() => {
  if (!document.hidden) loadAll(false);
}, 15000);
