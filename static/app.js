(() => {
  'use strict';

  /* ============================================================
   * Konstanta
   * ============================================================ */
  const TIMES = [-60, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60];
  const FIRST_FUTURE = 6; // indeks T+10
  const LEVELS = {
    '-1': { label: 'Data aktual belum tersedia', short: 'N/A' },
    '0': { label: 'Tidak hujan', short: 'Tidak' },
    '1': { label: 'Hujan ringan', short: 'Ringan' },
    '2': { label: 'Hujan lebat', short: 'Lebat' },
  };
  // Warna seri grafik dibaca dari token CSS agar ikut tema terang/gelap.
  const cPred = () => cssVar('--c-pred');
  const cAct = () => cssVar('--c-act');
  const cCnn = () => cssVar('--c-cnn');
  const STORE_SEL = 'prosada.selected';
  const STORE_THEME = 'prosada.theme';
  const STORE_ALGO = 'prosada.algo';
  const WEATHER_TTL = 5 * 60 * 1000;

  /* ============================================================
   * State
   * ============================================================ */
  const state = {
    meta: null,
    geojson: null,
    result: null,
    times: [],
    mode: 'pred',            // 'pred' | 'actual'
    tIndex: FIRST_FUTURE,
    selected: new Set(),
    activeTab: 'map',
    loading: false,
    emptyMsg: 'Memuat data…',
    reqId: 0,
    rtToken: 0,
    evalToken: 0,
    playing: false,
    timer: null,
    map: null,
    geoLayer: null,
    trendCharts: [],
    rtCharts: [],
    weatherCache: new Map(),
    algo: null,
    algos: [],
    evals: {},
    evalView: 'anfis',     // 'anfis' | 'cnn_lstm' | 'compare'
    evalData: 'test',      // 'test' | 'all'
    evalCharts: [],
    evalTimer: null,
    bases: null,
  };

  /* ============================================================
   * Helper
   * ============================================================ */
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const icon = (name) => `<svg class="ic"><use href="#i-${name}"/></svg>`;
  const pad = (n) => String(n).padStart(2, '0');
  const fmtT = (t) => `T${t > 0 ? '+' : '-'}${Math.abs(t)}`;
  const fmtDate = (iso) => iso.split('-').reverse().join('/');
  const slug = (s) => String(s).replace(/[^a-z0-9]/gi, '-');
  const levelKey = (l) => (l < 0 ? 'na' : String(l));

  function dateAt(t) {
    const r = state.result;
    const d = new Date(`${r.date}T${r.time}:00`);
    d.setMinutes(d.getMinutes() + t);
    return d;
  }
  const clockAt = (t) => { const d = dateAt(t); return `${pad(d.getHours())}:${pad(d.getMinutes())}`; };
  const stampAt = (t) => {
    const d = dateAt(t);
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  };

  // ---------------------------------------------------------------------------------------------
  // Sumber data. STATIC_MODE = true: semua hasil dibaca dari berkas JSON di /data (dibuat oleh
  // `python build_static.py`), tanpa server Python. Ubah ke false untuk memakai API FastAPI (`python main.py`).
  // ---------------------------------------------------------------------------------------------
  const STATIC_MODE = true;
  const OPEN_METEO_URL = 'https://api.open-meteo.com/v1/forecast';
  const KAB_COORDS = {
    Sidoarjo: [-7.45, 112.72], Banyuwangi: [-8.22, 114.37], Batu: [-7.87, 112.52],
    Probolinggo: [-7.75, 113.22], Sumenep: [-7.02, 113.87], Malang: [-7.98, 112.63],
    Kediri: [-7.82, 112.02], Pasuruan: [-7.65, 112.90], Tuban: [-6.90, 112.05], Lumajang: [-7.92, 112.96],
  };
  const WEATHER_TTL_MS = 300000;
  const staticCache = new Map();
  const weatherCache = new Map();

  async function getJson(url) {
    if (staticCache.has(url)) return staticCache.get(url);
    let res;
    try {
      res = await fetch(url);
    } catch (e) {
      throw new Error('Tidak dapat memuat data. Periksa koneksi internet Anda lalu muat ulang halaman.');
    }
    if (!res.ok) throw new Error(res.status === 404 ? 'Data untuk pilihan ini tidak tersedia.' : `Gagal memuat data (${res.status}).`);
    const data = await res.json();
    staticCache.set(url, data);
    return data;
  }

  async function apiWeather(kab) {
    if (!Object.prototype.hasOwnProperty.call(KAB_COORDS, kab)) throw new Error(`Koordinat untuk '${kab}' tidak tersedia.`);
    const hit = weatherCache.get(kab);
    if (hit && Date.now() - hit.t < WEATHER_TTL_MS) return hit.v;
    const [lat, lon] = KAB_COORDS[kab];
    const q = new URLSearchParams({
      latitude: lat, longitude: lon,
      current: 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code',
      hourly: 'precipitation,temperature_2m,relative_humidity_2m', forecast_hours: 12,
      timezone: 'Asia/Jakarta', wind_speed_unit: 'kmh',
    });
    let data;
    try {
      const res = await fetch(`${OPEN_METEO_URL}?${q}`);
      if (!res.ok) throw new Error('bad status');
      data = await res.json();
    } catch (e) {
      throw new Error('Gagal mengambil data dari Open-Meteo. Coba lagi nanti.');
    }
    const cur = data.current || {}, hourly = data.hourly || {};
    const payload = {
      kab, updated: cur.time,
      current: { temperature: cur.temperature_2m, humidity: cur.relative_humidity_2m, precipitation: cur.precipitation, wind: cur.wind_speed_10m, code: cur.weather_code },
      hourly: { time: hourly.time || [], precipitation: hourly.precipitation || [], temperature: hourly.temperature_2m || [], humidity: hourly.relative_humidity_2m || [] },
    };
    weatherCache.set(kab, { t: Date.now(), v: payload });
    return payload;
  }

  async function apiStatic(path, params = {}) {
    const isId = (v, re) => typeof v === 'string' && re.test(v);
    switch (path) {
      case '/api/meta': return getJson('data/meta.json');
      case '/api/geojson': return getJson('data/geojson.json');
      case '/api/algorithms': return getJson('data/algorithms.json');
      case '/api/times': {
        const all = await getJson('data/times.json');
        return { date: params.date, times: all[params.date] || [] };
      }
      case '/api/predict': {
        const { date, time, algo } = params;
        if (!isId(date, /^\d{4}-\d{2}-\d{2}$/) || !isId(time, /^\d{2}:\d{2}$/)) throw new Error('Format tanggal/jam tidak valid.');
        if (!isId(algo, /^[a-z_]+$/)) throw new Error(`Algoritma '${algo}' tidak dikenal.`);
        let day;
        try { day = await getJson(`data/predict/${algo}/${date}.json`); }
        catch (e) { throw new Error('Tidak ada data untuk waktu yang dipilih.'); }
        if (!day[time]) throw new Error('Tidak ada data untuk waktu yang dipilih.');
        return day[time];
      }
      case '/api/evaluation': {
        const algo = params.algo || 'anfis';
        if (!isId(algo, /^[a-z_]+$/)) throw new Error(`Algoritma '${algo}' tidak dikenal.`);
        return getJson(`data/evaluation_${algo}.json`);
      }
      case '/api/weather': return apiWeather(params.kab);
      default: throw new Error('Permintaan tidak dikenal.');
    }
  }

  async function api(path, params) {
    if (STATIC_MODE) return apiStatic(path, params);
    const url = new URL(path, window.location.origin);
    if (params) Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
    let res;
    try {
      res = await fetch(url);
    } catch (e) {
      throw new Error('Tidak dapat terhubung ke server. Pastikan "python main.py" sedang berjalan.');
    }
    if (!res.ok) {
      let msg = `Kesalahan server (${res.status})`;
      try { const j = await res.json(); if (j.detail) msg = j.detail; } catch (e) { /* abaikan */ }
      throw new Error(msg);
    }
    return res.json();
  }

  function levelOf(name, t, mode = state.mode) {
    const st = state.result && state.result.stations[name];
    if (!st) return null;
    const v = st[mode === 'pred' ? 'pred' : 'actual'][String(t)];
    return v === undefined ? null : v;
  }
  function mmOf(name, t, mode = state.mode) {
    const st = state.result && state.result.stations[name];
    if (!st) return null;
    const v = st[mode === 'pred' ? 'mm_pred' : 'mm_actual'][String(t)];
    return v === undefined ? null : v;
  }
  function mmText(name, t, mode = state.mode) {
    const mm = mmOf(name, t, mode);
    if (mm === null) return '';
    const approx = mode === 'pred' && t > 0 ? '≈ ' : '';
    return `${approx}${mm.toFixed(1)} ${unitText()}`;
  }
  function unitText() { return (state.result && state.result.unit) || 'mm'; }
  const algoName = (id) => { const a = state.algos.find((x) => x.id === id); return a ? a.name : id; };
  function levelColor(l) {
    return cssVar(l === -1 ? '--lvl-na' : `--lvl${l}`);
  }

  function emptyState(title, text, button) {
    return `<div class="empty">
      <div class="empty-ic">${icon('pin')}</div>
      <h4>${esc(title)}</h4>
      <p>${esc(text)}</p>
      ${button ? `<button class="btn btn-primary" data-act="select-all">Pilih semua stasiun</button>` : ''}
    </div>`;
  }
  const emptySelect = (text) => emptyState('Belum ada kabupaten/kota dipilih',
    text || 'Pilih di panel kiri atau klik wilayah pada peta.', true);

  function download(filename, href) {
    const a = document.createElement('a');
    a.href = href; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
  }
  function downloadText(filename, text) {
    const blob = new Blob(['﻿' + text], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    download(filename, url);
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }
  const csvCell = (v) => {
    const s = v === null || v === undefined ? '' : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csvText = (l) => (l === -1 ? 'N/A' : LEVELS[String(l)].label);

  /* ============================================================
   * Tema
   * ============================================================ */
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem(STORE_THEME, theme); } catch (e) { /* abaikan */ }
    $('#btnTheme').innerHTML = icon(theme === 'dark' ? 'sun' : 'moon');
    $('#btnTheme').setAttribute('aria-label', theme === 'dark' ? 'Ganti ke tema terang' : 'Ganti ke tema gelap');
    if (state.map && state.bases) {
      const want = state.bases[theme === 'dark' ? 'Gelap' : 'Terang'];
      const other = state.bases[theme === 'dark' ? 'Terang' : 'Gelap'];
      if (state.map.hasLayer(other)) { state.map.removeLayer(other); want.addTo(state.map); }
    }
    refreshMap();
    renderStationList();
    renderActiveTab();
  }

  /* ============================================================
   * Banner & status
   * ============================================================ */
  function showBanner(type, msg) {
    const b = $('#banner');
    b.className = `banner ${type}`;
    b.textContent = msg;
  }
  function hideBanner() { $('#banner').className = 'banner hidden'; }
  function setApiStatus(kind, text) {
    const el = $('#apiStatus');
    el.className = `status-pill ${kind}`;
    $('span', el).textContent = text;
  }

  /* ============================================================
   * Peta
   * ============================================================ */
  function initMap() {
    const map = L.map('map', { minZoom: 6, maxZoom: 13, zoomSnap: 0.25 }).setView([-7.8, 112.5], 8);
    const bases = {
      'Terang': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Tiles © Esri', maxZoom: 16 }),
      'Gelap': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Tiles © Esri', maxZoom: 16 }),
      'Satelit': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Tiles © Esri', maxZoom: 18 }),
      'OpenStreetMap': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
        { attribution: '© OpenStreetMap contributors', maxZoom: 19 }),
      'Terrain': L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
        { attribution: '© OpenTopoMap, © OpenStreetMap contributors', subdomains: 'abc', maxZoom: 17 }),
    };
    state.bases = bases;
    (document.documentElement.getAttribute('data-theme') === 'dark' ? bases['Gelap'] : bases['Terang']).addTo(map);
    L.control.layers(bases, null, { position: 'topright', collapsed: true }).addTo(map);
    L.control.scale({ imperial: false }).addTo(map);

    // Tombol layar penuh
    const FsControl = L.Control.extend({
      options: { position: 'topleft' },
      onAdd() {
        const bar = L.DomUtil.create('div', 'leaflet-bar leaflet-control');
        const a = L.DomUtil.create('a', 'fs-btn', bar);
        a.href = '#'; a.title = 'Layar penuh'; a.setAttribute('role', 'button');
        a.innerHTML = icon('expand');
        L.DomEvent.disableClickPropagation(bar);
        L.DomEvent.on(a, 'click', (e) => {
          L.DomEvent.stop(e);
          const card = $('#mapCard');
          if (document.fullscreenElement) document.exitFullscreen();
          else if (card.requestFullscreen) card.requestFullscreen();
        });
        return bar;
      },
    });
    new FsControl().addTo(map);
    document.addEventListener('fullscreenchange', () => setTimeout(() => map.invalidateSize(), 120));

    // Legenda
    const legend = L.control({ position: 'bottomleft' });
    legend.onAdd = () => {
      const div = L.DomUtil.create('div', 'map-legend');
      div.innerHTML = `<button type="button" class="lg-title" aria-label="Tampilkan/sembunyikan legenda">Curah hujan <span class="lg-caret">▾</span></button>
        <div class="lg-body">
          <div><i class="sw sw0"></i> Tidak hujan</div>
          <div><i class="sw sw1"></i> Hujan ringan</div>
          <div><i class="sw sw2"></i> Hujan lebat</div>
          <div><i class="sw" style="background:var(--lvl-na)"></i> Data tidak tersedia</div>
          <div><i class="sw sw-none"></i> Tanpa stasiun AWS</div>
        </div>`;
      if (window.innerWidth < 960) div.classList.add('collapsed');
      L.DomEvent.disableClickPropagation(div);
      L.DomEvent.on($('.lg-title', div), 'click', (e) => {
        L.DomEvent.stop(e);
        div.classList.toggle('collapsed');
      });
      return div;
    };
    legend.addTo(map);

    state.geoLayer = L.geoJSON(state.geojson, {
      style: featureStyle,
      onEachFeature: (feature, layer) => {
        layer.bindTooltip('', { sticky: true, direction: 'top', className: 'map-tip' });
        layer.on({
          mouseover: (e) => { e.target.setStyle({ weight: 3 }); e.target.bringToFront(); },
          mouseout: (e) => e.target.setStyle(featureStyle(e.target.feature)),
          click: () => {
            const name = feature.properties.name;
            if (state.result && state.result.stations[name]) toggleKab(name);
            else if (!state.result && state.meta.kabs.includes(name)) toggleKab(name);
          },
        });
      },
    }).addTo(map);
    state.map = map;
    // Fokus ke daratan utama Jawa Timur + Madura (pulau terluar tidak ikut menentukan zoom awal)
    map.fitBounds([[-8.85, 110.9], [-6.8, 114.6]], { padding: [10, 10] });
  }

  function featureStyle(feature) {
    const name = feature.properties.name;
    const lvl = levelOf(name, TIMES[state.tIndex]);
    const selected = state.selected.has(name);
    const base = { color: selected ? cssVar('--sel') : cssVar('--map-line'), weight: selected ? 3 : 1, opacity: 1 };
    if (lvl === null) {
      return { ...base, fillColor: cssVar('--lvl-none'), fillOpacity: 0.08, dashArray: selected ? null : '4 3' };
    }
    return { ...base, fillColor: levelColor(lvl), fillOpacity: 0.78, dashArray: null };
  }

  function tipHtml(name) {
    const r = state.result;
    if (!r) return `<strong>${esc(name)}</strong>`;
    const st = r.stations[name];
    if (!st) return `<strong>${esc(name)}</strong><br><span class="muted">Tidak ada stasiun AWS</span>`;
    const t = TIMES[state.tIndex];
    const lvl = levelOf(name, t);
    const mm = mmText(name, t);
    return `<strong>${esc(name)}</strong> <span class="muted">· ${esc(st.station)}</span><br>${esc(LEVELS[String(lvl)].label)}${mm ? ' · ' + mm : ''}`;
  }

  function refreshMapStyles() {
    if (!state.geoLayer) return;
    state.geoLayer.eachLayer((l) => l.setStyle(featureStyle(l.feature)));
  }

  function refreshMap() {
    if (!state.geoLayer) return;
    state.geoLayer.eachLayer((l) => {
      l.setStyle(featureStyle(l.feature));
      l.setTooltipContent(tipHtml(l.feature.properties.name));
    });
    updateTimeline();
    updateOverlay();
  }

  function updateOverlay() {
    const ov = $('#mapOverlay');
    if (state.loading) {
      ov.innerHTML = `<div><span class="spin"></span><div>Memproses prediksi…</div></div>`;
      ov.classList.remove('hidden');
    } else if (!state.result) {
      ov.innerHTML = `<div>${esc(state.emptyMsg)}</div>`;
      ov.classList.remove('hidden');
    } else {
      ov.classList.add('hidden');
    }
  }

  function updateTimeline() {
    const t = TIMES[state.tIndex];
    const r = state.result;
    $('#tlTitle').textContent = `${fmtT(t)} menit`;
    $('#tlSub').textContent = r ? `${clockAt(t)} WIB` : '–';
    const badge = $('#tlBadge');
    if (t < 0) { badge.textContent = 'Observasi (input model)'; badge.className = 'badge obs'; }
    else if (state.mode === 'pred') { badge.textContent = `Prediksi ${r ? r.algo_name : 'model'}`; badge.className = 'badge'; }
    else { badge.textContent = 'Observasi aktual'; badge.className = 'badge obs'; }
    $$('#ticks span').forEach((el, i) => el.classList.toggle('on', i === state.tIndex));

    const box = $('#alertInline');
    if (!r) { box.innerHTML = ''; return; }
    const heavy = Object.keys(r.stations).filter((k) => levelOf(k, t) === 2).sort();
    const word = state.mode === 'pred' && t > 0 ? 'Potensi hujan lebat' : 'Hujan lebat';
    if (heavy.length) {
      box.innerHTML = `<div class="al warn">${icon('alert')}<span>${word} di <b>${esc(heavy.join(', '))}</b> pada ${fmtT(t)} menit</span></div>`;
    } else {
      box.innerHTML = `<div class="al ok">${icon('check')}<span>Tidak ada hujan lebat pada ${fmtT(t)} menit</span></div>`;
    }
  }

  function setT(i) {
    state.tIndex = i;
    $('#rngTime').value = String(i);
    refreshMap();
    renderStationList();
  }

  function startPlay() {
    if (!state.result) return;
    state.playing = true;
    $('#btnPlay').innerHTML = icon('pause');
    state.timer = setInterval(() => setT((state.tIndex + 1) % TIMES.length), 1000);
  }
  function stopPlay() {
    state.playing = false;
    clearInterval(state.timer);
    state.timer = null;
    $('#btnPlay').innerHTML = icon('play');
  }

  /* ============================================================
   * Pilihan kabupaten
   * ============================================================ */
  function saveSelection() {
    try { localStorage.setItem(STORE_SEL, JSON.stringify([...state.selected])); } catch (e) { /* abaikan */ }
  }
  function toggleKab(kab) {
    if (state.selected.has(kab)) state.selected.delete(kab); else state.selected.add(kab);
    onSelectionChanged();
  }
  function setSelection(kabs) {
    state.selected = new Set(kabs);
    onSelectionChanged();
  }
  function onSelectionChanged() {
    saveSelection();
    renderChips();
    refreshMapStyles();
    renderStationList();
    renderTable();
    renderExport();
    if (state.activeTab === 'trend') renderTrend();
    if (state.activeTab === 'rt') renderRealtime();
  }
  function renderChips() {
    if (!state.meta) return;
    $('#chips').innerHTML = state.meta.kabs.map((k) =>
      `<button class="chip" data-kab="${esc(k)}" aria-pressed="${state.selected.has(k)}">${esc(k)}</button>`).join('');
  }

  /* ============================================================
   * KPI
   * ============================================================ */
  function renderKpis() {
    const r = state.result;
    const set = (id, v) => { $(id).textContent = v; };
    const card = $('#kpiHeavyCard');
    card.classList.remove('danger', 'ok');
    if (!r) {
      set('#kpiTime', '–'); set('#kpiDate', 'Belum ada prediksi');
      set('#kpiAws', '–'); set('#kpiAwsSub', 'Stasiun terpantau');
      set('#kpiAcc', '–'); set('#kpiAccSub', '–');
      set('#kpiHeavy', '–'); set('#kpiHeavySub', '–');
      return;
    }
    const kabs = Object.keys(r.stations);
    set('#kpiTime', `${r.time} WIB`);
    set('#kpiDate', fmtDate(r.date));
    set('#kpiAws', String(kabs.length));
    set('#kpiAwsSub', 'Stasiun terpantau');
    set('#kpiAcc', r.accuracy === null ? 'N/A' : `${(r.accuracy * 100).toFixed(1)}%`);
    set('#kpiAccSub', r.evaluated ? `${r.algo_name} · ${r.evaluated} titik evaluasi` : 'Data aktual belum tersedia');
    const heavy = kabs.filter((k) => TIMES.slice(FIRST_FUTURE).some((t) => levelOf(k, t, 'pred') === 2)).sort();
    set('#kpiHeavy', String(heavy.length));
    if (heavy.length) {
      card.classList.add('danger');
      const shown = heavy.slice(0, 3).join(', ');
      set('#kpiHeavySub', heavy.length > 3 ? `${shown} +${heavy.length - 3}` : shown);
    } else {
      card.classList.add('ok');
      set('#kpiHeavySub', 'Tidak ada dalam 60 menit ke depan');
    }
  }

  /* ============================================================
   * Daftar stasiun
   * ============================================================ */
  function renderStationList() {
    const box = $('#stationList');
    const r = state.result;
    if (!r) { box.innerHTML = `<div class="empty-mini">Belum ada hasil prediksi.</div>`; return; }
    const key = state.mode === 'pred' ? 'pred' : 'actual';
    const rows = Object.entries(r.stations).map(([kab, st]) => ({
      kab, st,
      peak: Math.max(...TIMES.slice(FIRST_FUTURE).map((t) => st.pred[String(t)])),
    })).sort((a, b) => b.peak - a.peak || a.kab.localeCompare(b.kab));

    box.innerHTML = rows.map(({ kab, st, peak }) => {
      const cells = TIMES.map((t, i) => {
        const l = st[key][String(t)];
        return `<i class="hc lvl${levelKey(l)}${i === state.tIndex ? ' now' : ''}${i === FIRST_FUTURE - 1 ? ' gap' : ''}" title="${fmtT(t)}: ${esc(LEVELS[String(l)].label)}"></i>`;
      }).join('');
      return `<button class="srow${state.selected.has(kab) ? ' sel' : ''}" data-kab="${esc(kab)}">
        <div class="srow-top">
          <span class="srow-name">${esc(kab)}<small>${esc(st.station)}</small></span>
          <span class="cell lvl${peak}">${LEVELS[String(peak)].short}</span>
        </div>
        <div class="strip">${cells}</div>
      </button>`;
    }).join('');
  }

  /* ============================================================
   * Tabel
   * ============================================================ */
  function renderTable() {
    const wrap = $('#tableWrap');
    const r = state.result;
    if (!r) { wrap.innerHTML = emptyState('Belum ada data', 'Jalankan prediksi terlebih dahulu.'); return; }
    const key = state.mode === 'pred' ? 'pred' : 'actual';
    const kabs = Object.keys(r.stations).sort((a, b) => a.localeCompare(b));
    const head1 = `<tr>
      <th rowspan="2" class="sticky">Kabupaten/Kota</th>
      <th rowspan="2">Stasiun</th>
      <th colspan="6" class="grp">Observasi (input model)</th>
      <th colspan="6" class="grp future future-start">${state.mode === 'pred' ? 'Prediksi model' : 'Data aktual'}</th>
    </tr>`;
    const head2 = `<tr>${TIMES.map((t, i) =>
      `<th class="${t > 0 ? 'future' : ''}${i === FIRST_FUTURE ? ' future-start' : ''}"><span>${fmtT(t)}</span><small>${clockAt(t)}</small></th>`).join('')}</tr>`;
    const body = kabs.map((kab) => {
      const st = r.stations[kab];
      const tds = TIMES.map((t, i) => {
        const l = st[key][String(t)];
        const mm = mmText(kab, t);
        return `<td class="${i === FIRST_FUTURE ? 'future-start' : ''}"><span class="cell lvl${levelKey(l)}" title="${esc(LEVELS[String(l)].label)}${mm ? ' · ' + mm : ''}">${LEVELS[String(l)].short}</span></td>`;
      }).join('');
      return `<tr class="${state.selected.has(kab) ? 'sel' : ''}"><td class="sticky">${esc(kab)}</td><td>${esc(st.station)}</td>${tds}</tr>`;
    }).join('');
    wrap.innerHTML = `<table class="data"><thead>${head1}${head2}</thead><tbody>${body}</tbody></table>`;
  }

  /* ============================================================
   * Grafik tren
   * ============================================================ */
  function destroyCharts(list) { list.forEach((c) => c.destroy()); list.length = 0; }

  function applyChartDefaults() {
    Chart.defaults.font.family = '"IBM Plex Sans", system-ui, sans-serif';
    Chart.defaults.color = cssVar('--muted');
    Chart.defaults.borderColor = cssVar('--border');
  }

  const nowLinePlugin = {
    id: 'nowLine',
    afterDraw(chart) {
      const x = chart.scales.x;
      if (!x) return;
      const { top, bottom } = chart.chartArea;
      const px = (x.getPixelForValue(FIRST_FUTURE - 1) + x.getPixelForValue(FIRST_FUTURE)) / 2;
      const ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = '#94a3b8';
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, top); ctx.lineTo(px, bottom); ctx.stroke();
      ctx.restore();
    },
  };
  const whiteBgPlugin = {
    id: 'whiteBg',
    beforeDraw(chart) {
      const ctx = chart.ctx;
      ctx.save();
      ctx.globalCompositeOperation = 'destination-over';
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, chart.width, chart.height);
      ctx.restore();
    },
  };

  function trendConfig(kab, forExport) {
    const r = state.result;
    const st = r.stations[kab];
    const labels = TIMES.map(fmtT);
    const pred = TIMES.map((t) => (st.mm_pred[String(t)] === undefined ? null : st.mm_pred[String(t)]));
    const act = TIMES.map((t, i) => (i < FIRST_FUTURE - 1 || st.mm_actual[String(t)] === undefined ? null : st.mm_actual[String(t)]));
    const options = {
      responsive: !forExport,
      maintainAspectRatio: false,
      animation: forExport ? false : undefined,
      devicePixelRatio: forExport ? 1 : undefined,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } },
        title: forExport ? { display: true, text: `Curah hujan ${kab} · ${r.algo_name} · ${fmtDate(r.date)} ${r.time} WIB`, font: { size: 15 } } : { display: false },
        tooltip: {
          callbacks: {
            label: (c) => {
              if (c.parsed.y === null) return `${c.dataset.label}: –`;
              const approx = c.datasetIndex === 0 && c.dataIndex >= FIRST_FUTURE ? ' (≈ kelas)' : '';
              return `${c.dataset.label}: ${c.parsed.y.toFixed(1)} ${unitText()}${approx}`;
            },
          },
        },
      },
      scales: {
        x: { grid: { display: false } },
        y: { beginAtZero: true, title: { display: true, text: `Curah hujan (${unitText()})` } },
      },
    };
    return {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Observasi / prediksi model', data: pred, borderColor: cPred(), backgroundColor: cPred(),
            pointRadius: 4, tension: 0,
            segment: { borderDash: (ctx) => (ctx.p0DataIndex >= FIRST_FUTURE - 1 ? [6, 4] : undefined) },
          },
          {
            label: 'Aktual', data: act, borderColor: cAct(), backgroundColor: cAct(),
            pointStyle: 'rectRot', pointRadius: 5, tension: 0, spanGaps: false,
          },
        ],
      },
      options,
      plugins: forExport ? [nowLinePlugin, whiteBgPlugin] : [nowLinePlugin],
    };
  }

  function chartPng(kab) {
    const canvas = document.createElement('canvas');
    canvas.width = 1000; canvas.height = 520;
    const prevColor = Chart.defaults.color;
    const prevBorder = Chart.defaults.borderColor;
    Chart.defaults.color = '#475569';
    Chart.defaults.borderColor = '#e2e8f0';
    const chart = new Chart(canvas, trendConfig(kab, true));
    const url = chart.toBase64Image('image/png', 1);
    chart.destroy();
    Chart.defaults.color = prevColor;
    Chart.defaults.borderColor = prevBorder;
    return url;
  }

  function renderTrend() {
    destroyCharts(state.trendCharts);
    const grid = $('#trendGrid');
    const r = state.result;
    if (!r) { grid.innerHTML = emptyState('Belum ada data', 'Jalankan prediksi terlebih dahulu.'); return; }
    const kabs = [...state.selected].filter((k) => r.stations[k]).sort();
    if (!kabs.length) { grid.innerHTML = `<div class="card" style="grid-column:1/-1">${emptySelect('Pilih kabupaten/kota untuk melihat grafik tren.')}</div>`; return; }
    applyChartDefaults();
    grid.innerHTML = kabs.map((kab, i) => `
      <article class="card chart-card">
        <header class="card-head">
          <div><h3>${esc(kab)}</h3><p class="muted">Stasiun ${esc(r.stations[kab].station)}</p></div>
          <button class="btn btn-ghost btn-sm" data-act="png" data-kab="${esc(kab)}">${icon('download')} PNG</button>
        </header>
        <div class="chart-box"><canvas id="trend-${i}"></canvas></div>
      </article>`).join('');
    kabs.forEach((kab, i) => {
      state.trendCharts.push(new Chart(document.getElementById(`trend-${i}`), trendConfig(kab, false)));
    });
  }

  /* ============================================================
   * Cuaca real-time
   * ============================================================ */
  function weatherText(code) {
    if (code === null || code === undefined) return '–';
    if (code === 0) return 'Cerah';
    if (code === 1) return 'Cerah berawan';
    if (code === 2) return 'Berawan sebagian';
    if (code === 3) return 'Mendung';
    if (code === 45 || code === 48) return 'Berkabut';
    if (code >= 51 && code <= 57) return 'Gerimis';
    if (code === 61) return 'Hujan ringan';
    if (code === 63) return 'Hujan sedang';
    if (code === 65) return 'Hujan lebat';
    if (code === 66 || code === 67) return 'Hujan beku';
    if (code === 80) return 'Hujan lokal ringan';
    if (code === 81) return 'Hujan lokal sedang';
    if (code === 82) return 'Hujan lokal lebat';
    if (code >= 95) return 'Badai petir';
    return `Kode cuaca ${code}`;
  }

  async function getWeather(kab, force) {
    const cached = state.weatherCache.get(kab);
    if (!force && cached && Date.now() - cached.ts < WEATHER_TTL) return cached.data;
    const data = await api('/api/weather', { kab });
    state.weatherCache.set(kab, { ts: Date.now(), data });
    return data;
  }

  function fillRtCard(kab, d) {
    const el = document.getElementById(`rt-${slug(kab)}`);
    if (!el) return;
    const c = d.current || {};
    const h = d.hourly || {};
    const labels = (h.time || []).map((s) => String(s).slice(-5));
    const val = (v, unit) => (v === null || v === undefined ? '–' : `${v}${unit}`);
    const idP = `rtp-${slug(kab)}`;
    const idT = `rtt-${slug(kab)}`;
    el.innerHTML = `
      <div class="rt-head">
        <div><h3>${esc(kab)}</h3><p class="muted">${esc(weatherText(c.code))}${d.updated ? ' · ' + esc(String(d.updated).replace('T', ' ')) + ' WIB' : ''}</p></div>
      </div>
      <div class="rt-metrics">
        <div class="rt-metric"><span>Suhu</span><strong>${val(c.temperature, '°C')}</strong></div>
        <div class="rt-metric"><span>Curah hujan</span><strong>${val(c.precipitation, ' mm')}</strong></div>
        <div class="rt-metric"><span>Angin</span><strong>${val(c.wind, ' km/j')}</strong></div>
        <div class="rt-metric"><span>Kelembapan</span><strong>${val(c.humidity, '%')}</strong></div>
      </div>
      <div class="rt-charts">
        <div><h4>Curah hujan 12 jam ke depan (mm)</h4><div class="chart-box"><canvas id="${idP}"></canvas></div></div>
        <div><h4>Suhu &amp; kelembapan 12 jam ke depan</h4><div class="chart-box"><canvas id="${idT}"></canvas></div></div>
      </div>`;
    applyChartDefaults();
    state.rtCharts.push(new Chart(document.getElementById(idP), {
      type: 'bar',
      data: { labels, datasets: [{ label: 'Curah hujan (mm)', data: h.precipitation || [], backgroundColor: cPred(), borderRadius: 2 }] },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { grid: { display: false } }, y: { beginAtZero: true } } },
    }));
    state.rtCharts.push(new Chart(document.getElementById(idT), {
      type: 'line',
      data: {
        labels,
        datasets: [
          { label: 'Suhu (°C)', data: h.temperature || [], borderColor: cAct(), backgroundColor: cAct(), yAxisID: 'y', tension: 0.3, pointRadius: 2 },
          { label: 'Kelembapan (%)', data: h.humidity || [], borderColor: cCnn(), backgroundColor: cCnn(), yAxisID: 'y1', tension: 0.3, pointRadius: 2 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } },
        scales: { x: { grid: { display: false } }, y: { position: 'left' }, y1: { position: 'right', grid: { drawOnChartArea: false } } },
      },
    }));
  }

  async function renderRealtime(force) {
    destroyCharts(state.rtCharts);
    const grid = $('#rtGrid');
    const kabs = [...state.selected].sort();
    if (!kabs.length) {
      grid.innerHTML = `<div class="card">${emptySelect('Pilih satu atau lebih kabupaten/kota untuk melihat cuaca terkini.')}</div>`;
      return;
    }
    const token = ++state.rtToken;
    grid.innerHTML = kabs.map((kab) => `<article class="card rt-card" id="rt-${slug(kab)}"><div class="rt-head"><h3>${esc(kab)}</h3></div><div class="skeleton"></div></article>`).join('');
    await Promise.all(kabs.map(async (kab) => {
      try {
        const d = await getWeather(kab, force);
        if (token !== state.rtToken) return;
        fillRtCard(kab, d);
      } catch (e) {
        if (token !== state.rtToken) return;
        const el = document.getElementById(`rt-${slug(kab)}`);
        if (el) el.innerHTML = `<div class="rt-head"><h3>${esc(kab)}</h3></div><div class="banner error" style="margin:0">${esc(e.message)}</div>`;
      }
    }));
  }

  /* ============================================================
   * Export
   * ============================================================ */
  function fileTag() { return `${state.result.algo}_${state.result.date.replace(/-/g, '')}_${state.result.time.replace(':', '')}`; }

  function csvWide(kind) {
    const r = state.result;
    const key = kind === 'pred' ? 'pred' : 'actual';
    const head = ['Kabupaten', 'Stasiun', ...TIMES.map((t) => `${fmtT(t)} menit`)];
    const rows = Object.entries(r.stations).sort(([a], [b]) => a.localeCompare(b))
      .map(([kab, st]) => [kab, st.station, ...TIMES.map((t) => csvText(st[key][String(t)]))]);
    return [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\n');
  }

  function csvLong() {
    const r = state.result;
    const head = ['algoritma', 'kabupaten', 'stasiun', 'waktu_target', 'offset_menit', 'waktu', 'kategori_prediksi', 'level_prediksi', 'mm_prediksi', 'kategori_aktual', 'level_aktual', 'mm_aktual'];
    const rows = [];
    Object.entries(r.stations).sort(([a], [b]) => a.localeCompare(b)).forEach(([kab, st]) => {
      TIMES.forEach((t) => {
        const k = String(t);
        rows.push([r.algo_name, kab, st.station, `${r.date} ${r.time}`, t, stampAt(t),
          csvText(st.pred[k]), st.pred[k], st.mm_pred[k],
          csvText(st.actual[k]), st.actual[k], st.mm_actual[k]]);
      });
    });
    return [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\n');
  }

  function renderExport() {
    const box = $('#exportBox');
    const r = state.result;
    if (!r) { box.innerHTML = `<div class="card export-card wide">${emptyState('Belum ada data', 'Jalankan prediksi terlebih dahulu.')}</div>`; return; }
    const kabs = [...state.selected].filter((k) => r.stations[k]).sort();
    box.innerHTML = `
      <div class="card export-card">
        <h3>Prediksi (CSV)</h3>
        <p>Kategori hujan per kabupaten untuk T−60 hingga T+60 menit (${esc(r.algo_name)}).</p>
        <button class="btn btn-primary" data-act="csv-pred">${icon('download')} Unduh CSV</button>
      </div>
      <div class="card export-card">
        <h3>Data aktual (CSV)</h3>
        <p>Kategori hujan hasil pengamatan; "N/A" jika data belum tersedia.</p>
        <button class="btn btn-primary" data-act="csv-act">${icon('download')} Unduh CSV</button>
      </div>
      <div class="card export-card">
        <h3>Data lengkap (CSV)</h3>
        <p>Format panjang: prediksi, aktual, dan nilai mm per waktu — siap dianalisis.</p>
        <button class="btn btn-primary" data-act="csv-long">${icon('download')} Unduh CSV</button>
      </div>
      <div class="card export-card wide">
        <h3>Grafik tren (PNG)</h3>
        ${kabs.length
          ? `<div class="png-list">${kabs.map((k) => `<button class="btn btn-ghost btn-sm" data-act="png" data-kab="${esc(k)}">${icon('download')} ${esc(k)}</button>`).join('')}</div>`
          : `<p>Pilih kabupaten/kota untuk mengunduh grafiknya.</p><div><button class="btn btn-ghost btn-sm" data-act="select-all">Pilih semua stasiun</button></div>`}
      </div>`;
  }

  /* ============================================================
   * Render gabungan
   * ============================================================ */
  function renderActiveTab() {
    if (state.activeTab === 'trend') renderTrend();
    else if (state.activeTab === 'rt') renderRealtime();
    else if (state.activeTab === 'eval') renderEval();
  }

  function renderAll() {
    renderKpis();
    refreshMap();
    renderStationList();
    renderTable();
    renderExport();
    renderActiveTab();
    $('#btnPlay').disabled = !state.result;
  }

  function setMode(mode) {
    state.mode = mode;
    $$('.seg[data-seg="mode"] button').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
    refreshMap();
    renderStationList();
    renderTable();
  }

  function switchTab(name) {
    state.activeTab = name;
    $$('.tab').forEach((t) => {
      const on = t.dataset.tab === name;
      t.classList.toggle('active', on);
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
    });
    $$('.tabpanel').forEach((p) => p.classList.toggle('hidden', p.id !== `tab-${name}`));
    if (name !== 'map') stopPlay();
    if (name !== 'eval') { clearTimeout(state.evalTimer); destroyCharts(state.evalCharts); }
    if (name === 'map' && state.map) setTimeout(() => state.map.invalidateSize(), 60);
    renderActiveTab();
  }

  /* ============================================================
   * Waktu & prediksi
   * ============================================================ */
  function setLoading(on) {
    state.loading = on;
    const btn = $('#btnPredict');
    btn.disabled = on;
    $('.spin', btn).classList.toggle('hidden', !on);
    $('.btn-label', btn).textContent = on ? 'Memproses…' : 'Jalankan prediksi';
    $('#kpis').classList.toggle('is-loading', on);
    updateOverlay();
  }

  function populateTimes(times) {
    const sel = $('#selTime');
    const prev = sel.value;
    state.times = times;
    sel.innerHTML = times.map((t) => `<option value="${t}">${t}</option>`).join('');
    if (times.length) {
      sel.value = times.includes(prev) ? prev : (times.includes('12:00') ? '12:00' : times[times.length - 1]);
    }
    $('#timeHint').textContent = times.length
      ? `${times.length} waktu tersedia (${times[0]} – ${times[times.length - 1]})`
      : 'Tidak ada data pada tanggal ini.';
    updateStepButtons();
  }

  function updateStepButtons() {
    const i = state.times.indexOf($('#selTime').value);
    $('#btnPrev').disabled = i <= 0;
    $('#btnNext').disabled = i < 0 || i >= state.times.length - 1;
  }

  function stepTime(delta) {
    const sel = $('#selTime');
    const i = state.times.indexOf(sel.value) + delta;
    if (i < 0 || i >= state.times.length) return;
    sel.value = state.times[i];
    updateStepButtons();
    runPrediction();
  }

  async function runPrediction() {
    const date = $('#inpDate').value;
    const time = $('#selTime').value;
    if (!date || !time) return;
    const id = ++state.reqId;
    setLoading(true);
    try {
      const r = await api('/api/predict', { date, time, algo: state.algo });
      if (id !== state.reqId) return;
      state.result = r;
      hideBanner();
      renderAll();
    } catch (e) {
      if (id !== state.reqId) return;
      state.result = null;
      state.emptyMsg = 'Prediksi tidak tersedia.';
      showBanner('error', e.message);
      renderAll();
    } finally {
      if (id === state.reqId) setLoading(false);
    }
  }

  async function onDateChange() {
    const date = $('#inpDate').value;
    if (!date) return;
    try {
      const data = await api('/api/times', { date });
      populateTimes(data.times);
      if (!data.times.length) {
        state.reqId++;
        state.result = null;
        state.emptyMsg = 'Tidak ada data untuk tanggal yang dipilih.';
        showBanner('info', 'Tidak ada data untuk tanggal yang dipilih. Pilih tanggal lain.');
        setLoading(false);
        renderAll();
        return;
      }
      runPrediction();
    } catch (e) {
      showBanner('error', e.message);
    }
  }

  /* ============================================================
   * Event
   * ============================================================ */
  function bindEvents() {
    $('#btnTheme').addEventListener('click', () => {
      applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
    });
    const openMenu = () => { $('#sidebar').classList.add('open'); $('#scrim').classList.add('show'); };
    const closeMenu = () => { $('#sidebar').classList.remove('open'); $('#scrim').classList.remove('show'); };
    $('#btnMenu').addEventListener('click', openMenu);
    $('#btnCloseMenu').addEventListener('click', closeMenu);
    $('#scrim').addEventListener('click', closeMenu);

    $('#inpDate').addEventListener('change', () => { onDateChange(); });
    $('#selTime').addEventListener('change', () => { updateStepButtons(); runPrediction(); });
    $('#btnPrev').addEventListener('click', () => stepTime(-1));
    $('#btnNext').addEventListener('click', () => stepTime(1));
    $('#btnPredict').addEventListener('click', () => { closeMenu(); runPrediction(); });

    $('#btnSelAll').addEventListener('click', () => setSelection(state.meta.kabs));
    $('#btnSelNone').addEventListener('click', () => setSelection([]));
    $('#algoList').addEventListener('click', (e) => {
      const b = e.target.closest('.algo');
      if (b) selectAlgo(b.dataset.algo);
    });
    $('#chips').addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (chip) toggleKab(chip.dataset.kab);
    });
    $('#stationList').addEventListener('click', (e) => {
      const row = e.target.closest('.srow');
      if (row) toggleKab(row.dataset.kab);
    });

    $$('.seg[data-seg="mode"]').forEach((seg) => seg.addEventListener('click', (e) => {
      const b = e.target.closest('button[data-mode]');
      if (b) setMode(b.dataset.mode);
    }));

    $('#rngTime').addEventListener('input', (e) => setT(Number(e.target.value)));
    $('#btnPlay').addEventListener('click', () => { if (state.playing) stopPlay(); else startPlay(); });

    $$('.tab').forEach((t) => {
      t.addEventListener('click', () => switchTab(t.dataset.tab));
      t.addEventListener('keydown', (e) => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
        const tabs = $$('.tab');
        const i = tabs.indexOf(t) + (e.key === 'ArrowRight' ? 1 : -1);
        const next = tabs[(i + tabs.length) % tabs.length];
        next.focus();
        switchTab(next.dataset.tab);
      });
    });

    // Aksi umum (tombol di dalam konten yang dirender dinamis)
    document.addEventListener('click', (e) => {
      const el = e.target.closest('[data-act]');
      if (!el) return;
      const act = el.dataset.act;
      if (act === 'select-all') setSelection(state.meta.kabs);
      else if (act === 'eval-view') { state.evalView = el.dataset.v; renderEval(); }
      else if (act === 'eval-data') { state.evalData = el.dataset.v; renderEval(); }
      else if (act === 'rt-refresh') renderRealtime(true);
      else if (!state.result) return;
      else if (act === 'csv-pred') downloadText(`prediksi_${fileTag()}.csv`, csvWide('pred'));
      else if (act === 'csv-act') downloadText(`aktual_${fileTag()}.csv`, csvWide('actual'));
      else if (act === 'csv-long') downloadText(`data_lengkap_${fileTag()}.csv`, csvLong());
      else if (act === 'png') download(`grafik_${el.dataset.kab}_${fileTag()}.png`, chartPng(el.dataset.kab));
    });
  }


  /* ============================================================
   * Pemilihan algoritma
   * ============================================================ */
  function renderAlgos() {
    const box = $('#algoList');
    if (!state.algos.length) { box.innerHTML = '<div class="empty-mini">Tidak ada algoritma.</div>'; return; }
    box.innerHTML = state.algos.map((a) => `
      <button class="algo${a.available ? '' : ' disabled'}" role="radio" aria-checked="${a.id === state.algo}"
        data-algo="${esc(a.id)}" ${a.available ? '' : 'aria-disabled="true"'}>
        <span class="algo-top"><span class="algo-name">${esc(a.name)}</span><span class="algo-kind">${esc(a.kind)}</span></span>
        <span class="algo-desc d">${esc(a.desc)}</span>
        ${a.available ? `<span class="algo-desc">Satuan: ${esc(a.unit)}</span>` : `<span class="algo-reason">${esc(a.reason || 'Belum tersedia')}</span>`}
      </button>`).join('');
  }

  function selectAlgo(id) {
    const a = state.algos.find((x) => x.id === id);
    if (!a || !a.available || id === state.algo) return;
    state.algo = id;
    try { localStorage.setItem(STORE_ALGO, id); } catch (e) { /* abaikan */ }
    renderAlgos();
    if (state.activeTab === 'eval' && state.evalView !== 'compare') state.evalView = id;
    if ($('#inpDate').value && $('#selTime').value) runPrediction(); else renderActiveTab();
  }

  /* ============================================================
   * Evaluasi 10 stasiun
   * ============================================================ */
  const f2 = (v) => (v === null || v === undefined ? '–' : v.toFixed(2));
  const pctText = (v) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(1)}%`);
  const heat = (v) => (v === null || v === undefined
    ? '<span class="heat">–</span>'
    : `<span class="heat" style="background:color-mix(in srgb, var(--lvl1) ${Math.round(Math.min(Math.max(v, 0), 1) * 62)}%, var(--surface-2))">${v.toFixed(2)}</span>`);

  function pickBlock(ev, station, view) {
    const src = station ? (ev.stations[station] || {}) : ev.overall;
    return src[view] || src.all || src.test || null;
  }

  async function fetchEval(algo) {
    const hit = state.evals[algo];
    if (hit && hit.status === 'done') return hit;
    try {
      const d = await api('/api/evaluation', { algo });
      state.evals[algo] = d.status === 'computing' ? { status: 'computing' } : { status: 'done', data: d };
    } catch (e) {
      state.evals[algo] = { status: 'error', message: e.message };
    }
    return state.evals[algo];
  }

  function evalSlot(algo) { return state.evals[algo]; }

  // Catatan metode yang panjang dilipat agar tidak memenuhi layar; pesan status tetap tampil.
  const fold = (html, label = 'Catatan metode') => `<details class="note"><summary>${label}</summary><p>${html}</p></details>`;

  function noteCard(title, text) {
    return `<div class="card ev-card"><h3>${esc(title)}</h3><p class="note">${esc(text)}</p></div>`;
  }

  async function renderEval() {
    const box = $('#evalBox');
    if (!state.meta) return;
    const avail = state.algos.filter((a) => a.available).map((a) => a.id);
    if (!avail.length) { box.innerHTML = emptyState('Belum ada algoritma', 'Siapkan model lalu muat ulang halaman.'); return; }
    if (state.evalView !== 'compare' && !avail.includes(state.evalView)) state.evalView = avail[0];
    const needs = state.evalView === 'compare' ? avail : [state.evalView];
    const token = ++state.evalToken;
    destroyCharts(state.evalCharts);
    clearTimeout(state.evalTimer);
    const bar = evalBar(avail);
    box.innerHTML = `<div class="ev">${bar}<div class="card ev-card"><p class="note"><span class="spin"></span> Memuat evaluasi…</p></div></div>`;
    await Promise.all(needs.map(fetchEval));
    if (token !== state.evalToken || state.activeTab !== 'eval') return;

    const slots = needs.map((a) => ({ id: a, slot: evalSlot(a) }));
    const waiting = slots.filter((x) => x.slot.status === 'computing');
    if (waiting.length) {
      state.evalTimer = setTimeout(() => { needs.forEach((a) => { if (state.evals[a] && state.evals[a].status === 'computing') delete state.evals[a]; }); renderEval(); }, 3000);
    }
    let body = '';
    slots.forEach(({ id, slot }) => {
      if (slot.status === 'error') body += noteCard(`${algoName(id)} belum bisa dievaluasi`, slot.message);
      else if (slot.status === 'computing') body += noteCard(`Menghitung evaluasi ${algoName(id)}`, 'Proses ini berjalan sekali di server (beberapa menit untuk seluruh data), lalu hasilnya disimpan. Halaman memperbarui sendiri.');
    });
    const ready = slots.filter((x) => x.slot.status === 'done').map((x) => ({ id: x.id, ev: x.slot.data }));
    const holder = document.createElement('div');
    holder.className = 'ev';
    holder.innerHTML = bar + body;
    if (state.evalView === 'compare') { if (ready.length === 2) evalCompare(holder, ready); else if (ready.length === 1) evalSingle(holder, ready[0]); }
    else if (ready.length) evalSingle(holder, ready[0]);
    box.innerHTML = '';
    box.appendChild(holder);
    drawEvalCharts(ready);
  }

  function evalBar(avail) {
    const views = avail.map((id) => `<button class="${state.evalView === id ? 'active' : ''}" data-act="eval-view" data-v="${esc(id)}">${esc(algoName(id))}</button>`);
    if (avail.length > 1) views.push(`<button class="${state.evalView === 'compare' ? 'active' : ''}" data-act="eval-view" data-v="compare">Bandingkan</button>`);
    const hasTest = !!(state.evals.anfis && state.evals.anfis.data && state.evals.anfis.data.overall.test);
    const data = `<div class="seg" role="group" aria-label="Data yang dinilai">
        <button class="${state.evalData === 'test' ? 'active' : ''}" data-act="eval-data" data-v="test">Data uji</button>
        <button class="${state.evalData === 'all' ? 'active' : ''}" data-act="eval-data" data-v="all">Seluruh data</button></div>`;
    return `<div class="ev-bar"><div class="seg" role="group" aria-label="Algoritma yang dievaluasi">${views.join('')}</div>${data}
      <p class="muted"></p></div>`;
  }

  function kpiCard(label, value, sub) {
    return `<article class="kpi"><span class="kpi-l">${esc(label)}</span><strong>${value}</strong><small>${sub}</small></article>`;
  }

  function evalSingle(host, { id, ev }) {
    const view = state.evalData;
    const o = pickBlock(ev, null, view);
    if (!o || !o.model || !o.model.n) { host.insertAdjacentHTML('beforeend', noteCard('Tidak ada data', 'Evaluasi belum memuat sampel untuk pilihan ini.')); return; }
    const m = o.model, b = o.persistence;
    const viewLabel = view === 'test' ? 'data uji' : 'seluruh data';
    host.insertAdjacentHTML('beforeend', `
      <div class="ev-kpis">
        ${kpiCard('Akurasi 3 kelas', pctText(m.accuracy), `baseline ${pctText(b.accuracy)}`)}
        ${kpiCard('CSI hujan', f2(m.wet.csi), `baseline ${f2(b.wet.csi)}`)}
        ${kpiCard('POD hujan', f2(m.wet.pod), `FAR ${f2(m.wet.far)}`)}
        ${kpiCard('CSI hujan lebat', f2(m.heavy.csi), `baseline ${f2(b.heavy.csi)}`)}
        ${kpiCard('Sampel', String(Math.round(m.n / 6)).replace(/\B(?=(\d{3})+(?!\d))/g, '.'), viewLabel)}
      </div>
      <div class="card ev-card">
        <h3>${esc(algoName(id))} di 10 stasiun</h3>
        ${fold(`${esc(ev.split || '')} ${esc(ev.label_def || '')} Baseline = mengulang kelas hujan terakhir yang teramati. Model baru berguna bila CSI-nya di atas baseline.`)}
        <div class="ev-table">${stationTable(ev, view)}</div>
      </div>
      <div class="ev-two">
        <div class="card ev-card"><h3>CSI hujan per stasiun</h3><div class="ev-chart"><canvas id="evBar"></canvas></div></div>
        <div class="card ev-card"><h3>Ketepatan menurut jarak waktu</h3><div class="ev-chart"><canvas id="evHor"></canvas></div></div>
      </div>
      <div class="card ev-card"><h3>Confusion Matrix (semua stasiun)</h3>${confusion(m.confusion)}</div>`);
    if (ev.loso) host.insertAdjacentHTML('beforeend', losoCard(ev));
    if (id === 'anfis') anfisExtras(host, ev);
  }

  function stationTable(ev, view) {
    const names = Object.keys(ev.stations).sort((a, b) => a.localeCompare(b));
    const row = (label, blk, cls) => {
      if (!blk || !blk.model || !blk.model.n) return `<tr class="${cls || ''}"><td>${esc(label)}</td><td class="na" colspan="9">Tidak ada data uji</td></tr>`;
      const m = blk.model, b = blk.persistence;
      const d = (m.wet.csi !== null && b.wet.csi !== null) ? m.wet.csi - b.wet.csi : null;
      return `<tr class="${cls || ''}"><td>${esc(label)}</td><td>${Math.round(m.n / 6)}</td><td>${pctText(m.accuracy)}</td>
        <td>${heat(m.wet.csi)}</td><td>${f2(m.wet.pod)}</td><td>${f2(m.wet.far)}</td><td>${f2(m.wet.bias)}</td>
        <td>${heat(m.heavy.csi)}</td><td>${f2(b.wet.csi)}</td>
        <td class="${d === null ? '' : d >= 0 ? 'delta-up' : 'delta-dn'}">${d === null ? '–' : (d >= 0 ? '+' : '') + d.toFixed(2)}</td></tr>`;
    };
    return `<table><thead><tr><th>Stasiun</th><th>Sampel</th><th>Akurasi</th><th>CSI hujan</th><th>POD</th><th>FAR</th><th>Bias</th>
      <th>CSI lebat</th><th>CSI baseline</th><th>Selisih</th></tr></thead><tbody>
      ${names.map((n) => row(n, pickBlock(ev, n, view))).join('')}
      ${row('Semua stasiun', pickBlock(ev, null, view), 'tot')}</tbody></table>`;
  }

  function confusion(cm) {
    const names = ['Tidak hujan', 'Ringan', 'Lebat'];
    const rowTot = cm.map((r) => r.reduce((a, c) => a + c, 0));
    let h = '<div class="cm"><div class="h"></div>' + names.map((n) => `<div class="h">Prediksi ${n.toLowerCase()}</div>`).join('');
    cm.forEach((r, i) => {
      h += `<div class="h">Aktual ${names[i].toLowerCase()}</div>`;
      r.forEach((c, j) => {
        const p = rowTot[i] ? c / rowTot[i] : 0;
        h += `<div title="${(p * 100).toFixed(1)}% dari baris" style="background:color-mix(in srgb, var(${i === j ? '--lvl1' : '--lvl2'}) ${Math.round(p * 70)}%, var(--surface-2))">${c}</div>`;
      });
    });
    return h + '</div>';
  }

  function losoCard(ev) {
    const names = Object.keys(ev.loso).sort();
    const rows = names.map((n) => {
      const m = ev.loso[n].model;
      return m && m.n ? `<tr><td>${esc(n)}</td><td>${pctText(m.accuracy)}</td><td>${heat(m.wet.csi)}</td><td>${f2(m.wet.pod)}</td><td>${f2(m.wet.far)}</td><td>${heat(m.heavy.csi)}</td></tr>` : '';
    }).join('');
    return `<div class="card ev-card"><h3>Uji stasiun yang belum pernah dilihat</h3>
      ${fold('Model dilatih dari 9 stasiun lalu diuji pada 1 stasiun sisanya (leave-one-station-out). Ini ukuran seberapa baik model berlaku di lokasi baru.')}
      <div class="ev-table"><table><thead><tr><th>Stasiun diuji</th><th>Akurasi</th><th>CSI hujan</th><th>POD</th><th>FAR</th><th>CSI lebat</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
  }

  function anfisExtras(host, ev) {
    host.insertAdjacentHTML('beforeend', `
      <div class="card ev-card"><h3>Kurva pelatihan</h3>
        ${fold('Hybrid learning: konsekuen dihitung dengan least squares, fungsi keanggotaan dilatih dengan gradien. Pelatihan berhenti saat galat validasi tidak membaik.')}
        <div class="ev-chart"><canvas id="evHist"></canvas></div></div>
      <div class="card ev-card"><h3>Fungsi keanggotaan fuzzy</h3>
        ${fold('Garis putus-putus: awal. Garis tebal: setelah dilatih. Himpunan hujan dibuat tetap agar tetap bermakna meteorologis.')}
        <div class="mf-grid">${(ev.membership || []).map((v, i) => `<div class="mf-box"><h4>${esc(v.title)} ${v.tuned ? '' : '<span class="tag">tetap</span>'}</h4><div class="chart-box"><canvas id="evMf${i}"></canvas></div></div>`).join('')}</div></div>
      <div class="card ev-card"><h3>Aturan paling sering aktif</h3>
        <p class="note">${ev.n_rules || 243} aturan JIKA-MAKA. Berikut sepuluh aturan dengan dukungan data terbesar.</p>
        <div class="rules">${(ev.rules || []).map((r) => `<div class="rule"><span class="sup">Aktif pada ${(r.support * 100).toFixed(1)}% data</span>
          <span>JIKA ${r.if.map((c) => `${esc(c.var)} <b>${esc(c.set)}</b>`).join(' DAN ')}</span>
          <span>MAKA peluang hujan ${(r.p_wet[0] * 100).toFixed(0)}% (T+10) → ${(r.p_wet[5] * 100).toFixed(0)}% (T+60); peluang lebat ${(r.p_heavy[0] * 100).toFixed(0)}% → ${(r.p_heavy[5] * 100).toFixed(0)}%</span></div>`).join('')}</div></div>`);
  }

  function evalCompare(host, ready) {
    const A = ready.find((x) => x.id === 'anfis'), C = ready.find((x) => x.id === 'cnn_lstm');
    const va = state.evalData;
    const names = Object.keys(A.ev.stations).sort((a, b) => a.localeCompare(b));
    const one = (e, n, v) => { const b = pickBlock(e, n, v); return b && b.model && b.model.n ? b.model : null; };
    const row = (label, n, cls) => {
      const a = one(A.ev, n, va), c = one(C.ev, n, va);
      const d = a && c && a.wet.csi !== null && c.wet.csi !== null ? a.wet.csi - c.wet.csi : null;
      return `<tr class="${cls || ''}"><td>${esc(label)}</td>
        <td>${a ? pctText(a.accuracy) : '–'}</td><td>${a ? heat(a.wet.csi) : '–'}</td><td>${a ? heat(a.heavy.csi) : '–'}</td>
        <td>${c ? pctText(c.accuracy) : '–'}</td><td>${c ? heat(c.wet.csi) : '–'}</td><td>${c ? heat(c.heavy.csi) : '–'}</td>
        <td class="${d === null ? '' : d >= 0 ? 'delta-up' : 'delta-dn'}">${d === null ? '–' : (d >= 0 ? '+' : '') + d.toFixed(2)}</td></tr>`;
    };
    host.insertAdjacentHTML('beforeend', `
      <div class="card ev-card">
        <h3>ANFIS dan CNN-LSTM per stasiun</h3>
        ${fold(`Kedua algoritma dinilai dengan perlakuan yang sama: kelas dari <b>kenaikan hujan per 10 menit</b> (tidak hujan &lt; 0,2 mm, ringan 0,2–2,0 mm, lebat ≥ 2,0 mm), pembagian waktu yang sama per stasiun (80% awal untuk latih, 20% terakhir untuk uji, dengan jeda 12 langkah), ambang peluang dipilih pada validasi dengan cara yang sama, dan fungsi metrik yang sama. Gunakan <b>Data uji</b> untuk perbandingan yang jujur; <b>Seluruh data</b> memuat bagian yang sudah dilihat saat latihan sehingga lebih optimis. Δ CSI = ANFIS − CNN-LSTM. Data hanya 9 Nov–9 Des 2025 (satu bulan), jadi selisih kecil belum tentu nyata.`)}
        <div class="ev-table"><table><thead>
          <tr><th></th><th colspan="3" style="text-align:center">ANFIS (${va === 'test' ? 'data uji' : 'seluruh data'})</th><th colspan="3" style="text-align:center">CNN-LSTM (${va === 'test' ? 'data uji' : 'seluruh data'})</th><th></th></tr>
          <tr><th>Stasiun</th><th>Akurasi</th><th>CSI hujan</th><th>CSI lebat</th><th>Akurasi</th><th>CSI hujan</th><th>CSI lebat</th><th>Δ CSI hujan</th></tr></thead><tbody>
          ${names.map((n) => row(n, n)).join('')}${row('Semua stasiun', null, 'tot')}</tbody></table></div>
      </div>
      <div class="card ev-card"><h3>CSI hujan per stasiun</h3><div class="ev-chart"><canvas id="evCmp"></canvas></div></div>`);
  }

  function drawEvalCharts(ready) {
    applyChartDefaults();
    const grid = { color: cssVar('--border') };
    const mk = (id, cfg) => { const el = document.getElementById(id); if (el) state.evalCharts.push(new Chart(el, cfg)); };
    const primary = cPred(), grey = cssVar('--lvl-none');
    if (state.evalView === 'compare') {
      const A = ready.find((x) => x.id === 'anfis'), C = ready.find((x) => x.id === 'cnn_lstm');
      if (!A || !C) return;
      const names = Object.keys(A.ev.stations).sort((a, b) => a.localeCompare(b));
      const g = (e, n, v) => { const b = pickBlock(e, n, v); return b && b.model && b.model.n ? b.model.wet.csi : null; };
      mk('evCmp', { type: 'bar', data: { labels: names, datasets: [
        { label: 'ANFIS', data: names.map((n) => g(A.ev, n, state.evalData)), backgroundColor: primary, borderRadius: 3 },
        { label: 'CNN-LSTM', data: names.map((n) => g(C.ev, n, state.evalData)), backgroundColor: cCnn(), borderRadius: 3 }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false } }, y: { beginAtZero: true, max: 1, grid, title: { display: true, text: 'CSI hujan' } } }, plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } } } });
      return;
    }
    const r = ready[0];
    if (!r) return;
    const view = state.evalData;
    const names = Object.keys(r.ev.stations).sort((a, b) => a.localeCompare(b));
    const val = (n, k) => { const b = pickBlock(r.ev, n, view); return b && b.model && b.model.n ? (k === 'm' ? b.model.wet.csi : b.persistence.wet.csi) : null; };
    mk('evBar', { type: 'bar', data: { labels: names, datasets: [
      { label: algoName(r.id), data: names.map((n) => val(n, 'm')), backgroundColor: r.id === 'anfis' ? primary : cCnn(), borderRadius: 3 },
      { label: 'Baseline', data: names.map((n) => val(n, 'b')), backgroundColor: grey, borderRadius: 3 }] },
      options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false } }, y: { beginAtZero: true, max: 1, grid } }, plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } } } });
    const o = pickBlock(r.ev, null, view);
    if (o && o.horizon) {
      mk('evHor', { type: 'line', data: { labels: o.horizon.map((h) => `T+${h.t}`), datasets: [
        { label: 'CSI hujan', data: o.horizon.map((h) => h.csi_wet), borderColor: primary, backgroundColor: primary, tension: .25, pointRadius: 4 },
        { label: 'CSI hujan lebat', data: o.horizon.map((h) => h.csi_heavy), borderColor: cssVar('--lvl2'), backgroundColor: cssVar('--lvl2'), tension: .25, pointRadius: 4 },
        { label: 'Akurasi', data: o.horizon.map((h) => h.accuracy), borderColor: grey, backgroundColor: grey, borderDash: [5, 4], tension: .25, pointRadius: 3 }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false } }, y: { beginAtZero: true, max: 1, grid } }, plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } } } });
    }
    if (r.id === 'anfis') {
      const h = r.ev.history || [];
      mk('evHist', { type: 'line', data: { labels: h.map((x) => x.epoch), datasets: [
        { label: 'RMSE latih', data: h.map((x) => x.train_rmse), borderColor: primary, backgroundColor: primary, tension: .2, pointRadius: 2 },
        { label: 'RMSE validasi', data: h.map((x) => x.val_rmse), borderColor: cAct(), backgroundColor: cAct(), tension: .2, pointRadius: 2 }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false }, title: { display: true, text: 'Epoch' } }, y: { grid } }, plugins: { legend: { position: 'bottom', labels: { usePointStyle: true, boxWidth: 8 } } } } });
      const cols = [cssVar('--lvl1'), primary, cssVar('--lvl2')];
      (r.ev.membership || []).forEach((v, i) => {
        const ds = [];
        v.after.forEach((ys, k) => ds.push({ label: v.labels[k], data: ys, borderColor: cols[k], borderWidth: 2.2, pointRadius: 0, tension: .3 }));
        if (v.tuned) v.before.forEach((ys, k) => ds.push({ label: `${v.labels[k]} (awal)`, data: ys, borderColor: cols[k], borderWidth: 1, borderDash: [4, 3], pointRadius: 0, tension: .3 }));
        mk(`evMf${i}`, { type: 'line', data: { labels: v.x.map((q) => q.toFixed(2)), datasets: ds },
          options: { responsive: true, maintainAspectRatio: false, animation: false, scales: { x: { grid: { display: false }, ticks: { maxTicksLimit: 5 } }, y: { min: 0, max: 1, grid, ticks: { maxTicksLimit: 3 } } },
            plugins: { legend: { display: false }, tooltip: { enabled: false } } } });
      });
    }
  }

  /* ============================================================
   * Init
   * ============================================================ */
  function initSideToggle() {
    const btn = $('#btnSide'), KEY = 'prosada.side';
    const set = (hide) => {
      document.body.classList.toggle('side-hidden', hide);
      btn.setAttribute('aria-pressed', String(hide));
      btn.setAttribute('aria-label', hide ? 'Tampilkan panel kontrol' : 'Sembunyikan panel kontrol');
      try { localStorage.setItem(KEY, hide ? '1' : '0'); } catch (e) { /* abaikan */ }
      setTimeout(() => { window.dispatchEvent(new Event('resize')); if (state.map) state.map.invalidateSize(); }, 50);
    };
    btn.addEventListener('click', () => set(!document.body.classList.contains('side-hidden')));
    try { if (localStorage.getItem(KEY) === '1') set(true); } catch (e) { /* abaikan */ }
  }

  function buildTicks() {
    $('#ticks').innerHTML = TIMES.map((t) => `<span class="${t > 0 ? 'f' : ''}">${t > 0 ? '+' : ''}${t}</span>`).join('');
  }

  async function init() {
    buildTicks();
    initSideToggle();
    $('#btnPlay').innerHTML = icon('play');
    $('#btnPlay').disabled = true;
    applyChartDefaults();
    bindEvents();
    renderKpis();
    renderStationList();
    renderTable();
    renderExport();

    let theme = document.documentElement.getAttribute('data-theme') || 'light';
    $('#btnTheme').innerHTML = icon(theme === 'dark' ? 'sun' : 'moon');

    try {
      const [meta, geojson, algos] = await Promise.all([api('/api/meta'), api('/api/geojson'), api('/api/algorithms')]);
      state.meta = meta;
      state.geojson = geojson;
      state.algos = algos.algorithms;
      let pick = algos.default;
      try { const sv = localStorage.getItem(STORE_ALGO); if (sv && state.algos.some((a) => a.id === sv && a.available)) pick = sv; } catch (e) { /* abaikan */ }
      state.algo = pick;
      state.evalView = pick || 'anfis';
      renderAlgos();
      setApiStatus('ok', STATIC_MODE ? 'Data siap' : 'Server siap');
    } catch (e) {
      setApiStatus('err', STATIC_MODE ? 'Data gagal dimuat' : 'Server tidak terhubung');
      showBanner('error', e.message);
      state.emptyMsg = 'Tidak dapat memuat data.';
      updateOverlay();
      return;
    }

    // Pulihkan pilihan kabupaten terakhir
    try {
      const saved = JSON.parse(localStorage.getItem(STORE_SEL) || '[]');
      state.selected = new Set(saved.filter((k) => state.meta.kabs.includes(k)));
    } catch (e) { state.selected = new Set(); }

    renderChips();
    initMap();
    applyTheme(theme);

    const inp = $('#inpDate');
    if (!state.meta.max_date) {
      showBanner('info', 'Metadata tidak berisi tanggal.');
      state.emptyMsg = 'Tidak ada data.';
      updateOverlay();
      return;
    }
    inp.min = state.meta.min_date;
    inp.max = state.meta.max_date;
    inp.value = state.meta.max_date;
    state.emptyMsg = 'Memuat prediksi…';
    await onDateChange();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
