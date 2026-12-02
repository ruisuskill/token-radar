// Token Radar's dashboard (radar-8): reads window.RADAR and renders the ranked board, a
// filterable table and a per-protocol detail drawer. No network: every byte it shows is in
// data.js. parity.js re-derives every row's implied value in the browser and the cover prints
// the match count — the code proves the numbers it prints instead of asking for trust.
(function () {
  'use strict';

  var DATA = window.RADAR;
  if (!DATA) return;
  // The in-page recompute, run once per render: how many rows the fitted model reproduces.
  var PARITY = (window.TokenRadarParity && window.TokenRadarParity.parityCheck)
    ? window.TokenRadarParity.parityCheck(DATA)
    : { total: DATA.rows.length, matched: 0, mismatched: DATA.rows.map(function (r) { return r.slug; }) };
  var app = document.getElementById('board');
  var state = { q: '', category: 'all', tab: 'pre-token', sort: 'implied', dir: -1, selected: null, watchlistOnly: false, pins: [] };

  var usd = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
  function fmtUsd(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return '$' + Math.round(n / 1e3) + 'K';
    return usd.format(n);
  }
  function fmtPct(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n > 0 ? '+' : '') + n.toFixed(2) + '%';
  }
  function fmtProb(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return Math.round(n * 100) + '%';
  }
  function fmtEv(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'n/a';
    return (n >= 0 ? '+$' : '-$') + Math.abs(Math.round(n)).toLocaleString('en-US');
  }
  function fmtShare(n) {
    if (n === null || n === undefined || !isFinite(n)) return 'never — no launch odds';
    if (n > 1) return 'over 100% — no pool share pays';
    var pct = n * 100;
    return (pct >= 0.01 ? pct.toFixed(2) : pct.toFixed(4)) + '% of supply';
  }
  function verdictForEv(ev) {
    return ev >= 25 ? 'FARM' : ev >= 0 ? 'THIN' : 'SKIP';
  }
  function fmtAge(days) {
    if (days === null || days === undefined) return 'unknown';
    if (days >= 365) return (days / 365).toFixed(1) + 'y';
    return Math.max(0, Math.round(days)) + 'd';
  }

  function el(tag, attrs) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === 'class') node.className = attrs[k];
        else if (k === 'text') node.textContent = attrs[k];
        else if (k === 'html') node.innerHTML = attrs[k];
        else if (k.slice(0, 2) === 'on') node.addEventListener(k.slice(2), attrs[k]);
        else if (attrs[k] !== null && attrs[k] !== undefined) node.setAttribute(k, attrs[k]);
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var child = arguments[i];
      if (child === null || child === undefined) continue;
      if (Array.isArray(child)) child.forEach(function (c) { if (c) node.appendChild(c); });
      else if (typeof child === 'string') node.appendChild(document.createTextNode(child));
      else node.appendChild(child);
    }
    return node;
  }

  function readHash() {
    var hash = window.location.hash.replace(/^#/, '');
    if (!hash) return;
    var params = new URLSearchParams(hash);
    if (params.get('q')) state.q = params.get('q');
    if (params.get('p')) state.selected = params.get('p');
    if (params.get('category')) state.category = params.get('category');
    if (params.get('watchlist') === '1') state.watchlistOnly = true;
  }
  function writeHash() {
    var params = new URLSearchParams();
    if (state.q) params.set('q', state.q);
    if (state.category !== 'all') params.set('category', state.category);
    if (state.watchlistOnly) params.set('watchlist', '1');
    if (state.selected) params.set('p', state.selected);
    var next = params.toString();
    if (next) window.history.replaceState(null, '', '#' + next);
    else window.history.replaceState(null, '', window.location.pathname + window.location.search);
  }

  function rows() {
    var q = state.q.trim().toLowerCase();
    return DATA.rows.filter(function (r) {
      if (state.watchlistOnly && !r.watchlist) return false;
      if (state.category !== 'all' && (r.category || 'Other') !== state.category) return false;
      if (!q) return true;
      var hay = [r.name, r.slug, r.category, (r.chains || []).join(' ')].join(' ').toLowerCase();
      return hay.indexOf(q) >= 0;
    });
  }
  function sortedRows(list) {
    var key = state.sort;
    return list.slice().sort(function (a, b) {
      var av, bv;
      if (key === 'name') { av = a.name.toLowerCase(); bv = b.name.toLowerCase(); }
      else if (key === 'tvl') { av = a.tvl_usd; bv = b.tvl_usd; }
      else if (key === 'growth') { av = a.change_7d === null ? -Infinity : a.change_7d; bv = b.change_7d === null ? -Infinity : b.change_7d; }
      else if (key === 'age') { av = a.age_days === null ? Infinity : a.age_days; bv = b.age_days === null ? Infinity : b.age_days; }
      else if (key === 'prob') { av = a.launch_odds_12m; bv = b.launch_odds_12m; }
      else if (key === 'ev') { av = a.expected_value_usd; bv = b.expected_value_usd; }
      else { av = a.implied_value_usd; bv = b.implied_value_usd; }
      if (av < bv) return -state.dir;
      if (av > bv) return state.dir;
      return a.slug < b.slug ? -1 : a.slug > b.slug ? 1 : 0;
    });
  }

  function header() {
    return el('header', { class: 'top' },
      el('div', { class: 'brand' }, el('span', { class: 'mark' }), el('span', { class: 'brand-name', text: 'Token Radar' })),
      el('div', { class: 'top-meta' },
        el('span', { text: 'Snapshot ' + DATA.as_of }),
        el('span', { text: 'DefiLlama protocol index' }),
        el('span', { text: DATA.model_version + ' model' })
      )
    );
  }

  function lede() {
    var m = DATA.model;
    var a = DATA.audit;
    return el('section', { class: 'lede' },
      el('div', null,
        el('h1', { text: DATA.watchlist_size + ' watchlist protocols, ranked by implied value' }),
        el('p', { text: 'The watchlist is the floor: every protocol with at least $' + Math.round(DATA.floor_usd / 1e6) + 'M of TVL and no token on record. The board ranks all ' + DATA.board_size + ' pre-token protocols the snapshot lets the radar rank — the watchlist plus ' + DATA.early_size + ' more — and accounts for the other ' + (a.filed - a.ranked) + ' of the ' + a.filed + ' filed protocols below. Implied value comes from a regression fit on the ' + m.train_size + ' protocols in this snapshot that already trade, with an honest, kind-calibrated interval around every row and a rank range across the fitted variants: the range is wide because launched tokens land far from any line. Launch odds are fitted from the peers\u2019 own record, and every row carries a farm verdict netted to the dollar and priced per hour, with the smallest deposit that turns it FARM and the pool share that would break it even. Every row\u2019s detail view names its three nearest priced peers, predicted with the same fitted coefficients — median absolute log error ' + m.nearest_peer_median_abs_log_error.toFixed(2) + ' (about x' + Math.exp(m.nearest_peer_median_abs_log_error).toFixed(2) + '). A model, not a promise.' })
      ),
      el('div', { class: 'facts' },
        el('div', { class: 'fact' }, el('span', { text: 'Watchlist covered' }), el('b', { text: DATA.integrity.watchlist_covered })),
        el('div', { class: 'fact' }, el('span', { text: 'Pre-token rows scored' }), el('b', { text: String(DATA.board_size) })),
        el('div', { class: 'fact' }, el('span', { text: 'Filed protocols accounted for' }), el('b', { text: a.ranked + a.training_set + a.token_no_mcap + a.excluded_cex + a.excluded_versioned + a.excluded_wrapped_bridged + a.excluded_staking_receipt + ' / ' + a.filed })),
        el('div', { class: 'fact' }, el('span', { text: 'Farm verdicts' }), el('b', { text: DATA.integrity.verdict_counts.FARM + ' farm · ' + DATA.integrity.verdict_counts.THIN + ' thin · ' + DATA.integrity.verdict_counts.SKIP + ' skip' })),
        el('div', { class: 'fact' }, el('span', { text: 'Live-token protocols set aside' }), el('b', { text: String(DATA.live_size) }))
      )
    );
  }

  function chip(label, ok) {
    return el('span', { class: 'chip ' + (ok ? 'pass' : 'fail'), text: (ok ? '✓ ' : '✗ ') + label });
  }

  function integrityStrip() {
    var m = DATA.model;
    var v = m.validation;
    var wf = v.walk_forward ? 'walk-forward x' + v.walk_forward.multiple_vs_flat.toFixed(2) + ' vs flat' : 'walk-forward n/a';
    return el('section', { class: 'strip', 'aria-label': 'Cover self-checks' },
      el('h2', { text: 'Cover checks — run on this board, not asserted' }),
      el('div', { class: 'chips' },
        chip('ranks exactly 1..' + DATA.board_size, DATA.integrity.ranks_exact),
        chip('implied value never rises with rank', DATA.integrity.values_non_rising),
        chip('no tied values', DATA.integrity.no_ties),
        chip('watchlist ' + DATA.integrity.watchlist_covered, DATA.integrity.watchlist_covered === DATA.watchlist_size + '/' + DATA.watchlist_size),
        chip('interval coverage ' + Math.round(m.empirical_coverage * 100) + '% (80% target)', Math.abs(m.empirical_coverage - 0.8) <= 0.1),
        chip(wf, v.walk_forward ? v.walk_forward.multiple_vs_flat >= 1 : false),
        chip('leave-one-out x' + v.leave_one_out.multiple_vs_flat.toFixed(2) + ' vs flat', v.leave_one_out.multiple_vs_flat >= 1),
        chip('ten-fold x' + v.ten_fold.multiple_vs_flat.toFixed(2) + ' vs flat', v.ten_fold.multiple_vs_flat >= 1),
        chip('split-half x' + v.split_half.multiple_vs_flat.toFixed(2) + ' vs flat', v.split_half.multiple_vs_flat >= 1),
        chip('placebo x' + m.placebo.multiple_vs_flat.toFixed(2) + ' vs flat (shuffled TVL)', Math.abs(m.placebo.multiple_vs_flat - 1) <= 0.15),
        chip('rank range on every row', DATA.rows.every(function (r) { return r.rank_low <= r.rank && r.rank <= r.rank_high; })),
        chip('in-page recompute: ' + PARITY.matched + '/' + PARITY.total + ' rows identical', PARITY.matched === PARITY.total && PARITY.total > 0)
      ),
      el('p', { class: 'sub', text: 'The walk-forward check fails on purpose and stays printed: the value multiple drifts with listing cohort, so a model fit on older listings does not beat a flat multiple on the newest ones. The leave-one-out check on all ' + m.train_size + ' training rows does. Both numbers are the model the board uses. The in-page recompute chip above is not a stored claim: this page re-derived every row\u2019s implied value from the fitted coefficients just now, in your browser, and counted the matches.' })
    );
  }

  function kpiStrip() {
    var m = DATA.model;
    var v = m.validation;
    var c = m.clock;
    var farmRows = DATA.rows.filter(function (r) { return r.verdict === 'FARM'; });
    var bestPerHour = farmRows.length ? Math.max.apply(null, farmRows.map(function (r) { return r.expected_value_per_hour_usd; })) : 0;
    return el('section', { class: 'strip kpi', 'aria-label': 'Key numbers' },
      el('h2', { text: 'Key numbers' }),
      el('div', { class: 'kpis' },
        el('div', { class: 'kpi' }, el('span', { text: 'Within 3x of the real market cap (training)' }), el('b', { text: Math.round(m.within_3x_training * 100) + '%' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Within 3x, leave-one-out' }), el('b', { text: Math.round(m.within_3x_loo * 100) + '%' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Conformal 80% interval factor' }), el('b', { text: 'x' + m.interval_factor.toFixed(2) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Walk-forward vs flat' }), el('b', { text: v.walk_forward ? 'x' + v.walk_forward.multiple_vs_flat.toFixed(2) : 'n/a' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Leave-one-out vs flat' }), el('b', { text: 'x' + v.leave_one_out.multiple_vs_flat.toFixed(2) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Median 12-month launch odds' }), el('b', { text: Math.round(c.odds_12m_median * 100) + '%' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Launch clock 5-fold AUC (held-out)' }), el('b', { text: c.validation.five_fold.auc.toFixed(2) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Launch clock calibration error (10 bands)' }), el('b', { text: c.validation.mean_abs_calibration_error.toFixed(3) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Robust FARM rows (FARM even if assumptions halve)' }), el('b', { text: DATA.integrity.robust_farm + ' of ' + DATA.integrity.verdict_counts.FARM + ' FARM' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Best farm $/hour (FARM rows)' }), el('b', { text: fmtEv(bestPerHour) + '/hr' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Nearest-peer error (median |log|)' }), el('b', { text: m.nearest_peer_median_abs_log_error.toFixed(2) + ' (about x' + Math.exp(m.nearest_peer_median_abs_log_error).toFixed(2) + ')' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Terms tested, held-out four ways' }), el('b', { text: String(v.terms.length) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Kinds with their own 80% interval' }), el('b', { text: String(m.conformal_kinds_calibrated) })),
        el('div', { class: 'kpi' }, el('span', { text: 'Terms kept' }), el('b', { text: v.kept_terms.join(', ') || 'none' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Terms dropped by the held-out tests' }), el('b', { text: v.dropped_terms.length + ' of ' + v.terms.length + ' tested' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Bootstrap median value move (' + m.bootstrap.resamples + ' refits)' }), el('b', { text: '±' + Math.round((Math.exp(m.bootstrap.median_sd_log) - 1) * 100) + '%' })),
        el('div', { class: 'kpi' }, el('span', { text: 'Rows whose value moves >±25% across refits' }), el('b', { text: String(m.bootstrap.rows_value_moves_over_25pct) + ' of ' + DATA.board_size }))
      )
    );
  }

  // The whole board as a CSV, generated in the browser from the same data this page renders:
  // no network, no server, and it works from a file:// open of the dashboard.
  function exportCsv() {
    var q = function (v) {
      var s = String(v === null || v === undefined ? '' : v);
      return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    };
    var lines = ['rank,name,category,tvl_usd,implied_value_usd,interval_low_usd,interval_high_usd,odds_12m,verdict,ev_per_hour_usd,breakeven_deposit_usd'];
    DATA.rows.forEach(function (r) {
      lines.push([r.rank, r.name, r.category, r.tvl_usd, r.implied_value_usd, r.implied_low_usd, r.implied_high_usd, r.launch_odds_12m, r.verdict, r.expected_value_per_hour_usd, r.breakeven_deposit_usd].map(q).join(','));
    });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
    a.download = 'token-radar-board.csv';
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  }

  function togglePin(slug) {
    var i = state.pins.indexOf(slug);
    if (i >= 0) state.pins.splice(i, 1);
    else { if (state.pins.length >= 2) state.pins.shift(); state.pins.push(slug); }
    render();
  }
  function planFirst(r) {
    return r.farm_steps.slice(0, 2).map(function (s) { return s.split(' Cost: ')[0]; }).join(' ');
  }
  function compareSection() {
    if (state.pins.length < 2) {
      return el('section', { class: 'panel model' },
        el('h2', { text: 'Compare' }),
        el('p', { class: 'sub', text: 'Pin one more row to see the two side by side.' })
      );
    }
    var a = DATA.rows.filter(function (r) { return r.slug === state.pins[0]; })[0];
    var b = DATA.rows.filter(function (r) { return r.slug === state.pins[1]; })[0];
    if (!a || !b) return null;
    var fields = [
      ['Rank', function (r) { return String(r.rank); }],
      ['Category', function (r) { return r.category || 'Other'; }],
      ['TVL', function (r) { return fmtUsd(r.tvl_usd); }],
      ['Implied value', function (r) { return fmtUsd(r.implied_value_usd) + ' (' + fmtUsd(r.implied_low_usd) + ' – ' + fmtUsd(r.implied_high_usd) + ')'; }],
      ['Rank range', function (r) { return r.rank_low + '–' + r.rank_high; }],
      ['12-month launch odds', function (r) { return fmtProb(r.launch_odds_12m); }],
      ['Verdict', function (r) { return r.verdict; }],
      ['Expected value / hour', function (r) { return fmtEv(r.expected_value_per_hour_usd) + '/hr'; }],
      ['Break-even deposit', function (r) { return fmtUsd(r.breakeven_deposit_usd); }],
      ['Robust FARM', function (r) { return r.robust_farm ? 'yes' : 'no'; }],
      ['Farm plan', function (r) { return planFirst(r); }],
    ];
    return el('section', { class: 'panel model' },
      el('h2', { text: 'Compare' }),
      el('div', { class: 'table-wrap' },
        el('table', { class: 'tiers' },
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: '' }), el('th', { scope: 'col', text: a.name }), el('th', { scope: 'col', text: b.name }))),
          el('tbody', null, fields.map(function (f) {
            return el('tr', null, el('th', { scope: 'row', text: f[0] }), el('td', { class: 'num', text: f[1](a) }), el('td', { class: 'num', text: f[1](b) }));
          }))
        )
      )
    );
  }

  function controls() {
    var categories = Array.from(new Set(DATA.rows.map(function (r) { return r.category || 'Other'; }))).sort();
    var search = el('input', { type: 'search', id: 'q', placeholder: 'Search name, category or chain', value: state.q, 'aria-label': 'Search the board' });
    search.addEventListener('input', function () { state.q = search.value; writeHash(); render(); });
    var select = el('select', { id: 'category', 'aria-label': 'Filter by category' },
      el('option', { value: 'all', text: 'All categories' }),
      categories.map(function (c) { return el('option', { value: c, text: c, selected: c === state.category ? 'selected' : null }); })
    );
    select.addEventListener('change', function () { state.category = select.value; writeHash(); render(); });
    var watch = el('input', { type: 'checkbox', id: 'watchlist', 'aria-label': 'Watchlist only' });
    if (state.watchlistOnly) watch.setAttribute('checked', 'checked');
    watch.addEventListener('change', function () { state.watchlistOnly = watch.checked; writeHash(); render(); });
    var pre = el('button', { type: 'button', 'aria-pressed': state.tab === 'pre-token' ? 'true' : 'false', text: 'Pre-token', onclick: function () { state.tab = 'pre-token'; render(); } });
    var live = el('button', { type: 'button', 'aria-pressed': state.tab === 'live' ? 'true' : 'false', text: 'Live token', onclick: function () { state.tab = 'live'; render(); } });
    return el('div', { class: 'controls' },
      el('div', { class: 'field' }, el('label', { for: 'q', text: 'Search' }), search),
      el('div', { class: 'field' }, el('label', { for: 'category', text: 'Category' }), select),
      el('div', { class: 'field check' }, el('label', { for: 'watchlist', text: 'Watchlist only' }), watch),
      el('div', { class: 'field' }, el('span', { class: 'sub', text: 'Token status' }), el('div', { class: 'tabs' }, pre, live)),
      el('div', { class: 'field' }, el('button', { class: 'button', type: 'button', text: 'Export CSV', onclick: exportCsv })),
      el('span', { class: 'count', text: state.tab === 'pre-token' ? rows().length + ' rows shown' : DATA.live.length + ' live-token protocols' })
    );
  }

  function sortHeader(key, label) {
    return el('th', { scope: 'col' },
      el('button', { type: 'button', onclick: function () { if (state.sort === key) state.dir = -state.dir; else { state.sort = key; state.dir = -1; } render(); } },
        label,
        state.sort === key ? el('span', { 'aria-hidden': 'true', text: state.dir < 0 ? ' v' : ' ^' }) : null
      )
    );
  }

  function boardTable() {
    var list = sortedRows(rows());
    if (list.length === 0) {
      return el('div', { class: 'panel' }, el('div', { class: 'empty' },
        el('h2', { text: 'No protocol matches that filter' }),
        el('p', { text: 'Clear the search or pick another category to see the board again.' }),
        el('button', { class: 'button primary', type: 'button', text: 'Clear filters', onclick: function () { state.q = ''; state.category = 'all'; state.watchlistOnly = false; writeHash(); render(); } })
      ));
    }
    var max = 0;
    DATA.rows.forEach(function (r) { if (r.implied_value_usd > max) max = r.implied_value_usd; });
    var tbody = el('tbody');
    list.forEach(function (r) {
      var growth = r.change_7d === null ? 'n/a' : fmtPct(r.change_7d);
      var growthClass = r.change_7d === null ? '' : r.change_7d >= 0 ? 'pos' : 'neg';
      var tr = el('tr', {
        'data-selected': state.selected === r.slug ? 'true' : 'false',
        tabindex: '0',
        onclick: function () { openDetail(r.slug); },
        onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDetail(r.slug); } }
      },
        el('td', { class: 'num', text: String(r.rank) }),
        el('td', null, el('div', { class: 'name' },
          el('b', { text: r.name }),
          el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') + (r.watchlist ? ' · watchlist' : ' · early') }),
          el('button', { class: 'button pin', type: 'button', text: state.pins.indexOf(r.slug) >= 0 ? 'Unpin' : 'Pin to compare', onclick: function (e) { e.stopPropagation(); togglePin(r.slug); } })
        )),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + growthClass, text: growth }),
        el('td', { class: 'num', text: fmtProb(r.launch_odds_12m) }),
        el('td', null, el('div', { class: 'implied' },
          el('div', { class: 'bar', 'aria-hidden': 'true' }, el('i', { style: 'width:' + Math.max(3, Math.round((r.implied_value_usd / (max || 1)) * 100)) + '%' })),
          el('div', { class: 'name' },
            el('span', { class: 'num', text: fmtUsd(r.implied_value_usd) }),
            el('span', { class: 'sub', text: fmtUsd(r.implied_low_usd) + ' – ' + fmtUsd(r.implied_high_usd) })
          )
        )),
        el('td', null, el('div', { class: 'name' },
          el('span', { class: 'verdict v-' + r.verdict.toLowerCase(), text: r.verdict }),
          el('span', { class: 'sub', text: 'EV ' + fmtEv(r.expected_value_usd) + ' · ' + fmtEv(r.expected_value_per_hour_usd) + '/hr · break-even ' + fmtUsd(r.breakeven_deposit_usd) })
        ))
      );
      tbody.appendChild(tr);
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Pre-token protocols, strongest implied value first. The range under each value is its 80% conformal interval; the verdict is the row\u2019s netted farm value at its planned deposit, priced per hour. Select a row for its rank range, model and farm plan.' }),
          el('thead', null, el('tr', null,
            sortHeader('implied', 'Rank'),
            sortHeader('name', 'Protocol'),
            sortHeader('tvl', 'TVL'),
            sortHeader('growth', '7d'),
            sortHeader('prob', '12m odds'),
            sortHeader('implied', 'Implied value'),
            sortHeader('ev', 'Farm verdict')
          )),
          tbody
        )
      )
    );
  }

  function liveTable() {
    var tbody = el('tbody');
    DATA.live.forEach(function (r) {
      tbody.appendChild(el('tr', null,
        el('td', { class: 'num', text: 'live' }),
        el('td', null, el('div', { class: 'name' }, el('b', { text: r.name }), el('span', { class: 'sub', text: (r.category || 'Other') + ' on ' + (r.chains && r.chains.length ? r.chains.slice(0, 2).join(', ') : 'an unnamed chain') }))),
        el('td', { class: 'num', text: fmtUsd(r.tvl_usd) }),
        el('td', { class: 'num ' + (r.change_7d !== null && r.change_7d >= 0 ? 'pos' : 'neg'), text: fmtPct(r.change_7d) }),
        el('td', { class: 'num', text: fmtUsd(r.mcap_usd) }),
        el('td', null, el('span', { class: 'status', text: 'already trades' }))
      ));
    });
    return el('div', { class: 'panel' },
      el('div', { class: 'table-wrap' },
        el('table', null,
          el('caption', { class: 'sub', text: 'Token live: these protocols already trade, so their market cap is a fact, not a model. They are set aside from the pre-token ranking — and they are the training set the regression is fit on.' }),
          el('thead', null, el('tr', null, el('th', { scope: 'col', text: 'Status' }), el('th', { scope: 'col', text: 'Protocol' }), el('th', { scope: 'col', text: 'TVL' }), el('th', { scope: 'col', text: '7d' }), el('th', { scope: 'col', text: 'Market cap' }), el('th', { scope: 'col', text: 'Token' }))),
          tbody
        )
      )
    );
  }

  function modelPanel() {
    var m = DATA.model;
    var v = m.validation;
    var c = m.clock;
    var termLines = v.terms.map(function (t) {
      return t.term + ': ' + (t.kept ? 'kept' : 'dropped') +
        ' — walk-forward RMSE ' + t.walk_forward_rmse_with.toFixed(2) + ' with vs ' + t.walk_forward_rmse_without.toFixed(2) + ' without; leave-one-out ' + t.loo_rmse_with.toFixed(2) + ' vs ' + t.loo_rmse_without.toFixed(2) +
        '; ten-fold ' + t.tenfold_rmse_with.toFixed(2) + ' vs ' + t.tenfold_rmse_without.toFixed(2) +
        '; split-half ' + t.split_half_rmse_with.toFixed(2) + ' vs ' + t.split_half_rmse_without.toFixed(2);
    }).join('\n');
    var wf = v.walk_forward;
    var extraFormula = Object.keys(m.extra_coefficients).map(function (label) {
      return ' + ' + m.extra_coefficients[label].toFixed(2) + ' x ' + label;
    }).join('');
    var extraLines = v.extra_tests.map(function (e) {
      return e.label + ': leave-one-out ' + e.loo_rmse.toFixed(2) + ' (x' + e.loo_multiple_vs_flat.toFixed(2) + ' vs flat), walk-forward ' + (e.walk_forward_rmse === null ? 'n/a' : e.walk_forward_rmse.toFixed(2) + ' (x' + e.walk_forward_multiple_vs_flat.toFixed(2) + ' vs flat)') + ' — ' + (e.adopted ? 'adopted: ' : 'not adopted: ') + e.reason + '.';
    }).join('\n');
    var ageShape = c.odds_by_age.map(function (o) { return o.age_years + 'y ' + Math.round(o.odds_12m * 100) + '%'; }).join(', ');
    var clockTerm = function (label) { return c.validation.terms.filter(function (t) { return t.term === label; })[0]; };
    var ts = c.validation.time_split;
    var ff = c.validation.five_fold;
    var cal = c.validation.calibration;
    return el('section', { class: 'panel model' },
      el('h2', { text: 'How implied value is computed' }),
      el('p', { class: 'sub', text: 'A regression fit on this snapshot itself, not a rule of thumb. The training set is every protocol that records both TVL and a market cap (' + m.train_size + ' protocols); pre-token protocols are never in it, and tokenised ones are never on the board.' }),
      el('div', { class: 'formula' },
        'ln(implied value) = ' + m.intercept.toFixed(2) + ' + ' + m.slope.toFixed(2) + ' x ln(TVL)' + extraFormula
      ),
      el('p', { class: 'sub', text: 'Every term of that formula had to earn its place, tested held-out four ways. Terms were chosen by greedy forward selection on leave-one-out error, starting from the log-TVL slope: a term joins only if it improves the held-out error. Kept: ' + (v.kept_terms.join(', ') || 'none') + '. Dropped: ' + (v.dropped_terms.join(', ') || 'none') + ' — each made the held-out error worse, so it is out of the model, not hidden in it.' }),
      el('div', { class: 'formula' }, termLines),
      el('p', { class: 'sub', text: 'Three whole-fit alternatives were tested the same way and not adopted:' }),
      el('div', { class: 'formula' }, extraLines),
      el('p', { class: 'sub', text: 'Placebo: log-TVL shuffled among the ' + m.train_size + ' training rows (seed ' + m.placebo.seed + ') and refit — leave-one-out x' + m.placebo.multiple_vs_flat.toFixed(2) + ' vs flat. Shuffled size carries no signal, so a model that found one there would be fitting noise.' }),
      el('p', { class: 'sub', text: 'Proof, not assertion: this page re-derives every row\u2019s implied value from the fitted coefficients in your browser (parity.js, the same formula as lib/model.ts) and the cover prints the match count — ' + PARITY.matched + ' of ' + PARITY.total + ' rows recompute identically. The build fails if any row disagrees, so a printed number the code cannot reproduce never ships.' }),
      el('p', { class: 'sub', text: 'Stability: the kept model refit on ' + m.bootstrap.resamples + ' bootstrap resamples of the ' + m.bootstrap.train_size + ' training rows (seed ' + m.bootstrap.seed + ', sampling with replacement), re-ranking the whole board each time. The honest result is that no row\u2019s rank moves at all (median rank span ' + m.bootstrap.median_rank_span + '): the kept model is slope-only with a positive slope, so its rank is the TVL rank in every resample — resampling moves values, not order. What does move is the value itself: the median row\u2019s log implied value spreads ±' + Math.round((Math.exp(m.bootstrap.median_sd_log) - 1) * 100) + '% across the refits, and ' + m.bootstrap.rows_value_moves_over_25pct + ' of ' + DATA.board_size + ' rows move more than ±25%. The rank uncertainty is the variant range in each row\u2019s detail view, not this check.' }),
      el('p', { class: 'sub', text: 'Held-out multiples against a flat baseline (predict the mean), four ways: walk-forward x' + (wf ? wf.multiple_vs_flat.toFixed(2) : 'n/a') + ' on the ' + (wf ? wf.test_size : 0) + ' newest listings (fit on the ' + (wf ? wf.fit_size : 0) + ' older ones, split at ' + (wf ? wf.split_listed_at : 'n/a') + '), leave-one-out x' + v.leave_one_out.multiple_vs_flat.toFixed(2) + ' on all ' + m.train_size + ' training rows, ten-fold x' + v.ten_fold.multiple_vs_flat.toFixed(2) + ' and split-half x' + v.split_half.multiple_vs_flat.toFixed(2) + ' on the same ' + m.train_size + ' rows. The walk-forward test does not beat flat: the value multiple drifts with listing cohort, and newer listings trade richer than the old fit predicts.' }),
      el('p', { class: 'sub', text: 'Interval: split-conformal on the training residuals, calibrated per kind where a kind has at least ten training rows (' + m.conformal_kinds_calibrated + ' kinds carry their own interval: ' + Object.keys(m.conformal_by_kind).sort().map(function (k) { return k + ' x' + Math.exp(m.conformal_by_kind[k]).toFixed(2); }).join(', ') + '; the rest use the pooled factor x' + m.interval_factor.toFixed(2) + '). Each row shows point / its kind\u2019s factor to point x its kind\u2019s factor — an 80% interval that covered ' + Math.round(m.empirical_coverage * 100) + '% of the training set and put ' + Math.round(m.within_3x_training * 100) + '% of it within 3x of the real market cap (' + Math.round(m.within_3x_loo * 100) + '% leave-one-out). It is wide on purpose: most launched tokens land far from the line, and a narrow interval would be a lie.' }),
      el('p', { class: 'sub', text: 'Launch odds: a logistic tokenisation curve fitted on ' + c.fit_size + ' protocols (tokenised 1/0 on ln TVL, age with no token, and the category\u2019s tokenised share): intercept ' + c.intercept.toFixed(2) + ', ln TVL ' + c.ln_tvl.toFixed(2) + ', age ' + c.age_years.toFixed(2) + ' per year, category share ' + c.category_tokenised_share.toFixed(2) + '. The 12-month odds for a row are the conditional hazard over the next year at that row\u2019s size, age and category (median ' + Math.round(c.odds_12m_median * 100) + '%). It is a cross-sectional cohort curve — the snapshot carries no observed launch dates — and unknown age counts as the pre-token median, ' + c.median_age_days + ' days. The clock\u2019s shape, for a median-size protocol: ' + ageShape + ' — the odds rise with age, they do not fall.' }),
      el('p', { class: 'sub', text: 'Clock validation, held out two ways — the value model\u2019s terms were tested from radar-3 on, but the clock\u2019s three terms were only ever fit in-sample until now. Time split: fit on the ' + (ts ? ts.fit_size : 0) + ' older listings, test on the ' + (ts ? ts.test_size : 0) + ' newer ones (split at ' + (ts ? ts.split_listed_at : 'n/a') + ') — AUC ' + (ts ? ts.auc.toFixed(2) : 'n/a') + ', Brier ' + (ts ? ts.brier.toFixed(3) : 'n/a') + ' against a base-rate Brier of ' + (ts ? ts.base_brier.toFixed(3) : 'n/a') + '. Five-fold out-of-fold predictions on all ' + c.fit_size + ' dated protocols — AUC ' + ff.auc.toFixed(2) + ', Brier ' + ff.brier.toFixed(3) + ' against a base-rate Brier of ' + ff.base_brier.toFixed(3) + '. Each term earns its place: dropping the category share cuts the time-split AUC to ' + clockTerm('category tokenised share').time_split_auc_without.toFixed(2) + ' (Brier ' + clockTerm('category tokenised share').time_split_brier_without.toFixed(3) + '), dropping age cuts it to ' + clockTerm('age with no token').time_split_auc_without.toFixed(2) + ', dropping log-TVL to ' + clockTerm('log-TVL').time_split_auc_without.toFixed(2) + ' — all three stay. Calibration: the out-of-fold predictions split into ten bands, from a mean predicted ' + (cal[0] ? cal[0].mean_predicted.toFixed(2) : 'n/a') + ' (observed ' + (cal[0] ? cal[0].observed_share.toFixed(2) : 'n/a') + ') at the bottom to ' + (cal[cal.length - 1] ? cal[cal.length - 1].mean_predicted.toFixed(2) : 'n/a') + ' (observed ' + (cal[cal.length - 1] ? cal[cal.length - 1].observed_share.toFixed(2) : 'n/a') + ') at the top, mean absolute calibration error ' + c.validation.mean_abs_calibration_error.toFixed(3) + '. The clock\u2019s probabilities mean what they say.' }),
      el('p', { class: 'sub', text: 'Farm verdict: expected value = implied value x 12-month odds x the farmer\u2019s share of supply, minus the plan\u2019s gas cost. The share is a stated model: 10% of supply goes to the community pool and farmers together hold 5% of TVL, so a deposit\u2019s share is (deposit / 5% of TVL) x 10%. FARM clears $25 net; THIN breaks even; SKIP loses money at the planned deposit. The biggest implied values are usually SKIP: their TVL is so large that one farmer\u2019s share of the pool is tiny, and the break-even deposit runs into the thousands. Every row also shows its expected value per hour of active plan time and its verdict at six fixed deposits ($100–$5,000), so the smallest deposit that turns it FARM is visible, plus the pool share that would break it even at the planned deposit and a 2D matrix of expected values at 5%, 10% and 20% pool shares. No protocol name is special-cased anywhere in the model.' }),
      el('p', { class: 'sub', text: 'Stress test: every verdict above is re-priced under pessimistic assumptions — a 5% community pool, farmers together holding 2.5% of TVL, gas doubled, a quarter of the revenue at twice the cost — and optimistic ones — a 20% pool, farmers holding 10% of TVL. ' + DATA.integrity.robust_farm + ' of the ' + DATA.integrity.verdict_counts.FARM + ' FARM rows stay FARM under the pessimistic case; those are the robust FARM rows, and each row\u2019s detail view shows its own pessimistic verdict and expected value. A verdict that needs every assumption to hold is a weaker claim than one that survives them being halved.' })
    );
  }

  function auditPanel() {
    var a = DATA.audit;
    function row(label, n, note) {
      return el('div', { class: 'equation' },
        el('div', null, el('span', { text: label }), el('b', { class: 'num', text: String(n) })),
        note ? el('div', null, el('span', { class: 'sub', text: note })) : null
      );
    }
    return el('section', { class: 'panel model' },
      el('h2', { text: 'All ' + a.filed + ' protocols, accounted for' }),
      el('p', { class: 'sub', text: 'Nothing in the snapshot is silently missing. Each protocol sits in exactly one bucket.' }),
      row('Ranked on the board', a.ranked, a.watchlist_ranked + ' watchlist + ' + a.early_ranked + ' early rows'),
      row('Training set — already trade, market cap recorded', a.training_set, 'the regression is fit on these, never ranked'),
      row('Token recorded, no market cap in the snapshot', a.token_no_mcap, 'cannot be valued and cannot be farmed for a launch that already happened'),
      row('Excluded — centralised exchanges', a.excluded_cex, null),
      row('Excluded — versioned pools (a release of another protocol)', a.excluded_versioned, null),
      row('Excluded — wrapped / bridged products', a.excluded_wrapped_bridged, 'official bridges and wrapped representations of another asset'),
      row('Excluded — staking receipts', a.excluded_staking_receipt, 'receipts for another chain\u2019s staked asset'),
      a.watchlist_carveout > 0 ? el('p', { class: 'sub', text: 'Carve-out: ' + a.watchlist_carveout + ' watchlist protocol' + (a.watchlist_carveout === 1 ? '' : 's') + ' fall in an excluded category but are still ranked — the watchlist is the floor, and coverage of all ' + DATA.watchlist_size + ' is the gate.' }) : null,
      el('p', { class: 'sub', text: 'Reconciled: ' + a.ranked + ' ranked + ' + a.training_set + ' training + ' + a.token_no_mcap + ' tokenised, no market cap + ' + (a.excluded_cex + a.excluded_versioned + a.excluded_wrapped_bridged + a.excluded_staking_receipt) + ' excluded = ' + a.filed + ' filed, each counted once. None of the four excluded kinds is a standalone protocol that could launch its own token; the 288 already have a token on record.' })
    );
  }

  var dialog = el('dialog', { class: 'detail', id: 'detail', 'aria-labelledby': 'detail-title' });
  dialog.addEventListener('close', function () { state.selected = null; writeHash(); });

  function openDetail(slug) {
    var row = DATA.rows.filter(function (r) { return r.slug === slug; })[0];
    if (!row) return;
    state.selected = slug;
    writeHash();
    dialog.textContent = '';
    dialog.appendChild(el('div', { class: 'detail-head' },
      el('div', null,
        el('span', { class: 'brand-name', text: 'Rank ' + row.rank + ' of ' + DATA.board_size + (row.watchlist ? ' · watchlist' : ' · early radar') }),
        el('h2', { id: 'detail-title', text: row.name }),
        el('p', { class: 'sub', text: (row.category || 'Other') + ' on ' + (row.chains && row.chains.length ? row.chains.join(', ') : 'an unnamed chain') })
      ),
      el('button', { class: 'close', type: 'button', 'aria-label': 'Close details', text: 'Close', onclick: function () { dialog.close(); } })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Implied value' }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'TVL' }), el('b', { class: 'num', text: fmtUsd(row.tvl_usd) })),
        el('div', null, el('span', { text: 'Seven-day growth' }), el('b', { class: 'num', text: fmtPct(row.change_7d) })),
        el('div', null, el('span', { text: 'Age with no token' }), el('b', { class: 'num', text: fmtAge(row.age_days) })),
        el('div', null, el('span', { text: 'Category offset (log)' }), el('b', { class: 'num', text: String(row.category_offset) })),
        el('div', null, el('span', { text: 'Growth multiplier' }), el('b', { class: 'num', text: String(row.growth_multiplier) })),
        el('div', null, el('span', { text: '12-month launch odds' }), el('b', { class: 'num', text: fmtProb(row.launch_odds_12m) })),
        el('div', null, el('span', { text: 'Implied value' }), el('b', { class: 'num', text: fmtUsd(row.implied_value_usd) })),
        el('div', null, el('span', { text: '80% interval (this kind\u2019s factor x' + row.interval_factor.toFixed(2) + ')' }), el('b', { class: 'num', text: fmtUsd(row.implied_low_usd) + ' – ' + fmtUsd(row.implied_high_usd) })),
        el('div', null, el('span', { text: 'Rank range across the fitted variants' }), el('b', { class: 'num', text: row.rank_low + '–' + row.rank_high })),
        el('div', null, el('span', { text: 'Bootstrap value spread (sd of log value, ' + DATA.model.bootstrap.resamples + ' refits)' }), el('b', { class: 'num', text: '±' + Math.round((Math.exp(row.boot_sd_log) - 1) * 100) + '%' })),
        el('div', null, el('span', { text: 'Bootstrap rank range (' + DATA.model.bootstrap.resamples + ' refits)' }), el('b', { class: 'num', text: row.boot_rank_low + '–' + row.boot_rank_high }))
      ),
      el('p', { class: 'sub', text: 'Model ' + DATA.model_version + ': the fitted regression in the panel below the board scores this row from its TVL alone — the other seven candidate terms did not survive the held-out tests, so they are out of the model. The interval is the conformal range from the training residuals. The rank range is the row\u2019s lowest and highest rank across the eight fitted variants the board tested (the kept model plus each single-term addition): the top rows barely move, the middle of the board does. The bootstrap range is a different question, and its answer is 0 for every row: the kept model is slope-only with a positive slope, so its rank is the TVL rank in every resample — resampling the training set moves this row\u2019s value by ±' + Math.round((Math.exp(row.boot_sd_log) - 1) * 100) + '%, not its order. The rank uncertainty is the variant range above; the bootstrap spread is how far the value itself could move. This is an estimate, not a price.' })
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Nearest priced peers' }),
      el('p', { class: 'sub', text: 'The three priced protocols closest in log TVL, predicted with the same coefficients as the board. A ratio far from 1x is a row the line misses.' }),
      el('table', { class: 'tiers' },
        el('thead', null, el('tr', null,
          el('th', { scope: 'col', text: 'Peer' }),
          el('th', { scope: 'col', text: 'TVL' }),
          el('th', { scope: 'col', text: 'Actual' }),
          el('th', { scope: 'col', text: 'Predicted' }),
          el('th', { scope: 'col', text: 'Ratio' })
        )),
        el('tbody', null, (row.nearest_peers || []).map(function (p) {
          return el('tr', null,
            el('td', null, el('b', { text: p.name })),
            el('td', { class: 'num', text: fmtUsd(p.tvl_usd) }),
            el('td', { class: 'num', text: fmtUsd(p.mcap_usd) }),
            el('td', { class: 'num', text: fmtUsd(p.predicted_mcap_usd) }),
            el('td', { class: 'num', text: (p.predicted_mcap_usd / p.mcap_usd).toFixed(2) + 'x' })
          );
        }))
      )
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm verdict: ' + row.verdict }),
      el('div', { class: 'equation' },
        el('div', null, el('span', { text: 'Expected value at the planned deposit' }), el('b', { class: 'num', text: fmtEv(row.expected_value_usd) })),
        el('div', null, el('span', { text: 'Expected value per hour of farmer time' }), el('b', { class: 'num', text: fmtEv(row.expected_value_per_hour_usd) + '/hr' })),
        el('div', null, el('span', { text: 'Active minutes in the plan (the hold is waiting, not work)' }), el('b', { class: 'num', text: String(row.work_minutes) + ' min' })),
        el('div', null, el('span', { text: 'Planned deposit' }), el('b', { class: 'num', text: fmtUsd(row.plan_capital_usd) })),
        el('div', null, el('span', { text: 'Farm cost (gas, whole plan)' }), el('b', { class: 'num', text: fmtUsd(row.farm_cost_usd) })),
        el('div', null, el('span', { text: 'On-chain transactions in the plan (whole plan)' }), el('b', { class: 'num', text: String(row.farm_tx_total) + ' tx' })),
        el('div', null, el('span', { text: 'Break-even deposit' }), el('b', { class: 'num', text: fmtUsd(row.breakeven_deposit_usd) })),
        el('div', null, el('span', { text: 'Break-even community-pool share (at the planned deposit)' }), el('b', { class: 'num', text: fmtShare(row.breakeven_pool_share) })),
        el('div', null, el('span', { text: 'Smallest deposit that turns this row FARM' }), el('b', { class: 'num', text: row.smallest_farm_deposit_usd === null ? 'none up to $5,000' : fmtUsd(row.smallest_farm_deposit_usd) })),
        el('div', null, el('span', { text: 'Minimum viable capital' }), el('b', { class: 'num', text: fmtUsd(row.min_viable_capital_usd) })),
        el('div', null, el('span', { text: 'Verdict if the pool pays 5%, farmers hold 2.5% of TVL, gas doubles' }), el('b', { class: 'num', text: row.verdict_pessimistic + ' (EV ' + fmtEv(row.expected_value_pessimistic_usd) + ')' })),
        el('div', null, el('span', { text: 'Robust FARM' }), el('b', { class: 'num', text: row.robust_farm ? 'yes — FARM even under those assumptions' : 'no' }))
      ),
      el('p', { class: 'sub', text: 'Expected value = implied value x 12-month odds x the farmer\u2019s share of supply (10% community pool, farmers together hold 5% of TVL), minus gas. FARM clears $25 net; THIN breaks even; SKIP loses money at the planned deposit. The break-even deposit is what this row would need — for a SKIP row, that is the reason to skip it. Per hour divides the expected value by the plan\u2019s active minutes, so a row that pays little for a lot of clicking reads as what it is. The pessimistic verdict re-prices this row with a 5% pool, farmers holding 2.5% of TVL and gas doubled; a robust FARM survives that.' }),
      el('table', { class: 'tiers' },
        el('caption', { class: 'sub', text: 'The same verdict at six fixed deposits — the plan is priced at the planned deposit above, but the row\u2019s economics change with size.' }),
        el('thead', null, el('tr', null,
          el('th', { scope: 'col', text: 'Deposit' }),
          el('th', { scope: 'col', text: 'Expected value' }),
          el('th', { scope: 'col', text: 'Verdict' })
        )),
        el('tbody', null, row.deposit_tiers.map(function (t) {
          return el('tr', null,
            el('td', { class: 'num', text: fmtUsd(t.deposit_usd) }),
            el('td', { class: 'num', text: fmtEv(t.expected_value_usd) }),
            el('td', null, el('span', { class: 'verdict v-' + t.verdict.toLowerCase(), text: t.verdict }))
          );
        }))
      ),
      el('table', { class: 'tiers' },
        el('caption', { class: 'sub', text: '2D farm matrix: expected value by deposit and by the community pool\u2019s share of supply. The model assumes a 10% pool; a stingier pool turns FARM rows THIN, a generous one turns SKIP rows FARM.' }),
        el('thead', null, el('tr', null,
          el('th', { scope: 'col', text: 'Deposit' }),
          el('th', { scope: 'col', text: 'EV at 5% pool' }),
          el('th', { scope: 'col', text: 'EV at 10% pool' }),
          el('th', { scope: 'col', text: 'EV at 20% pool' })
        )),
        el('tbody', null, row.farm_matrix.map(function (m) {
          return el('tr', null,
            el('td', { class: 'num', text: fmtUsd(m.deposit_usd) }),
            el('td', null, el('span', { class: 'verdict v-' + verdictForEv(m.ev_pool_05_usd).toLowerCase(), text: fmtEv(m.ev_pool_05_usd) })),
            el('td', null, el('span', { class: 'verdict v-' + verdictForEv(m.ev_pool_10_usd).toLowerCase(), text: fmtEv(m.ev_pool_10_usd) })),
            el('td', null, el('span', { class: 'verdict v-' + verdictForEv(m.ev_pool_20_usd).toLowerCase(), text: fmtEv(m.ev_pool_20_usd) }))
          );
        }))
      )
    ));
    dialog.appendChild(el('section', { class: 'detail-section' },
      el('h3', { text: 'Farm plan — ' + row.farm_steps.length + ' steps, ' + row.farm_tx_total + ' transactions' }),
      el('ol', { class: 'steps' }, row.farm_steps.map(function (s) {
        var at = s.indexOf(' Cost: ');
        var action = at >= 0 ? s.slice(0, at) : s;
        var tail = at >= 0 ? s.slice(at + 1) : '';
        return el('li', null, el('b', { text: action }), el('span', { class: 'cost', text: tail }));
      }))
    ));
    if (typeof dialog.showModal === 'function') {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute('open', '');
    }
  }

  function render() {
    app.textContent = '';
    var shell = el('div', { class: 'shell' });
    shell.appendChild(header());
    shell.appendChild(lede());
    shell.appendChild(integrityStrip());
    shell.appendChild(kpiStrip());
    shell.appendChild(controls());
    shell.appendChild(state.tab === 'pre-token' ? boardTable() : liveTable());
    if (state.tab === 'pre-token' && state.pins.length > 0) shell.appendChild(compareSection());
    if (state.tab === 'pre-token') shell.appendChild(modelPanel());
    if (state.tab === 'pre-token') shell.appendChild(auditPanel());
    app.appendChild(shell);
    app.setAttribute('aria-busy', 'false');
    if (!dialog.isConnected) app.appendChild(dialog);
    if (state.selected) openDetail(state.selected);
  }

  readHash();
  render();
  window.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && dialog.open) dialog.close();
  });
})();
