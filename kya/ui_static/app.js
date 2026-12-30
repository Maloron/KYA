/* KYA Local Web UI - pure DOM API (textContent / createElement only) */
(function () {
  "use strict";

  const DIM_ORDER = ["uptime", "latency", "cache", "tokens", "api", "identity", "quality"];
  const DIM_LABELS = {
    uptime: "1. Uptime (доступность)",
    latency: "2. Latency (скорость)",
    cache: "3. Cache hit rate",
    tokens: "4. Token usage",
    api: "5. API compatibility",
    identity: "6. Model identity (Dubias)",
    quality: "7. Quality (8 задач)",
  };
  const STATUS_LABELS = {
    OK: "OK",
    WARNING: "WARNING",
    CRITICAL: "CRITICAL",
    INCONCLUSIVE: "INCONCLUSIVE",
  };
  const REASON_LABELS = {
    passed: "проверки пройдены",
    matched: "совпадает с эталоном",
    healthy: "доступен",
    ok: "в норме",
    ok_vs_or: "в норме против OpenRouter",
    reuse: "кэш переиспользуется",
    no_excess: "накрутки нет",
    stable: "стабильно",
    consistent: "модель подтверждена",
    no_data: "нет данных",
    no_cache_counter: "нет счетчика кэша",
    no_tokenizer: "нет локального токенизатора",
    no_coverage: "нет модели в банке Dubias",
    missing_usage: "провайдер не вернул usage",
    low_samples: "мало замеров",
    learning: "идет калибровка Quality",
    weak_reference: "слабый эталон Quality (<6 стабильных задач)",
    truncated_max_tokens: "обрезка по max_tokens (Dubias)",
    incomplete_dubias: "серия Dubias не завершена",
    no_quality_history: "нет истории Quality",
    no_reuse: "кэш не срабатывает",
    partial: "частичный кэш (1 из 2 повторов)",
    single_failure: "разовый сбой доступности",
    input_overhead: "превышен базовый оверхед токенов",
    mirror_zero_usage: "нулевые зеркальные поля usage",
    latency_degraded_vs_or: "медленнее OpenRouter (>70%)",
    slow_ttft: "медленный TTFT",
    slow_total: "медленный общий ответ",
    slow_stream: "низкий stream_tps",
    quality_watch: "разовая просадка Quality",
    quality_drop: "падение качества Quality",
    suspected_excess: "подозрение на накрутку токенов",
    suspected_substitution: "подозрение на подмену модели",
    recheck_identity: "нужна перепроверка модели",
    http_status: "ошибка HTTP",
    wrong_image_answer: "неверный ответ на изображение",
    invalid_arguments: "сломаны аргументы tool call",
    invalid_json: "невалидный JSON Schema",
    invalid_stream: "сломанный SSE-поток",
    unavailable: "провайдер недоступен (5xx/сеть)",
    stale: "данные устарели",
    hosting_conflict: "конфликт площадки",
    "reject_limit:expected_rejection": "инфо-замечание reject_limit",
    "reject_limit:unrelated_rejection": "инфо-замечание reject_limit",
    "reject_limit:invalid_error": "инфо-замечание reject_limit",
    reject_limit_only: "проверен только reject_limit",
    small_output_excess: "небольшая дельта токенов на выходе",
    ok_vs_reference: "токены в норме (по эталону)",
    token_excess_vs_reference: "завышение токенов относительно эталона",
    suspected_excess_vs_reference: "сильная накрутка токенов относительно эталона",
    inconsistent_vs_reference: "аномально мало токенов относительно эталона",
    both_unsupported: "не поддерживается моделью / эталоном",
    excluded_by_catalog: "исключено каталогом модели",
  };

  function humanReason(code) {
    if (!code) return "-";
    const raw = String(code);
    if (REASON_LABELS[raw]) return REASON_LABELS[raw];
    const colon = raw.indexOf(":");
    if (colon > 0) {
      const prefix = raw.slice(0, colon);
      const rest = raw.slice(colon + 1);
      const dimShort = {
        uptime: "Uptime",
        latency: "Скорость",
        cache: "Кэш",
        tokens: "Токены",
        api: "API",
        identity: "Dubias",
        quality: "Quality",
      }[prefix];
      if (dimShort) {
        return `${dimShort}: ${REASON_LABELS[rest] || rest}`;
      }
    }
    return raw;
  }

  let pollTimer = null;
  function updateAutoPoll() {
    const busy = Boolean(state.status && state.status.worker && state.status.worker.busy);
    if (busy && !pollTimer) {
      pollTimer = setInterval(() => {
        refreshAll();
      }, 5000);
    } else if (!busy && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  const state = {
    status: null,
    matrix: null,
    unfilteredPairs: [],
    providers: [],
    overview: null,
    settings: null,
    fetchedModels: [],
    fetchedProvider: null,
    selectedModels: new Set(),
    filters: { provider: "", model: "", api: "", status: "" },
    activeTab: "matrix",
    activePairId: null,
  };

  function csrfToken() {
    const meta = document.querySelector('meta[name="kya-csrf"]');
    return meta ? meta.getAttribute("content") || "" : "";
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [key, val] of Object.entries(attrs)) {
        if (val === null || val === undefined || val === false) continue;
        if (key === "class") node.className = val;
        else if (key === "text") node.textContent = String(val);
        else if (key.startsWith("on") && typeof val === "function") {
          node.addEventListener(key.slice(2).toLowerCase(), val);
        } else if (val === true) {
          node.setAttribute(key, "");
        } else {
          node.setAttribute(key, String(val));
        }
      }
    }
    for (const child of children.flat()) {
      if (child === null || child === undefined || child === false) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtTime(ts) {
    if (!ts) return "нет данных";
    const d = new Date(ts * 1000);
    return d.toLocaleString("ru-RU", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function fmtNum(val, suffix = "") {
    if (val === null || val === undefined) return "-";
    const rounded = typeof val === "number" ? Math.round(val * 10) / 10 : val;
    return `${rounded}${suffix}`;
  }

  function pillClass(status) {
    const s = String(status || "INCONCLUSIVE").toLowerCase();
    if (s === "ok" || s === "pass") return "pill pill-ok";
    if (s === "warning") return "pill pill-warning";
    if (s === "critical" || s === "fail") return "pill pill-critical";
    return "pill pill-inconclusive";
  }

  function cellClass(status) {
    return "matrix-cell-btn cell-" + String(status || "INCONCLUSIVE").toLowerCase();
  }

  function dotClass(status) {
    return "mini-dot dot-" + String(status || "INCONCLUSIVE").toLowerCase();
  }

  let toastTimer = null;
  function showToast(msg, isError = false) {
    const bar = document.getElementById("toast-bar");
    bar.textContent = msg;
    bar.className = isError ? "toast error" : "toast";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => bar.classList.add("hidden"), 4500);
  }

  async function apiGet(url) {
    const resp = await fetch(url, { cache: "no-store" });
    const data = await resp.json().catch(() => ({ error: "invalid_json" }));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  async function apiWrite(url, method, body) {
    const resp = await fetch(url, {
      method,
      cache: "no-store",
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "X-KYA-CSRF": csrfToken(),
      },
      body: body !== undefined ? JSON.stringify(body) : "{}",
    });
    const data = await resp.json().catch(() => ({ error: "invalid_json" }));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${tabName}`);
    });
    if (tabName === "history") loadHistory();
    if (tabName === "manage") loadManage();
    if (tabName === "compare") populateCompareSelects();
  }

  function renderStatusBadges() {
    const box = document.getElementById("status-badges");
    clear(box);
    const st = state.status;
    if (!st) return;
    box.appendChild(
      el("span", {
        class: st.live_mode ? "pill pill-live" : "pill pill-inconclusive",
        text: st.live_mode ? "LIVE режим" : "OFFLINE / просмотр",
      })
    );
    box.appendChild(
      el("span", {
        class: st.service_enabled ? "pill pill-ok" : "pill pill-warning",
        text: st.service_enabled ? "Расписание: АКТИВНО" : "Расписание: ПАУЗА",
      })
    );
    box.appendChild(
      el("span", {
        class: st.monitor_available ? "pill pill-ok" : "pill pill-inconclusive",
        text: st.monitor_available ? "Мониторинг: только чтение" : "Мониторинг: не подключен",
      })
    );
    if (st.worker && st.worker.enabled) {
      box.appendChild(
        el("span", {
          class: st.worker.busy ? "pill pill-warning" : "pill pill-inconclusive",
          text: st.worker.busy ? "Воркер: выполняет проверку" : "Воркер: готов",
        })
      );
    }
    updateAutoPoll();
  }

  function renderKpiStrip() {
    const strip = document.getElementById("kpi-strip");
    clear(strip);
    const matrix = state.matrix;
    if (!matrix) return;
    const byStatus = { OK: 0, WARNING: 0, CRITICAL: 0, INCONCLUSIVE: 0 };
    for (const p of state.unfilteredPairs) {
      byStatus[p.overall] = (byStatus[p.overall] || 0) + 1;
    }

    const cards = [
      { key: "", label: "Всего пар", value: state.unfilteredPairs.length, cls: "" },
      { key: "OK", label: "OK (зеленые)", value: byStatus.OK, cls: "kpi-ok" },
      { key: "WARNING", label: "WARNING (желтые)", value: byStatus.WARNING, cls: "kpi-warning" },
      { key: "CRITICAL", label: "CRITICAL (красные)", value: byStatus.CRITICAL, cls: "kpi-critical" },
      { key: "INCONCLUSIVE", label: "INCONCLUSIVE (серые)", value: byStatus.INCONCLUSIVE, cls: "kpi-inconclusive" },
    ];
    for (const c of cards) {
      const active = state.filters.status === c.key ? " active" : "";
      strip.appendChild(
        el(
          "button",
          {
            type: "button",
            class: `kpi-card ${c.cls}${active}`,
            onClick: () => {
              state.filters.status = c.key;
              document.getElementById("f-status").value = c.key;
              loadMatrix();
            },
          },
          el("span", { class: "kpi-label", text: c.label }),
          el("span", { class: "kpi-value", text: c.value })
        )
      );
    }
  }

  function syncMatrixFacetSelects() {
    const facets = state.matrix && state.matrix.facets;
    if (!facets) return;
    const provSel = document.getElementById("f-provider");
    const curProv = state.filters.provider;
    clear(provSel);
    provSel.appendChild(el("option", { value: "", text: "Все провайдеры" }));
    for (const p of facets.providers) {
      provSel.appendChild(
        el("option", {
          value: p.name,
          text: p.reference ? `${p.name} (эталон)` : p.name,
        })
      );
    }
    provSel.value = curProv;

    const apiSel = document.getElementById("f-api");
    const curApi = state.filters.api;
    clear(apiSel);
    apiSel.appendChild(el("option", { value: "", text: "Все API" }));
    for (const a of facets.apis) {
      apiSel.appendChild(el("option", { value: a, text: a }));
    }
    apiSel.value = curApi;

    const mProv = document.getElementById("m-provider");
    if (mProv) {
      const curM = mProv.value;
      clear(mProv);
      mProv.appendChild(el("option", { value: "", text: "Все провайдеры" }));
      for (const p of facets.providers) {
        mProv.appendChild(el("option", { value: p.name, text: p.name }));
      }
      mProv.value = curM;
    }
  }

  function renderMatrixTable() {
    const wrap = document.getElementById("matrix-container");
    clear(wrap);
    const pairs = (state.matrix && state.matrix.pairs) || [];
    if (!pairs.length) {
      wrap.appendChild(
        el(
          "p",
          { class: "muted", style: "padding:16px 0;" },
          "Нет пар, подходящих под текущие фильтры (или базы пока пусты)."
        )
      );
      return;
    }

    const providersMap = new Map();
    for (const p of pairs) {
      if (!providersMap.has(p.provider)) providersMap.set(p.provider, p.is_reference);
    }
    const providers = Array.from(providersMap.entries()).sort((a, b) => {
      if (a[1] !== b[1]) return a[1] ? -1 : 1;
      return a[0].localeCompare(b[0]);
    });

    const rowKeys = [];
    const grid = new Map();
    for (const p of pairs) {
      const rk = `${p.canonical_model}|||${p.api}`;
      if (!grid.has(rk)) {
        grid.set(rk, { model: p.canonical_model, api: p.api, cells: new Map() });
        rowKeys.push(rk);
      }
      grid.get(rk).cells.set(p.provider, p);
    }
    rowKeys.sort();

    const thead = el(
      "thead",
      null,
      el(
        "tr",
        null,
        el("th", { text: "Модель / API" }),
        ...providers.map(([pname, isRef]) =>
          el(
            "th",
            null,
            el(
              "span",
              { class: "th-provider" },
              el("span", { text: pname }),
              isRef ? el("span", { class: "pill pill-ref", text: "эталон" }) : null
            )
          )
        )
      )
    );

    const tbody = el("tbody");
    for (const rk of rowKeys) {
      const row = grid.get(rk);
      const tr = el("tr");
      tr.appendChild(
        el(
          "td",
          { class: "model-col" },
          el("div", { text: row.model }),
          el("div", { class: "muted small mono", text: row.api })
        )
      );
      for (const [pname] of providers) {
        const pair = row.cells.get(pname);
        if (!pair) {
          tr.appendChild(
            el("td", { class: "empty-cell" }, el("span", { class: "empty-badge", text: "не подключена" }))
          );
          continue;
        }
        const rawReasons = pair.reasons && pair.reasons.length ? pair.reasons.join(", ") : "";
        const shortReason =
          pair.reasons && pair.reasons.length
            ? pair.reasons.slice(0, 2).map(humanReason).join("; ")
            : pair.overall === "OK"
              ? "проверенные направления чистые"
              : "нет данных";

        const dots = el(
          "div",
          { class: "mini-dots", title: "7 направлений: Uptime, Latency, Cache, Tokens, API, Identity, Quality" },
          ...DIM_ORDER.map((d) => {
            const dim = pair.dimensions[d];
            return el("span", {
              class: dotClass(dim ? dim.status : "INCONCLUSIVE"),
              title: `${DIM_LABELS[d]}: ${dim ? dim.status : "INCONCLUSIVE"} (${dim ? dim.reason : ""})`,
            });
          })
        );

        const btn = el(
          "button",
          {
            type: "button",
            class: cellClass(pair.overall),
            onClick: () => openPairDrawer(pair.pair_id),
          },
          el(
            "div",
            { class: "cell-top" },
            el("span", { class: pillClass(pair.overall), text: STATUS_LABELS[pair.overall] || pair.overall }),
            el("span", { class: "pill", text: `${pair.coverage.checked}/${pair.coverage.total}` })
          ),
          el("div", { class: "cell-reason", title: rawReasons || shortReason, text: shortReason }),
          dots
        );
        tr.appendChild(el("td", null, btn));
      }
      tbody.appendChild(tr);
    }

    wrap.appendChild(el("table", { class: "matrix-table" }, thead, tbody));
  }

  function kvRow(k, v) {
    return el("div", { class: "kv-row" }, el("span", { class: "kv-key", text: k }), el("span", { class: "kv-val", text: v }));
  }

  function renderDimensionCard(dimKey, dim, thresholds) {
    const details = dim.details || {};
    const meta = dim.meta || {};
    const rows = [kvRow("Причина", dim.reason ? `${humanReason(dim.reason)} (${dim.reason})` : "-")];

    if (dimKey === "uptime") {
      rows.push(kvRow("Доступность", meta.availability_pct !== undefined && meta.availability_pct !== null ? `${meta.availability_pct}%` : "-"));
      if (meta.samples !== undefined) rows.push(kvRow("Замеров", `${meta.passed}/${meta.executed} ok (всего ${meta.samples})`));
      if (meta.latest_at) rows.push(kvRow("Последний замер", fmtTime(meta.latest_at)));
    } else if (dimKey === "latency") {
      const ttft = meta.ttft_ms || {};
      const total = meta.total_ms || {};
      const stps = meta.stream_tps || {};
      rows.push(kvRow("TTFT p50 / p95", `${fmtNum(ttft.p50, " мс")} / ${fmtNum(ttft.p95, " мс")}`));
      rows.push(kvRow("Total p50 / p95", `${fmtNum(total.p50, " мс")} / ${fmtNum(total.p95, " мс")}`));
      if (meta.openrouter) {
        rows.push(
          kvRow(
            "Эталон OpenRouter",
            `TTFT ${fmtNum(meta.openrouter.or_ttft_p50_ms, " мс")}, ${fmtNum(meta.openrouter.or_throughput_p50, " t/s")}`
          )
        );
        if (details.ttft_degradation_pct !== undefined) {
          rows.push(kvRow("Отклонение TTFT", `${details.ttft_degradation_pct > 0 ? "+" : ""}${details.ttft_degradation_pct}%`));
        }
        if (details.throughput_time_increase_pct !== undefined) {
          rows.push(kvRow("Замедление генерации", `${details.throughput_time_increase_pct > 0 ? "+" : ""}${details.throughput_time_increase_pct}%`));
        }
      }
      const th = meta.thresholds || thresholds || {};
      rows.push(kvRow("Порог OR", `>${fmtNum(th.or_degradation_pct, "%")} и >=${fmtNum(th.or_min_delta_ms, " мс")}`));
      rows.push(kvRow("stream_tps (справочно)", fmtNum(stps.p50, " t/s")));
    } else if (dimKey === "cache") {
      rows.push(kvRow("Статус кэша", meta.cache_status || "-"));
      rows.push(kvRow("Hit rate", fmtNum(meta.hit_rate_pct, "%")));
      if (meta.read_tokens !== undefined && meta.read_tokens !== null) rows.push(kvRow("Прочитано из кэша", `${meta.read_tokens} ток.`));
    } else if (dimKey === "tokens") {
      const overhead = details.base_overhead !== undefined ? details.base_overhead : meta.base_overhead;
      const limit = (meta.thresholds && meta.thresholds.max_base_overhead) || (thresholds && thresholds.max_base_overhead) || 100;
      rows.push(
        kvRow(
          "Базовый оверхед",
          overhead !== null && overhead !== undefined ? `${overhead >= 0 ? "+" : ""}${overhead} ток. (порог: ${limit})` : `- (порог: ${limit})`
        )
      );
      if (meta.reported_short !== undefined && meta.local_short !== undefined && meta.reported_short !== null) {
        rows.push(kvRow("Вход short (отчет / локально)", `${meta.reported_short} / ${meta.local_short}`));
      }
      if (Array.isArray(meta.output_checks) && meta.output_checks.length) {
        const worst = meta.output_checks.reduce((a, b) => (Math.abs(b.delta || 0) > Math.abs(a.delta || 0) ? b : a));
        const sign = (worst.delta || 0) >= 0 ? "+" : "";
        rows.push(
          kvRow(
            "Выход (отчет / локально)",
            `${worst.reported} / ${worst.local} (${sign}${worst.delta}, допуск ядра +/-${worst.tolerance})`
          )
        );
      }
      if (meta.input_signal || meta.output_signal) {
        rows.push(kvRow("Сигналы (in / out)", `${meta.input_signal || "-"} / ${meta.output_signal || "-"}`));
      }
      if (details.reference_comparison) {
        const rc = details.reference_comparison;
        const parts = [];
        if (rc.input) {
          const s = rc.input.delta >= 0 ? "+" : "";
          parts.push(`вход: ${rc.input.candidate} vs ${rc.input.reference} (${s}${rc.input.delta}, ${s}${rc.input.pct}%)`);
        }
        if (rc.output) {
          const s = rc.output.delta >= 0 ? "+" : "";
          parts.push(`выход: ${rc.output.candidate} vs ${rc.output.reference} (${s}${rc.output.delta}, ${s}${rc.output.pct}%)`);
        }
        const label = `Сравнение с эталоном (${rc.reference_provider || "ref"}, ${rc.scenario || "-"})`;
        if (parts.length) rows.push(kvRow(label, parts.join(" · ")));
      }
      if (meta.usage_warning) rows.push(kvRow("Предупреждение usage", meta.usage_warning));
    } else if (dimKey === "api") {
      rows.push(kvRow("Источник", meta.source || "-"));
      if (meta.total_scenarios !== undefined) rows.push(kvRow("Сценариев проверено", String(meta.total_scenarios)));
      if (details.failed_scenarios && details.failed_scenarios.length) {
        rows.push(kvRow("Упавшие сценарии", details.failed_scenarios.join(", ")));
      }
      if (details.both_unsupported && details.both_unsupported.length) {
        const refSuffix = meta.reference_provider ? ` (${meta.reference_provider})` : "";
        rows.push(
          kvRow(`Не поддерживается эталоном${refSuffix} (OK)`, details.both_unsupported.join(", "))
        );
      }
      if (details.excluded_by_catalog && details.excluded_by_catalog.length) {
        rows.push(kvRow("Исключено каталогом модели (OK)", details.excluded_by_catalog.join(", ")));
      }
      if (details.soft_rejections && details.soft_rejections.length) {
        rows.push(kvRow("Замечание reject_limit (OK)", details.soft_rejections.join(", ")));
      }
      if (details.warnings && details.warnings.length) {
        rows.push(kvRow("Предупреждения", details.warnings.join(", ")));
      }
    } else if (dimKey === "identity") {
      const scored = details.scored !== undefined ? details.scored : meta.scored;
      const runs = details.runs !== undefined ? details.runs : meta.runs;
      if (scored !== undefined && runs !== undefined) rows.push(kvRow("Оценено серий", `${scored} / ${runs}`));
      if (meta.leader) rows.push(kvRow("Лидер Dubias", meta.leader));
      if (meta.unscored_reason) rows.push(kvRow("Причина без оценки", meta.unscored_reason));
    } else if (dimKey === "quality") {
      const correct = details.correct !== undefined ? details.correct : meta.score && meta.score.correct;
      const graded = details.graded !== undefined ? details.graded : meta.score && meta.score.graded;
      if (correct !== undefined && graded !== undefined) rows.push(kvRow("Счет задач", `${correct} / ${graded}`));
      if (meta.trend && meta.trend.status) {
        const refCount = Array.isArray(meta.trend.reference_jobs) ? meta.trend.reference_jobs.length : 0;
        const stableCount = Array.isArray(meta.trend.stable) ? meta.trend.stable.length : 0;
        let trendText = meta.trend.status;
        if (meta.trend.status === "LEARNING") {
          trendText =
            refCount >= 3 && stableCount >= 6
              ? `калибровка ${refCount}/3 (эталон готов: ${stableCount} задач, ждем 4-й контрольный прогон)`
              : `калибровка ${refCount}/3`;
        } else if (meta.trend.status === "WEAK_REFERENCE") {
          trendText = `слабый эталон (${stableCount}/8 стабильных задач, нужно >=6)`;
        }
        rows.push(kvRow("Тренд калибровки", trendText));
      }
      const fws = (details.format_warnings && Object.keys(details.format_warnings).length ? details.format_warnings : meta.format_warnings) || {};
      const fwKeys = Object.keys(fws);
      if (fwKeys.length) {
        rows.push(kvRow("Замечания по формату (OK при 8/8)", fwKeys.join(", ")));
      }
    }

    return el(
      "div",
      { class: "dim-card" },
      el(
        "div",
        { class: "dim-head" },
        el("span", { class: "dim-title", text: DIM_LABELS[dimKey] || dimKey }),
        el("span", { class: pillClass(dim.status), text: dim.status })
      ),
      el("div", { class: "kv-list" }, ...rows)
    );
  }

  async function openPairDrawer(pairId) {
    state.activePairId = pairId;
    document.getElementById("drawer-backdrop").classList.remove("hidden");
    document.getElementById("pair-drawer").classList.remove("hidden");
    const body = document.getElementById("drawer-body");
    clear(body);
    body.appendChild(el("p", { class: "muted", text: "Загрузка карточки..." }));

    try {
      const data = await apiGet(`/v1/ui/pair?id=${encodeURIComponent(pairId)}&limit=15`);
      const pair = data.pair;
      document.getElementById("drawer-title").textContent = `${pair.provider} / ${pair.canonical_model}`;
      document.getElementById("drawer-subtitle").textContent = `Исходное имя: ${pair.model} | API: ${pair.api} | Покрытие: ${pair.coverage.checked}/${pair.coverage.total}`;

      clear(body);
      const topActions = el(
        "div",
        { class: "summary-banner" },
        el(
          "div",
          null,
          el("span", { class: pillClass(pair.overall), text: pair.overall }),
          el("span", {
            class: "small muted",
            style: "margin-left:8px;",
            text: pair.reasons && pair.reasons.length ? pair.reasons.join(", ") : "все проверенные направления в норме",
          })
        ),
        el(
          "div",
          { class: "action-row", style: "margin-top:0;" },
          pair.service_target
            ? el("button", {
                type: "button",
                class: "btn btn-primary btn-sm",
                text: "Проверить (API + Quality + Dubias)",
                onClick: () => triggerOnboarding(pair.service_target),
              })
            : null,
          pair.has_api_rows
            ? el("button", {
                type: "button",
                class: "btn btn-secondary btn-sm",
                text: "Сравнить с эталоном",
                onClick: () => {
                  closePairDrawer();
                  openCompareForCandidate(pair);
                },
              })
            : null
        )
      );
      body.appendChild(topActions);

      body.appendChild(
        el(
          "div",
          { class: "muted small", style: "margin-bottom:8px;" },
          `Свежесть service.sqlite: ${fmtTime(pair.service_freshness_at)} | Свежесть monitor.sqlite (read-only): ${fmtTime(pair.monitor_freshness_at)}`
        )
      );

      const dimGrid = el("div", { class: "dim-grid" });
      for (const d of DIM_ORDER) {
        dimGrid.appendChild(renderDimensionCard(d, pair.dimensions[d], data.thresholds));
      }
      body.appendChild(dimGrid);

      if (data.api_rows && data.api_rows.length) {
        body.appendChild(el("h3", { class: "section-title", text: `Детали API-сценариев (${data.api_rows.length})` }));
        const tbl = el(
          "table",
          null,
          el(
            "thead",
            null,
            el("tr", null, el("th", { text: "Сценарий" }), el("th", { text: "Статус" }), el("th", { text: "HTTP" }), el("th", { text: "Детали / Причина" }))
          ),
          el(
            "tbody",
            null,
            ...data.api_rows.map((r) => {
              const notes = [];
              if (r.reason) notes.push(r.reason);
              if (r.tool_input_format === "missing") notes.push("tool_input_format: missing");
              if (r.reasoning_encrypted_mismatch) notes.push("encrypted_content mismatch");
              if (r.stream_adjustments) notes.push("stream_adjustments");
              return el(
                "tr",
                null,
                el("td", { class: "mono", text: r.scenario || "-" }),
                el("td", null, el("span", { class: pillClass(r.status === "PASS" ? "OK" : r.status === "FAIL" ? "CRITICAL" : "INCONCLUSIVE"), text: r.status })),
                el("td", { class: "mono", text: Array.isArray(r.http) ? r.http.join(", ") : r.http || "-" }),
                el("td", { class: "small muted", text: notes.join("; ") || "-" })
              );
            })
          )
        );
        body.appendChild(el("div", { class: "table-wrap" }, tbl));
      }

      if (data.recent_monitor_samples && data.recent_monitor_samples.length) {
        body.appendChild(el("h3", { class: "section-title", text: "Последние замеры (monitor.sqlite, read-only)" }));
        const mtbl = el(
          "table",
          null,
          el(
            "thead",
            null,
            el("tr", null, el("th", { text: "Время" }), el("th", { text: "Сценарий" }), el("th", { text: "Итог" }), el("th", { text: "TTFT" }), el("th", { text: "Total" }))
          ),
          el(
            "tbody",
            null,
            ...data.recent_monitor_samples.slice(0, 10).map((s) =>
              el(
                "tr",
                null,
                el("td", { class: "small", text: fmtTime(s.at) }),
                el("td", { class: "mono", text: s.scenario || s.target }),
                el("td", null, el("span", { class: pillClass(s.outcome === "ok" ? "OK" : "CRITICAL"), text: s.outcome })),
                el("td", { class: "mono", text: fmtNum(s.ttft_ms, " мс") }),
                el("td", { class: "mono", text: fmtNum(s.total_ms, " мс") })
              )
            )
          )
        );
        body.appendChild(el("div", { class: "table-wrap" }, mtbl));
      }
    } catch (err) {
      clear(body);
      body.appendChild(el("div", { class: "notice error", text: `Не удалось загрузить карточку: ${err.message}` }));
    }
  }

  function closePairDrawer() {
    document.getElementById("drawer-backdrop").classList.add("hidden");
    document.getElementById("pair-drawer").classList.add("hidden");
    state.activePairId = null;
  }

  /* TAB 2: COMPARE */
  function openCompareForCandidate(pair) {
    switchTab("compare");
    const eligible = state.unfilteredPairs.filter((p) => p.has_api_rows);
    const refSel = document.getElementById("cmp-ref");
    const candSel = document.getElementById("cmp-cand");
    const matchingRef =
      eligible.find(
        (p) =>
          p.pair_id !== pair.pair_id &&
          p.is_reference &&
          p.canonical_model === pair.canonical_model &&
          p.api === pair.api
      ) ||
      eligible.find(
        (p) => p.pair_id !== pair.pair_id && p.is_reference && p.canonical_model === pair.canonical_model
      ) ||
      eligible.find(
        (p) => p.pair_id !== pair.pair_id && p.canonical_model === pair.canonical_model && p.api === pair.api
      ) ||
      eligible.find((p) => p.pair_id !== pair.pair_id && p.is_reference) ||
      eligible[0];
    if (matchingRef) refSel.value = matchingRef.pair_id;
    candSel.value = pair.pair_id;
    runCompare();
  }

  function populateCompareSelects() {
    const refSel = document.getElementById("cmp-ref");
    const candSel = document.getElementById("cmp-cand");
    const prevRef = refSel.value;
    const prevCand = candSel.value;
    clear(refSel);
    clear(candSel);

    const eligible = state.unfilteredPairs.filter((p) => p.has_api_rows);
    for (const p of eligible) {
      const label = `${p.provider}${p.is_reference ? " [эталон]" : ""} - ${p.canonical_model} (${p.api})`;
      refSel.appendChild(el("option", { value: p.pair_id, text: label }));
      candSel.appendChild(el("option", { value: p.pair_id, text: label }));
    }
    if (prevRef && eligible.some((p) => p.pair_id === prevRef)) {
      refSel.value = prevRef;
    } else {
      const defRef = eligible.find((p) => p.is_reference) || eligible[0];
      if (defRef) refSel.value = defRef.pair_id;
    }
    if (prevCand && eligible.some((p) => p.pair_id === prevCand)) {
      candSel.value = prevCand;
    } else {
      const refPair = eligible.find((p) => p.pair_id === refSel.value);
      const defCand =
        (refPair && eligible.find((p) => p.pair_id !== refPair.pair_id && p.canonical_model === refPair.canonical_model)) ||
        eligible.find((p) => p.pair_id !== refSel.value) ||
        eligible[0];
      if (defCand) candSel.value = defCand.pair_id;
    }
  }

  async function runCompare() {
    const refId = document.getElementById("cmp-ref").value;
    const candId = document.getElementById("cmp-cand").value;
    const box = document.getElementById("compare-result");
    clear(box);
    if (!refId || !candId) {
      box.appendChild(el("div", { class: "notice", text: "Выберите обе пары (эталон и кандидата) с данными API-проверок." }));
      return;
    }
    try {
      const data = await apiGet(`/v1/ui/compare?reference=${encodeURIComponent(refId)}&candidate=${encodeURIComponent(candId)}`);
      const cmp = data.comparison;
      const missingEntries = Object.entries(cmp.missing_vs_reference || {});
      const incEntries = Object.entries(cmp.inconclusive_vs_reference || {});
      const bothUnsup = Object.entries(cmp.both_unsupported || {});
      const refOnly = Object.entries(cmp.reference_only_issues || {});
      const bothSup = cmp.both_supported || [];

      if (data.warnings && data.warnings.length) {
        box.appendChild(el("div", { class: "notice", text: `Замечания к сравнению: ${data.warnings.join(", ")}` }));
      }

      box.appendChild(
        el(
          "div",
          { class: missingEntries.length ? "summary-banner has-missing" : "summary-banner all-match", style: "margin-top:12px;" },
          el("strong", { text: cmp.summary_line }),
          el("span", { class: "small", text: `${data.reference.provider} vs ${data.candidate.provider} (${data.candidate.canonical_model})` })
        )
      );

      const grid = el("div", { class: "compare-grid" });

      // Missing vs reference
      const missCard = el("div", { class: "card" }, el("h3", { text: `Не хватает кандидату (${missingEntries.length})` }), el("p", { class: "muted small", text: "Функции, которые работают на эталоне, но сломаны у кандидата (для ограничений роутера VseLLM)." }));
      if (missingEntries.length) {
        missCard.appendChild(
          el(
            "ul",
            { class: "cap-list" },
            ...missingEntries.map(([cap, reasons]) =>
              el("li", { class: "cap-item" }, el("strong", { class: "mono", text: cap }), el("span", { class: "pill pill-critical", text: reasons.join(", ") }))
            )
          )
        );
      } else {
        missCard.appendChild(el("p", { class: "small", style: "margin-top:8px;color:var(--ok-text);", text: "Пробелов против эталона не найдено." }));
      }
      grid.appendChild(missCard);

      // Both unsupported (model limitation)
      const unsupCard = el("div", { class: "card" }, el("h3", { text: `Не работает у обоих (${bothUnsup.length})` }), el("p", { class: "muted small", text: "Ограничение самой модели (падает и на эталоне, и у кандидата - не вина реверсера)." }));
      if (bothUnsup.length) {
        unsupCard.appendChild(
          el(
            "ul",
            { class: "cap-list" },
            ...bothUnsup.map(([cap, reasons]) =>
              el("li", { class: "cap-item" }, el("span", { class: "mono", text: cap }), el("span", { class: "pill pill-inconclusive", text: reasons.join(", ") }))
            )
          )
        );
      } else {
        unsupCard.appendChild(el("p", { class: "muted small", style: "margin-top:8px;", text: "Нет общих неподдерживаемых фич." }));
      }
      grid.appendChild(unsupCard);

      // Supported by both
      const supCard = el("div", { class: "card" }, el("h3", { text: `Поддержано обоими (${bothSup.length})` }), el("p", { class: "muted small", text: "Проверено и работает одинаково на эталоне и кандидате." }));
      supCard.appendChild(
        el(
          "div",
          { class: "cap-pills" },
          ...(bothSup.length ? bothSup.map((c) => el("span", { class: "pill pill-ok mono", text: c })) : [el("span", { class: "muted small", text: "Нет данных" })])
        )
      );
      grid.appendChild(supCard);

      if (incEntries.length || refOnly.length) {
        const extraCard = el("div", { class: "card" }, el("h3", { text: "Прочие расхождения" }));
        const ul = el("ul", { class: "cap-list" });
        for (const [cap, reasons] of incEntries) {
          ul.appendChild(el("li", { class: "cap-item" }, el("span", { class: "mono", text: `${cap} (не подтверждено у кандидата)` }), el("span", { class: "pill pill-warning", text: reasons.join(", ") })));
        }
        for (const [cap, reasons] of refOnly) {
          ul.appendChild(el("li", { class: "cap-item" }, el("span", { class: "mono", text: `${cap} (проблема только у эталона)` }), el("span", { class: "pill pill-inconclusive", text: reasons.join(", ") })));
        }
        extraCard.appendChild(ul);
        grid.appendChild(extraCard);
      }

      box.appendChild(grid);
    } catch (err) {
      box.appendChild(el("div", { class: "notice error", text: `Ошибка сравнения: ${err.message}` }));
    }
  }

  /* TAB 3: HISTORY */
  async function loadHistory() {
    const jobsWrap = document.getElementById("service-jobs-wrap");
    const monWrap = document.getElementById("monitor-samples-wrap");
    const kind = document.getElementById("h-kind").value;
    const status = document.getElementById("h-status").value;
    const mProv = document.getElementById("m-provider").value;

    const jq = new URLSearchParams({ limit: "30" });
    if (kind) jq.set("kind", kind);
    if (status) jq.set("status", status);

    const mq = new URLSearchParams({ limit: "40" });
    if (mProv) mq.set("provider", mProv);

    try {
      const [jobsData, monData] = await Promise.all([
        apiGet(`/v1/jobs?${jq.toString()}`).catch(() => ({ jobs: [] })),
        apiGet(`/v1/ui/monitor-samples?${mq.toString()}`).catch(() => ({ available: false, samples: [] })),
      ]);

      clear(jobsWrap);
      const jobs = jobsData.jobs || [];
      if (!jobs.length) {
        jobsWrap.appendChild(el("p", { class: "muted", text: "В service.sqlite нет прогонов по выбранным фильтрам." }));
      } else {
        const tbl = el(
          "table",
          null,
          el(
            "thead",
            null,
            el("tr", null, el("th", { text: "ID" }), el("th", { text: "Провайдер / Модель" }), el("th", { text: "Тип" }), el("th", { text: "Статус" }), el("th", { text: "Завершено" }))
          ),
          el(
            "tbody",
            null,
            ...jobs.map((j) =>
              el(
                "tr",
                { class: "clickable-row", onClick: () => loadJobDetail(j.id) },
                el("td", { class: "mono", text: `#${j.id}` }),
                el("td", null, el("div", { text: `${j.provider} / ${j.model}` }), el("div", { class: "small muted mono", text: `${j.target} (${j.api})` })),
                el("td", { class: "mono", text: j.kind }),
                el("td", null, el("span", { class: pillClass(j.status === "PASS" ? "OK" : j.status === "FAIL" ? "CRITICAL" : "INCONCLUSIVE"), text: j.status })),
                el("td", { class: "small", text: fmtTime(j.finished || j.scheduled) })
              )
            )
          )
        );
        jobsWrap.appendChild(tbl);
      }

      clear(monWrap);
      if (!monData.available || !(monData.samples || []).length) {
        monWrap.appendChild(el("p", { class: "muted", text: "Замеров monitor.sqlite нет." }));
      } else {
        const tbl = el(
          "table",
          null,
          el(
            "thead",
            null,
            el("tr", null, el("th", { text: "Время" }), el("th", { text: "Провайдер / Модель" }), el("th", { text: "Сценарий" }), el("th", { text: "Итог" }), el("th", { text: "TTFT / Total" }))
          ),
          el(
            "tbody",
            null,
            ...monData.samples.map((s) =>
              el(
                "tr",
                null,
                el("td", { class: "small", text: fmtTime(s.at) }),
                el("td", null, el("div", { text: `${s.provider} / ${s.canonical_model || s.model}` }), el("div", { class: "small muted mono", text: s.target })),
                el("td", { class: "mono", text: s.scenario || "-" }),
                el("td", null, el("span", { class: pillClass(s.outcome === "ok" ? "OK" : "CRITICAL"), text: s.outcome })),
                el("td", { class: "mono small", text: `${fmtNum(s.ttft_ms, " мс")} / ${fmtNum(s.total_ms, " мс")}` })
              )
            )
          )
        );
        monWrap.appendChild(tbl);
      }
    } catch (err) {
      showToast(`Ошибка загрузки истории: ${err.message}`, true);
    }
  }

  async function loadJobDetail(jobId) {
    const box = document.getElementById("job-detail-box");
    box.classList.remove("hidden");
    clear(box);
    box.appendChild(el("p", { class: "muted small", text: `Загрузка задания #${jobId}...` }));
    try {
      const data = await apiGet(`/v1/jobs/${jobId}`);
      const j = data.job;
      clear(box);
      box.appendChild(
        el(
          "div",
          { class: "dim-head" },
          el("strong", { text: `Задание #${j.id}: ${j.provider} / ${j.model} (${j.kind})` }),
          el("button", { type: "button", class: "btn btn-ghost btn-sm", text: "Скрыть", onClick: () => box.classList.add("hidden") })
        )
      );
      const steps = (j.result && j.result.steps) || [];
      box.appendChild(
        el(
          "div",
          { class: "kv-list", style: "margin-top:6px;" },
          kvRow("Статус / Причина", `${j.status}${j.reason ? ` (${j.reason})` : ""}`),
          kvRow("Вызовы / Длительность", `${j.calls ?? 0} из ${j.planned_calls} | ${fmtNum(j.elapsed_ms, " мс")}`),
          kvRow("Оценка бюджета", `$${j.estimated_usd} (резерв: $${j.reserved_usd})`),
          ...steps.map((s) => kvRow(`Шаг ${s.kind}`, `${s.status}${s.reason ? ` (${s.reason})` : ""}, вызовов: ${s.calls ?? 0}`))
        )
      );
    } catch (err) {
      clear(box);
      box.appendChild(el("div", { class: "notice error", text: `Ошибка чтения задания: ${err.message}` }));
    }
  }

  /* TAB 4: MANAGE & /MODELS */
  async function loadManage() {
    try {
      const [status, settings, provs, overview] = await Promise.all([
        apiGet("/v1/ui/status"),
        apiGet("/v1/settings").catch(() => null),
        apiGet("/v1/ui/providers"),
        apiGet("/v1/overview").catch(() => null),
      ]);
      state.status = status;
      state.settings = settings;
      state.providers = provs.providers || [];
      state.overview = overview;
      renderStatusBadges();
      renderOverviewBox();
      renderTargetsTable();
      renderProvidersPanel();
    } catch (err) {
      showToast(`Ошибка загрузки управления: ${err.message}`, true);
    }
  }

  function renderOverviewBox() {
    const box = document.getElementById("overview-box");
    clear(box);
    const st = state.status;
    const ov = state.overview;
    const btn = document.getElementById("btn-toggle-schedule");
    btn.textContent = st && st.service_enabled ? "Поставить расписание на паузу" : "Включить расписание";
    btn.disabled = !st || !st.service_configured;

    const addBtn = document.getElementById("btn-add-models");
    if (addBtn) {
      addBtn.disabled = !st || !st.service_available;
      addBtn.title = st && !st.service_available ? "Для сохранения целей запустите сервер с --service-db" : "";
    }
    if (!ov) {
      box.appendChild(el("p", { class: "muted small", text: "База service.sqlite еще не настроена (добавьте модели справа или подключите готовую БД)." }));
      return;
    }
    box.appendChild(
      el(
        "div",
        { class: "kv-list" },
        kvRow("Режим сервиса", ov.mode),
        kvRow("Ревизия настроек", String(ov.revision)),
        kvRow("Статус расписания", ov.enabled ? "АКТИВНО" : "НА ПАУЗЕ"),
        kvRow("Месячный резерв", `${ov.reserved_calls} выз. / $${ov.reserved_usd} (лимит: ${ov.monthly_calls || "-"} выз. / $${ov.monthly_budget_usd || "-"})`),
        kvRow("Последний тик", fmtTime(ov.last_tick))
      )
    );
  }

  function renderTargetsTable() {
    const wrap = document.getElementById("targets-table-wrap");
    clear(wrap);
    const targets = (state.settings && state.settings.settings && state.settings.settings.targets) || [];
    if (!targets.length) {
      wrap.appendChild(el("p", { class: "muted small", text: "Целей в service.sqlite пока нет." }));
      return;
    }
    const tbl = el(
      "table",
      null,
      el("thead", null, el("tr", null, el("th", { text: "Цель" }), el("th", { text: "Модель / API" }), el("th", { text: "Действие" }))),
      el(
        "tbody",
        null,
        ...targets.map((t) =>
          el(
            "tr",
            null,
            el("td", null, el("div", { class: "mono", text: t.id }), el("div", { class: "small muted", text: t.provider })),
            el("td", null, el("div", { text: t.model }), el("div", { class: "small muted mono", text: `${t.api} (${(t.cases || []).length} сценариев)` })),
            el(
              "td",
              null,
              el("button", {
                type: "button",
                class: "btn btn-secondary btn-sm",
                text: "Проверить",
                title: "Запустить разовую проверку API + Quality + Dubias",
                onClick: () => triggerOnboarding(t.id),
              })
            )
          )
        )
      )
    );
    wrap.appendChild(tbl);
  }

  function renderProvidersPanel() {
    const list = document.getElementById("providers-list");
    const sel = document.getElementById("models-provider");
    const prev = sel.value;
    clear(list);
    clear(sel);

    if (!state.providers.length) {
      list.appendChild(el("p", { class: "muted small", text: "Провайдеры не заданы в ui.json. Передайте --config ui.example.json при запуске." }));
      return;
    }
    for (const p of state.providers) {
      list.appendChild(
        el(
          "div",
          { class: "provider-card" },
          el(
            "div",
            null,
            el("strong", { text: p.name }),
            p.reference ? el("span", { class: "pill pill-ref", style: "margin-left:6px;", text: "эталон" }) : null,
            el("div", { class: "small muted mono", text: `${p.base_url} (${p.apis.join(", ")})` })
          ),
          el("span", {
            class: p.key_configured ? "pill pill-ok" : "pill pill-inconclusive",
            text: p.key_configured ? `${p.key_env}: задан` : `${p.key_env || "ключ"}: не задан`,
          })
        )
      );
      sel.appendChild(el("option", { value: p.name, text: p.name }));
    }
    if (prev && state.providers.some((p) => p.name === prev)) sel.value = prev;
    syncModelsApiOptions();
  }

  function syncModelsApiOptions() {
    const provName = document.getElementById("models-provider").value;
    const prov = state.providers.find((p) => p.name === provName);
    const apiSel = document.getElementById("models-api");
    if (!prov) return;
    clear(apiSel);
    for (const a of prov.apis) {
      apiSel.appendChild(el("option", { value: a, text: a }));
    }
  }

  function setModelsNotice(text, kind = "") {
    const box = document.getElementById("models-notice");
    if (!text) {
      box.classList.add("hidden");
      return;
    }
    box.textContent = text;
    box.className = kind ? `notice ${kind}` : "notice";
  }

  async function fetchModelsForSelectedProvider() {
    const prov = document.getElementById("models-provider").value;
    if (!prov) return;
    setModelsNotice("Запрашиваю /models...", "info");
    try {
      const data = await apiGet(`/v1/ui/models?provider=${encodeURIComponent(prov)}`);
      state.fetchedModels = data.models || [];
      state.fetchedProvider = prov;
      state.selectedModels.clear();
      setModelsNotice(`Загружено моделей у ${prov}: ${state.fetchedModels.length}. Отметьте нужные галочками и нажмите "Добавить выбранные".`, "info");
      document.getElementById("models-picker-area").classList.remove("hidden");
      renderModelsPicker();
    } catch (err) {
      document.getElementById("models-picker-area").classList.add("hidden");
      if (err.message === "live_mode_required") {
        setModelsNotice("Опрос /models доступен только при запуске панели с флагом --live (и ключами в .env). Сейчас панель работает в безопасном офлайн-режиме.");
      } else if (err.message === "missing_api_key") {
        setModelsNotice("Не задана переменная окружения с API-ключом для выбранного провайдера.", "error");
      } else {
        setModelsNotice(`Не удалось получить /models: ${err.message}`, "error");
      }
    }
  }

  function renderModelsPicker() {
    const wrap = document.getElementById("models-list-wrap");
    clear(wrap);
    const q = (document.getElementById("models-search").value || "").trim().toLowerCase();
    const api = document.getElementById("models-api").value;
    const visible = state.fetchedModels.filter((m) => !q || m.id.toLowerCase().includes(q) || m.canonical_model.toLowerCase().includes(q));
    if (!visible.length) {
      wrap.appendChild(el("p", { class: "muted small", style: "padding:10px;", text: "Ничего не найдено." }));
      return;
    }
    for (const m of visible.slice(0, 200)) {
      const already = (m.configured_apis || []).includes(api);
      const cb = el("input", {
        type: "checkbox",
        checked: state.selectedModels.has(m.id),
        disabled: already,
        onChange: (ev) => {
          if (ev.target.checked) state.selectedModels.add(m.id);
          else state.selectedModels.delete(m.id);
        },
      });
      wrap.appendChild(
        el(
          "div",
          { class: "model-option" },
          el("label", null, cb, el("span", { class: "mono", text: m.id })),
          already
            ? el("span", { class: "pill pill-ok", text: `уже в ${api}` })
            : m.openrouter_model
              ? el("span", { class: "small muted mono", text: `OR: ${m.openrouter_model}` })
              : null
        )
      );
    }
  }

  async function addSelectedModels() {
    const models = Array.from(state.selectedModels);
    if (!models.length) {
      showToast("Отметьте галочками хотя бы одну модель.", true);
      return;
    }
    const api = document.getElementById("models-api").value;
    const revision = state.settings ? state.settings.revision : 0;
    try {
      const res = await apiWrite("/v1/ui/targets/add", "POST", {
        provider: state.fetchedProvider,
        models,
        api,
        revision,
      });
      state.selectedModels.clear();
      if (res.paused_by_configure) {
        setModelsNotice(
          `Добавлено целей: ${res.added.length}. По правилу безопасности KYA расписание поставлено на паузу - нажмите "Включить расписание", когда будете готовы.`,
          "info"
        );
      }
      showToast(`Добавлено моделей: ${res.added.length}`);
      await refreshAll();
      if (state.fetchedProvider) renderModelsPicker();
    } catch (err) {
      if (err.message === "job_running") {
        setModelsNotice("Сейчас идет активная проверка (RUNNING). Дождитесь ее завершения перед изменением списка моделей.", "error");
      } else {
        showToast(`Ошибка добавления моделей: ${err.message}`, true);
      }
    }
  }

  async function toggleSchedule() {
    if (!state.settings) return;
    const nextEnabled = !state.settings.enabled;
    try {
      await apiWrite("/v1/schedule", "PUT", {
        revision: state.settings.revision,
        enabled: nextEnabled,
      });
      showToast(nextEnabled ? "Расписание включено." : "Расписание поставлено на паузу.");
      await refreshAll();
    } catch (err) {
      showToast(`Не удалось изменить расписание: ${err.message}`, true);
    }
  }

  async function triggerOnboarding(targetId) {
    try {
      const settings = await apiGet("/v1/settings");
      if (!settings.enabled) {
        showToast("Сначала включите расписание на вкладке 'Управление', чтобы поставить проверку в очередь.", true);
        return;
      }
      const res = await apiWrite("/v1/onboarding", "POST", {
        revision: settings.revision,
        target: targetId,
      });
      const job = res && res.job;
      if (job && job.status === "QUEUED") {
        showToast(`Проверка (API + Quality + Dubias) для ${targetId} поставлена в очередь (#${job.id}).`);
        if (!pollTimer) {
          pollTimer = setInterval(refreshAll, 5000);
        }
      } else if (job) {
        showToast(
          `Цель ${targetId} уже проверялась сегодня (статус: ${job.status}, задание #${job.id}). Новая проверка не запускалась.`
        );
      } else {
        showToast(`Запрос проверки для ${targetId} обработан.`);
      }
      await refreshAll();
    } catch (err) {
      showToast(`Не удалось запустить проверку: ${err.message}`, true);
    }
  }

  async function triggerTick() {
    try {
      await apiWrite("/v1/ui/tick", "POST", { sync: false });
      showToast("Воркер пробужден.");
      setTimeout(refreshAll, 800);
    } catch (err) {
      showToast(`Ошибка тика: ${err.message}`, true);
    }
  }

  async function loadMatrix() {
    const q = new URLSearchParams();
    if (state.filters.provider) q.set("provider", state.filters.provider);
    if (state.filters.model) q.set("model", state.filters.model);
    if (state.filters.api) q.set("api", state.filters.api);
    if (state.filters.status) q.set("status", state.filters.status);
    const [filtered, unfiltered] = await Promise.all([
      apiGet(`/v1/ui/matrix?${q.toString()}`),
      q.toString() ? apiGet("/v1/ui/matrix") : Promise.resolve(null),
    ]);
    state.matrix = filtered;
    state.unfilteredPairs = (unfiltered || filtered).pairs || [];
    renderKpiStrip();
    syncMatrixFacetSelects();
    renderMatrixTable();
    if (state.activeTab === "compare") populateCompareSelects();
  }

  async function refreshAll() {
    try {
      state.status = await apiGet("/v1/ui/status");
      renderStatusBadges();
      await loadMatrix();
      if (state.activeTab === "history") await loadHistory();
      if (state.activeTab === "manage") await loadManage();
      document.getElementById("last-updated").textContent = `Обновлено: ${new Date().toLocaleTimeString("ru-RU")}`;
    } catch (err) {
      showToast(`Ошибка обновления данных: ${err.message}`, true);
    }
  }

  function bindEvents() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.getElementById("btn-refresh").addEventListener("click", refreshAll);

    let modelTimer = null;
    document.getElementById("f-model").addEventListener("input", (ev) => {
      state.filters.model = ev.target.value;
      clearTimeout(modelTimer);
      modelTimer = setTimeout(loadMatrix, 200);
    });
    document.getElementById("f-provider").addEventListener("change", (ev) => {
      state.filters.provider = ev.target.value;
      loadMatrix();
    });
    document.getElementById("f-api").addEventListener("change", (ev) => {
      state.filters.api = ev.target.value;
      loadMatrix();
    });
    document.getElementById("f-status").addEventListener("change", (ev) => {
      state.filters.status = ev.target.value;
      loadMatrix();
    });
    document.getElementById("btn-clear-filters").addEventListener("click", () => {
      state.filters = { provider: "", model: "", api: "", status: "" };
      document.getElementById("f-model").value = "";
      document.getElementById("f-provider").value = "";
      document.getElementById("f-api").value = "";
      document.getElementById("f-status").value = "";
      loadMatrix();
    });

    document.getElementById("btn-close-drawer").addEventListener("click", closePairDrawer);
    document.getElementById("drawer-backdrop").addEventListener("click", closePairDrawer);

    document.getElementById("btn-run-compare").addEventListener("click", runCompare);
    document.getElementById("btn-swap-compare").addEventListener("click", () => {
      const r = document.getElementById("cmp-ref");
      const c = document.getElementById("cmp-cand");
      const tmp = r.value;
      r.value = c.value;
      c.value = tmp;
      runCompare();
    });

    document.getElementById("h-kind").addEventListener("change", loadHistory);
    document.getElementById("h-status").addEventListener("change", loadHistory);
    document.getElementById("m-provider").addEventListener("change", loadHistory);

    document.getElementById("btn-toggle-schedule").addEventListener("click", toggleSchedule);
    document.getElementById("btn-tick").addEventListener("click", triggerTick);
    document.getElementById("models-provider").addEventListener("change", syncModelsApiOptions);
    document.getElementById("models-api").addEventListener("change", renderModelsPicker);
    document.getElementById("btn-fetch-models").addEventListener("click", fetchModelsForSelectedProvider);
    document.getElementById("models-search").addEventListener("input", renderModelsPicker);
    document.getElementById("btn-add-models").addEventListener("click", addSelectedModels);
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    refreshAll();
  });
})();
