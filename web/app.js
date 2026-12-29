import { SENTIMENTS as sentiments, validateReport as validateData } from "./report-data.mjs";

"use strict";

(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const state = { field: "pros", highlighted: null, data: null };
  const tooltip = $("#chart-tooltip");
  let tooltipOwner = null;
  let activeRequest = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const percent = (count, total) => total ? (100 * count / total).toFixed(1) : "0.0";
  const capitalize = (value) => value.charAt(0).toUpperCase() + value.slice(1);

  function positionTooltip(event, owner) {
    const bounds = owner.getBoundingClientRect();
    const x = event?.clientX ?? bounds.left + bounds.width / 2;
    const y = event?.clientY ?? bounds.top;
    const width = tooltip.offsetWidth;
    const height = tooltip.offsetHeight;
    const left = Math.min(Math.max(16, x + 14), Math.max(16, window.innerWidth - width - 16));
    const below = y + 18;
    const top = below + height < window.innerHeight - 12 ? below : Math.max(12, y - height - 14);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }

  function hideTooltip() {
    tooltip.hidden = true;
    tooltipOwner?.removeAttribute("aria-describedby");
    tooltipOwner = null;
  }

  function attachTooltip(node, title, value, description) {
    function show(event) {
      tooltipOwner?.removeAttribute("aria-describedby");
      tooltip.replaceChildren(element("strong", "", title), element("span", "", value));
      if (description) tooltip.append(element("small", "", description));
      tooltip.hidden = false;
      tooltipOwner = node;
      node.setAttribute("aria-describedby", "chart-tooltip");
      positionTooltip(event, node);
    }
    node.addEventListener("pointerenter", (event) => { if (event.pointerType !== "touch") show(event); });
    node.addEventListener("pointermove", (event) => { if (tooltipOwner === node) positionTooltip(event, node); });
    node.addEventListener("pointerleave", () => { if (document.activeElement !== node) hideTooltip(); });
    node.addEventListener("focus", () => show(null));
    node.addEventListener("blur", hideTooltip);
    node.addEventListener("click", () => show(null));
  }

  function renderHero() {
    const pros = state.data.fields.find((field) => field.id === "pros");
    const cons = state.data.fields.find((field) => field.id === "cons");
    for (const [id, count, total] of [["positive", pros.sentiment.positive, pros.available], ["negative", cons.sentiment.negative, cons.available]]) {
      const value = percent(count, total);
      $("#hero-" + id).replaceChildren(document.createTextNode(value), element("span", "", "%"));
      $("#hero-" + id + "-bar").style.width = value + "%";
    }
    const formatDate = (date) => new Intl.DateTimeFormat("en-GB", { month: "short", year: "numeric", timeZone: "UTC" }).format(new Date(date + "T12:00:00Z")).toUpperCase();
    $("#date-range").textContent = `${formatDate(state.data.meta.period.start)} — ${formatDate(state.data.meta.period.end)}`;
  }

  function chartUrl(path) {
    return `./${path}?v=${state.data.meta.sourceSha256.slice(0, 12)}`;
  }

  function renderThemes() {
    hideTooltip();
    const field = state.data.fields.find((item) => item.id === state.field);
    const fragment = document.createDocumentFragment();
    for (const theme of field.themes) {
      const row = element("button", "theme-row");
      row.type = "button";
      row.dataset.theme = theme.id;
      row.classList.toggle("is-highlighted", theme.id === state.highlighted);
      row.setAttribute("aria-label", `${theme.title}: ${theme.count} of ${field.available} entries, ${theme.percent.toFixed(1)} percent; ${theme.assignmentPercent.toFixed(1)} percent of theme assignments`);
      const track = element("span", "theme-track");
      const fill = element("span", "theme-fill");
      fill.style.width = `${theme.percent}%`;
      fill.style.backgroundColor = theme.color;
      track.append(fill);
      row.append(element("span", "theme-name", theme.title), track, element("span", "theme-value", `${theme.percent.toFixed(1)}%`));
      attachTooltip(row, theme.title, `${theme.count}/${field.available} nonblank entries · ${theme.percent.toFixed(1)}%`,
        `Pie share: ${theme.count}/${field.themeAssignments} theme assignments · ${theme.assignmentPercent.toFixed(1)}%. Labels come from the revised CSV.`);
      fragment.append(row);
    }
    if (!field.themes.length) fragment.append(element("p", "caption", "No stored theme assignments for this field."));
    $("#theme-chart").replaceChildren(fragment);
    $("#theme-chart").setAttribute("aria-label", `Revised Glassdoor themes in ${field.title.toLowerCase()}`);
    $("#theme-sample").textContent = `${field.available} nonblank entries · ${field.coverage.labeled} with themes`;
    $("#theme-panel").setAttribute("aria-labelledby", `theme-tab-${state.field}`);
    for (const tab of $$("#theme-tabs [role=tab]")) {
      const selected = tab.dataset.field === state.field;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    const image = $("#theme-pie");
    image.src = chartUrl(field.charts.themes);
    image.alt = `${field.title}: share of ${field.themeAssignments} theme assignments. ` +
      field.themes.map((theme) => `${theme.title}: ${theme.assignmentPercent.toFixed(1)} percent`).join("; ");
    $("#theme-pie-title").textContent = `${field.title}: assignment share.`;
    $("#theme-pie-caption").textContent = `${field.themeAssignments} assignments across ${field.coverage.labeled} labeled entries.`;
    $("#theme-coverage").replaceChildren(
      element("strong", "", `${field.coverage.percent.toFixed(1)}% theme coverage`),
      element("span", "", `${field.coverage.unlabeled} nonblank entries without a theme · ${field.missing} missing text`),
    );
  }

  function renderSentiment() {
    const fragment = document.createDocumentFragment();
    for (const field of state.data.fields) {
      const card = element("article", "sentiment-pie-card");
      card.append(element("h4", "", field.title), element("p", "caption", `${field.available} nonblank entries`));
      const image = element("img", "sentiment-pie-image");
      image.src = chartUrl(field.charts.sentiment);
      image.width = 450;
      image.height = 450;
      image.loading = "lazy";
      image.alt = `${field.title} sentiment: ` + sentiments.map((label) => `${field.sentiment[label]} ${label} (${percent(field.sentiment[label], field.available)} percent)`).join(", ");
      card.append(image);
      const legend = element("div", "sentiment-card-legend");
      for (const label of sentiments) {
        const count = field.sentiment[label];
        const value = percent(count, field.available);
        const entry = element("button", "sentiment-legend-entry");
        entry.type = "button";
        const dot = element("i", `legend-dot ${label}`);
        dot.setAttribute("aria-hidden", "true");
        entry.append(dot, element("span", "", capitalize(label)), element("strong", "", `${value}%`));
        entry.setAttribute("aria-label", `${field.title}: ${count} ${label} entries, ${value} percent`);
        attachTooltip(entry, `${field.title} · ${capitalize(label)}`, `${count} of ${field.available} entries · ${value}%`,
          "This is a share of entries, not an individual model confidence score.");
        legend.append(entry);
      }
      card.append(legend, element("p", "caption sentiment-missing", `${field.missing} missing text ${field.missing === 1 ? "entry" : "entries"} excluded`));
      fragment.append(card);
    }
    $("#sentiment-chart").replaceChildren(fragment);

    const table = element("table");
    table.append(element("caption", "", "Saved sentiment predictions by review field"));
    const head = element("thead");
    const header = element("tr");
    for (const label of ["Field", "Positive", "Neutral", "Negative", "Missing"]) {
      const th = element("th", "", label);
      th.scope = "col";
      header.append(th);
    }
    head.append(header);
    const body = element("tbody");
    for (const field of state.data.fields) {
      const row = element("tr");
      const th = element("th", "", field.title);
      th.scope = "row";
      row.append(th);
      for (const label of sentiments) row.append(element("td", "", field.sentiment[label]));
      row.append(element("td", "", field.missing));
      body.append(row);
    }
    table.append(head, body);
    $("#sentiment-counts").replaceChildren(table);
  }

  function renderFocusedIssues() {
    for (const [theme, id] of [["workplace_politics", "politics-count"], ["physical_demand", "physical-count"]]) {
      const issue = state.data.focusedIssues[theme];
      $(`#${id}`).textContent = `${issue.reviewCount} reviews · ${issue.fieldCount} labeled fields`;
    }
  }

  async function loadData() {
    activeRequest?.abort();
    activeRequest = new AbortController();
    const signal = activeRequest.signal;
    $("#retry-data").disabled = true;
    try {
      const response = await fetch("./data/analysis.json", { cache: "no-cache", signal });
      if (!response.ok) throw new Error(`Could not load analysis (${response.status}).`);
      const data = await response.json();
      validateData(data);
      state.data = data;
      renderHero();
      renderThemes();
      renderSentiment();
      renderFocusedIssues();
      $("#data-error").hidden = true;
      document.documentElement.dataset.resultsLoaded = "true";
    } catch (error) {
      if (error.name === "AbortError") return;
      console.error("Analysis could not be loaded:", error);
      $("#data-error").hidden = false;
      $("#theme-sample").textContent = "Results unavailable. Use Try again below.";
      $("#data-error").scrollIntoView({ block: "center", behavior: "smooth" });
    } finally {
      $("#retry-data").disabled = false;
    }
  }

  $("#theme-tabs").addEventListener("click", (event) => {
    const button = event.target.closest("[role=tab]");
    if (!button || !state.data) return;
    state.field = button.dataset.field;
    state.highlighted = null;
    renderThemes();
  });
  $("#theme-tabs").addEventListener("keydown", (event) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key) || !state.data) return;
    const tabs = $$("#theme-tabs [role=tab]");
    const current = tabs.indexOf(document.activeElement);
    if (current < 0) return;
    event.preventDefault();
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (current + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    state.field = tabs[next].dataset.field;
    state.highlighted = null;
    renderThemes();
    tabs[next].focus();
  });
  $$("[data-focus-theme]").forEach((button) => button.addEventListener("click", () => {
    if (!state.data) return;
    state.field = "cons";
    state.highlighted = state.data.focusedIssues[button.dataset.focusTheme].theme;
    renderThemes();
    $("#themes").scrollIntoView({ behavior: "smooth", block: "start" });
    const target = $$(".theme-row").find((row) => row.dataset.theme === state.highlighted);
    target?.focus({ preventScroll: true });
  }));
  $("#counts-toggle").addEventListener("click", () => {
    const button = $("#counts-toggle");
    const open = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", String(open));
    button.replaceChildren(document.createTextNode(open ? "Hide exact counts " : "View exact counts "), element("span", "", open ? "−" : "↗"));
    $("#sentiment-counts").hidden = !open;
    hideTooltip();
  });
  $("#retry-data").addEventListener("click", loadData);

  const menuToggle = $("#menu-toggle");
  function closeMenu() {
    menuToggle.setAttribute("aria-expanded", "false");
    menuToggle.setAttribute("aria-label", "Open navigation");
    $("#mobile-nav").hidden = true;
  }
  menuToggle.addEventListener("click", () => {
    const open = menuToggle.getAttribute("aria-expanded") !== "true";
    menuToggle.setAttribute("aria-expanded", String(open));
    menuToggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    $("#mobile-nav").hidden = !open;
  });
  $$("#mobile-nav a").forEach((link) => link.addEventListener("click", closeMenu));
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    hideTooltip();
    if (menuToggle.getAttribute("aria-expanded") === "true") { closeMenu(); menuToggle.focus(); }
  });
  document.addEventListener("pointerdown", (event) => {
    if (tooltipOwner && !tooltipOwner.contains(event.target)) hideTooltip();
  });
  window.addEventListener("scroll", hideTooltip, { passive: true });
  window.addEventListener("resize", () => { hideTooltip(); if (window.innerWidth > 620) closeMenu(); });

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        for (const link of $$(".desktop-nav a")) {
          const active = link.hash === `#${entry.target.id}`;
          link.classList.toggle("active", active);
          if (active) link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        }
      }
    }, { rootMargin: "-15% 0px -60% 0px" });
    ["about", "themes", "sentiment", "next"].forEach((id) => observer.observe(document.getElementById(id)));
  }

  loadData();
})();
