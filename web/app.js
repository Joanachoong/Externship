"use strict";

(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  const fieldIds = ["review_pros", "review_cons", "summary", "advice_to_management"];
  const sentiments = ["positive", "neutral", "negative"];
  const methodLabels = { keyword: "Keyword baseline", zero_shot: "Zero-shot", bertopic_mapped: "BERTopic · mapped" };
  const state = { field: "review_pros", method: "keyword", highlighted: null, data: null };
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

  function validateData(data) {
    if (!data.meta || !Array.isArray(data.themes) || data.themes.length !== 9 || !Array.isArray(data.ratings) || !Array.isArray(data.distributions)) {
      throw new Error("The analysis data has an unexpected structure.");
    }
    for (const id of fieldIds) {
      const field = data.fields?.find((item) => item.id === id);
      if (!field || !Number.isInteger(field.available) || field.available < 0 || !Number.isInteger(field.missing) || field.missing < 0 || field.available + field.missing !== data.meta.reviewCount || !Array.isArray(field.topics)) {
        throw new Error(`Incomplete results for ${id}.`);
      }
      for (const label of sentiments) {
        if (!Number.isInteger(field.sentiment?.[label]) || field.sentiment[label] < 0) throw new Error(`Invalid sentiment count for ${id}.`);
      }
      if (sentiments.reduce((sum, label) => sum + field.sentiment[label], 0) !== field.available) throw new Error(`Sentiment totals do not match ${id}.`);
      for (const method of Object.keys(methodLabels)) {
        const rows = data.distributions.filter((row) => row.field === id && row.method === method);
        if (rows.length !== data.themes.length || new Set(rows.map((row) => row.theme)).size !== data.themes.length) throw new Error(`Incomplete ${method} distribution for ${id}.`);
        for (const row of rows) {
          if (!data.themes.some((theme) => theme.id === row.theme) || !Number.isInteger(row.count) || row.count < 0 || row.count > field.available || !Number.isFinite(row.percent) || Math.abs(row.percent - Number(percent(row.count, field.available))) > .011) throw new Error(`Inconsistent theme result for ${id}.`);
        }
      }
    }
  }

  function renderHero() {
    const pros = state.data.fields.find((field) => field.id === "review_pros");
    const cons = state.data.fields.find((field) => field.id === "review_cons");
    for (const [id, count, total] of [["positive", pros.sentiment.positive, pros.available], ["negative", cons.sentiment.negative, cons.available]]) {
      const value = percent(count, total);
      $("#hero-" + id).replaceChildren(document.createTextNode(value), element("span", "", "%"));
      $("#hero-" + id + "-bar").style.width = value + "%";
    }
    const formatDate = (date) => new Intl.DateTimeFormat("en-GB", { month: "short", year: "numeric", timeZone: "UTC" }).format(new Date(date + "T12:00:00Z")).toUpperCase();
    $("#date-range").textContent = `${formatDate(state.data.meta.period.start)} — ${formatDate(state.data.meta.period.end)}`;
  }

  function renderRatings() {
    const fragment = document.createDocumentFragment();
    for (const rating of state.data.ratings) {
      const row = element("div", "rating-row");
      row.tabIndex = 0;
      row.setAttribute("aria-label", `${rating.title}: ${rating.mean.toFixed(2)} out of 5, based on ${rating.available} ratings`);
      row.append(element("span", "", rating.title));
      const track = element("div", "rating-track");
      const fill = element("span", "rating-fill");
      fill.style.width = `${rating.mean * 20}%`;
      track.append(fill);
      row.append(track, element("span", "rating-value", rating.mean.toFixed(2)));
      attachTooltip(row, rating.title, `${rating.mean.toFixed(2)} / 5 · ${rating.available} rated responses`, `${rating.missing} unrated or missing. ${rating.counts.map((count, index) => `${index + 1}★: ${count}`).join(" · ")}`);
      fragment.append(row);
    }
    $("#ratings-chart").replaceChildren(fragment);
    $("#overall-mean").textContent = state.data.ratings.find((rating) => rating.id === "rating_overall").mean.toFixed(2);
  }

  function renderThemes() {
    hideTooltip();
    const field = state.data.fields.find((item) => item.id === state.field);
    const themeLookup = new Map(state.data.themes.map((theme) => [theme.id, theme]));
    const rows = state.data.distributions.filter((row) => row.field === state.field && row.method === state.method).sort((a, b) => b.count - a.count || a.theme.localeCompare(b.theme));
    const chart = $("#theme-chart");
    const fragment = document.createDocumentFragment();
    for (const result of rows) {
      const theme = themeLookup.get(result.theme);
      const row = element("button", "theme-row");
      row.type = "button";
      row.dataset.theme = result.theme;
      row.classList.toggle("is-highlighted", result.theme === state.highlighted);
      row.setAttribute("aria-label", `${theme.title}: ${result.count} of ${field.available} ${field.title.toLowerCase()} entries, ${result.percent.toFixed(1)} percent`);
      const track = element("span", "theme-track");
      const fill = element("span", "theme-fill");
      fill.style.width = `${result.percent}%`;
      track.append(fill);
      row.append(element("span", "theme-name", theme.title), track, element("span", "theme-value", `${result.percent.toFixed(1)}%`));
      attachTooltip(row, theme.title, `${result.count} of ${field.available} entries · ${result.percent.toFixed(1)}%`, theme.description);
      fragment.append(row);
    }
    chart.replaceChildren(fragment);
    chart.setAttribute("aria-label", `${methodLabels[state.method]} themes in ${field.title.toLowerCase()}`);
    $("#theme-sample").textContent = `${field.available} nonblank entries · ${field.title}`;
    $("#theme-note").textContent = {
      keyword: "Share of nonblank entries matching each keyword theme. An entry can have several themes.",
      zero_shot: "Predefined themes with zero-shot relevance ≥ 0.5. Scores and assignments are exploratory.",
      bertopic_mapped: "Discovered topics mapped to the nine themes. Automatic mappings are provisional."
    }[state.method];
    $("#theme-panel").setAttribute("aria-labelledby", `theme-tab-${state.field}`);
    for (const tab of $$("#theme-tabs [role=tab]")) {
      const selected = tab.dataset.field === state.field;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    renderTopics(field);
  }

  function renderTopics(field) {
    function topicItem(topic) {
      const article = element("article", "topic-item");
      article.append(element("h4", "", topic.title), element("p", "topic-count", `${topic.count} ${topic.count === 1 ? "entry" : "entries"} assigned`));
      const keywordText = topic.keywords.slice(0, 3).join(" · ");
      article.append(element("p", "topic-keywords", keywordText));
      return article;
    }
    $("#topic-list").replaceChildren(...field.topics.slice(0, 3).map(topicItem));
    $("#more-topic-list").replaceChildren(...field.topics.slice(3).map(topicItem));
    const more = $("#more-topics");
    more.open = false;
    more.hidden = field.topics.length <= 3;
    more.querySelector("summary").replaceChildren(document.createTextNode(`${Math.max(0, field.topics.length - 3)} more topic groups`), element("span", "", "↗"));
    $("#topics-title").setAttribute("aria-label", `Discovered BERTopic groups in ${field.title.toLowerCase()}`);
  }

  function renderSentiment() {
    const fragment = document.createDocumentFragment();
    for (const field of state.data.fields) {
      const row = element("div", "sentiment-row");
      const label = element("div", "sentiment-label");
      label.append(element("strong", "", field.title), element("small", "", `${field.available} entries`));
      const bar = element("div", "stacked-bar");
      bar.setAttribute("role", "group");
      bar.setAttribute("aria-label", `${field.title} sentiment distribution`);
      for (const sentiment of sentiments) {
        const count = field.sentiment[sentiment];
        const value = percent(count, field.available);
        if (!count) continue;
        const segment = element("button", `sentiment-segment ${sentiment}`, Number(value) >= 11 ? `${value}%` : "");
        segment.type = "button";
        segment.style.flex = String(count);
        segment.setAttribute("aria-label", `${field.title}: ${count} ${sentiment} entries, ${value} percent`);
        attachTooltip(segment, `${field.title} · ${capitalize(sentiment)}`, `${count} of ${field.available} entries · ${value}%`, `${field.missing} missing ${field.missing === 1 ? "response" : "responses"} excluded from percentages.`);
        bar.append(segment);
      }
      row.append(label, bar, element("span", "missing-label", field.missing ? `${field.missing} missing` : "No missing text"));
      fragment.append(row);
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
    for (const [theme, id] of [["workplace_politics", "politics-count"], ["bathroom_access", "bathroom-count"]]) {
      const issue = state.data.focusedIssues[theme];
      $(`#${id}`).textContent = `${issue.reviewCount} reviews · ${issue.fieldCount} matched fields`;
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
      renderRatings();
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
  $("#theme-method").addEventListener("change", (event) => {
    state.method = event.target.value;
    state.highlighted = null;
    if (state.data) renderThemes();
  });
  $$("[data-focus-theme]").forEach((button) => button.addEventListener("click", () => {
    if (!state.data) return;
    state.field = "review_cons";
    state.method = "keyword";
    state.highlighted = button.dataset.focusTheme;
    $("#theme-method").value = "keyword";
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
