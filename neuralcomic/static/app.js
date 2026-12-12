const prepare = document.querySelector("#prepare");
const prepareStep = document.querySelector("#prepare-step");
const prepareStatus = document.querySelector("#prepare-status");
const prepareMeter = document.querySelector("#prepare-meter");
const prepareFill = document.querySelector("#prepare-fill");
const prepareSpin = document.querySelector("#prepare-spin");
const prepareTrouble = document.querySelector("#prepare-trouble");
const prepareTroubleText = document.querySelector("#prepare-trouble-text");
const prepareRetry = document.querySelector("#prepare-retry");
const title = document.querySelector("#title");
const loading = document.querySelector("#loading");
const stage = document.querySelector("#stage");
const prompts = document.querySelector("#prompts");
const themeForm = document.querySelector("#theme-form");
const themeInput = document.querySelector("#theme");
const styleOpen = document.querySelector("#style-open");
const styleModal = document.querySelector("#style-modal");
const styleFields = {
  writing_style: document.querySelector("#style-writing"),
  art_style: document.querySelector("#style-art"),
  narration_style: document.querySelector("#style-narration"),
  music_style: document.querySelector("#style-music"),
};
const themeStatus = document.querySelector("#theme-status");
const themeStatusText = document.querySelector("#theme-status-text");
const themeAlert = document.querySelector("#theme-alert");
const themeRetry = document.querySelector("#theme-retry");
const promptsSlot = document.querySelector("#prompts-slot");
const lede = document.querySelector(".lede");
const reroll = document.querySelector("#reroll");
const begin = document.querySelector("#begin");
const health = document.querySelector("#health");
const continues = document.querySelector("#continues");
const continueList = document.querySelector("#continue-list");
const loadingTheme = document.querySelector("#loading-theme");
const loadingStyles = document.querySelector("#loading-styles");
const loadingStylesToggle = document.querySelector("#loading-styles-toggle");
const loadingStylePanel = document.querySelector("#loading-style-panel");
const loadingStyleSlot = document.querySelector("#loading-style-slot");
const loadingLore = document.querySelector("#loading-lore");
const loadingStatus = document.querySelector("#loading-status");
const loadingMeter = document.querySelector("#loading-meter");
const loadingFill = document.querySelector("#loading-fill");
const loadingSpin = document.querySelector("#loading-spin");
const loadingEta = document.querySelector("#loading-eta");
const loadingExpect = document.querySelector("#loading-expect");
const loadingLate = document.querySelector("#loading-late");
const workLate = document.querySelector("#work-late");
const workExpect = document.querySelector("#work-expect");
const loadingTrouble = document.querySelector("#loading-trouble");
const loadingTroubleText = document.querySelector("#loading-trouble-text");
const loadingRetry = document.querySelector("#loading-retry");
const loadingSkip = document.querySelector("#loading-skip");
const loadingAbort = document.querySelector("#loading-abort");
const work = document.querySelector("#work");
const workFill = document.querySelector("#work-fill");
const workSpin = document.querySelector("#work-spin");
const themeLabel = document.querySelector("#theme-label");
const themeInstruct = document.querySelector("#theme-instruct");
const instructModal = document.querySelector("#instruct-modal");
const instructLines = document.querySelector("#instruct-lines");
const themeStyle = document.querySelector("#theme-style");
const sceneNo = document.querySelector("#scene-no");
const stateList = document.querySelector("#state-list");
const prose = document.querySelector("#prose");
const frameWrap = document.querySelector("#frame-wrap");
const status = document.querySelector("#status");
const compact = document.querySelector("#compact");
const catchup = document.querySelector("#catchup");
const catchPage = document.querySelector("#catch-page");
const catchNarration = document.querySelector("#catch-narration");
const catchMusic = document.querySelector("#catch-music");
const main = document.querySelector("#main");
const dock = document.querySelector("#dock");
const decisions = document.querySelector("#decisions");
const actionInput = document.querySelector("#action");
const act = document.querySelector("#act");
const finish = document.querySelector("#finish");
const replay = document.querySelector("#replay");
const home = document.querySelector("#home");
const voice = document.querySelector("#voice");
const choiceButtons = [0, 1, 2].map((index) => document.querySelector(`#choice-${index}`));
const trouble = document.querySelector("#trouble");
const troubleText = document.querySelector("#trouble-text");
const troubleRetry = document.querySelector("#trouble-retry");
const troubleSkip = document.querySelector("#trouble-skip");
const troubleAbort = document.querySelector("#trouble-abort");

const state = {
  screen: "",
  session: null,
  job: null,
  audioKey: "",
  busy: false,
  opened: false,
  progressTimer: 0,
  themeTicket: 0,
  trouble: null,
  playable: false,
  downloading: false,
  remembering: false,
  compactSample: null,
  compactTimer: 0,
  catchupTimer: 0,
  catchupJob: null,
  musicHold: null,
};

let playToken = 0;
let pollGeneration = 0;
let memoryToken = 0;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function showScreen(name) {
  state.screen = name;
  for (const screen of [prepare, title, loading, stage]) {
    const on = screen.id === name;
    const was = screen.classList.contains("visible");
    screen.classList.toggle("visible", on);
    screen._justShown = on && !was;
  }
  const menu = name === "title" || name === "loading" || name === "stage";
  document.body.classList.toggle("has-menu", menu);
  if (name !== "stage") paintCatchup(null);
}

function fadeLine(node, next) {
  const value = next || "";
  if (node.dataset.line === value) return;
  if (!node.dataset.line && node.textContent === value) {
    node.dataset.line = value;
    return;
  }
  node.dataset.line = value;
  if (reduceMotion.matches) {
    node.textContent = value;
    node.classList.remove("is-leaving", "is-entering");
    return;
  }
  const token = (node._lineToken || 0) + 1;
  node._lineToken = token;
  const enter = () => {
    if (node._lineToken !== token) return;
    node.textContent = value;
    node.classList.remove("is-leaving");
    node.classList.add("is-entering");
    node.style.transition = "none";
    void node.offsetWidth;
    node.style.transition = "";
    requestAnimationFrame(() => {
      if (node._lineToken !== token) return;
      node.classList.remove("is-entering");
    });
  };
  if (!node.textContent) {
    enter();
    return;
  }
  node.classList.add("is-leaving");
  window.setTimeout(() => {
    if (node._lineToken !== token) return;
    enter();
  }, 180);
}

function showMeter(meter, spin, mode) {
  meter.classList.toggle("is-on", mode === "meter");
  meter.setAttribute("aria-hidden", mode === "meter" ? "false" : "true");
  if (spin) spin.classList.toggle("is-on", mode === "spin");
}

function paintSetup(body) {
  const step = body.label && body.label !== "Preparing" ? body.label : "";
  fadeLine(prepareStep, step);
  const failed = Boolean(body.error) && !body.running;
  fadeLine(prepareStatus, failed ? "" : (body.detail || ""));
  const known = !failed && body.total > 0;
  showMeter(prepareMeter, prepareSpin, failed ? "off" : known ? "meter" : "spin");
  if (known) {
    const fraction = Math.max(0.02, Math.min(1, body.received / body.total));
    prepareFill.style.width = `${Math.round(fraction * 1000) / 10}%`;
  }
  prepareTrouble.classList.toggle("shown", failed);
  prepareTrouble.setAttribute("aria-hidden", failed ? "false" : "true");
  prepareTroubleText.textContent = body.error || "";
  prepareRetry.disabled = !failed;
}

function waitForSetupRetry() {
  return new Promise((resolve) => {
    prepareRetry.addEventListener("click", () => resolve(), { once: true });
  });
}

function whenShown(screen) {
  if (reduceMotion.matches || !screen._justShown) return Promise.resolve();
  screen._justShown = false;
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      screen.removeEventListener("transitionend", onEnd);
      resolve();
    };
    const onEnd = (event) => {
      if (event.target === screen && event.propertyName === "opacity") finish();
    };
    screen.addEventListener("transitionend", onEnd);
    setTimeout(finish, motionMs() + 80);
  });
}

async function watchSetup() {
  const shown = whenShown(prepare);
  await getJson("/api/setup", { method: "POST" });
  let waited = false;
  for (;;) {
    const body = await getJson("/api/setup");
    if (!waited) {
      await shown;
      waited = true;
    }
    paintSetup(body);
    if (body.done) return;
    if (body.error && !body.running) {
      await waitForSetupRetry();
      prepareRetry.disabled = true;
      await getJson("/api/setup", { method: "POST" });
      continue;
    }
    await sleep(300);
  }
}

function afterPaint() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(resolve));
  });
}

async function boot() {
  await afterPaint();
  try {
    const setup = await getJson("/api/setup");
    if (setup.needed) {
      showScreen("prepare");
      await watchSetup();
      showScreen("title");
    } else {
      showScreen("title");
    }
  } catch (error) {
    showScreen("prepare");
    await whenShown(prepare);
    paintSetup({ error: error.message, running: false, received: 0, total: 0, label: "" });
    await waitForSetupRetry();
    return boot();
  }
  refreshModels().catch(() => {});
  refreshHealth().catch(() => {});
  refreshContinues().catch(() => {});
}

async function getJson(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body.detail;
    if (typeof detail === "string" && detail) throw new Error(detail);
    if (Array.isArray(detail)) {
      const message = detail.map((item) => item && (item.msg || item.message)).filter(Boolean).join(" ");
      if (message) throw new Error(message);
    }
    throw new Error(response.status >= 500
      ? "Something went wrong while making this scene."
      : `The server returned ${response.status}.`);
  }
  return body;
}

function setThemeStatus(text, loading = false, failed = false) {
  const show = Boolean(text) || loading || failed;
  themeStatusText.textContent = text || "";
  const failedShown = show && failed && !loading;
  themeStatus.classList.toggle("loading", show && loading);
  themeStatus.classList.toggle("failed", failedShown);
  themeAlert.hidden = !failedShown;
  themeRetry.hidden = !failedShown;
  if (themeStatus.classList.contains("shown") === show) return;
  slideHeight(themeStatus, show, () => {
    themeStatus.classList.toggle("shown", show);
  });
}

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let promptsMotion = Promise.resolve();

function motionMs() {
  const raw = getComputedStyle(document.documentElement).getPropertyValue("--motion").trim();
  const value = Number.parseFloat(raw);
  if (!Number.isFinite(value)) return 550;
  return raw.endsWith("ms") ? value : value * 1000;
}

function slideHeight(element, open, arm) {
  const token = (element._slideToken = (element._slideToken || 0) + 1);
  const from = Math.ceil(element.getBoundingClientRect().height);
  element.style.transition = "none";
  element.style.overflow = "hidden";
  element.style.height = "auto";
  const full = Math.ceil(element.getBoundingClientRect().height);
  element.style.height = `${from}px`;
  const target = open ? full : 0;
  const finish = () => {
    if (element._slideToken !== token) return;
    element.style.transition = "";
    element.style.height = open ? "auto" : "0px";
    element.style.overflow = open ? "visible" : "hidden";
  };
  if (reduceMotion.matches) {
    if (arm) arm();
    finish();
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = () => {
      if (settled) return;
      settled = true;
      element.removeEventListener("transitionend", onEnd);
      finish();
      resolve();
    };
    const onEnd = (event) => {
      if (event.target === element && event.propertyName === "height") done();
    };
    element.addEventListener("transitionend", onEnd);
    element.style.transition = "height var(--motion) ease, opacity var(--motion) ease";
    void element.offsetHeight;
    if (arm) arm();
    element.style.height = `${target}px`;
    setTimeout(done, motionMs() + 80);
  });
}

function closePrompts() {
  if (promptsSlot.getBoundingClientRect().height < 1) return promptsMotion;
  promptsMotion = slideHeight(promptsSlot, false);
  return promptsMotion;
}

const STYLE_ORDER = [
  ["writing_style", "Writing"],
  ["art_style", "Art"],
  ["narration_style", "Narration"],
  ["music_style", "Music"],
];

function themeStyles(theme) {
  if (!theme || typeof theme === "string") {
    return { writing_style: "", art_style: "", narration_style: "", music_style: "", music_bpm: null };
  }
  return {
    writing_style: theme.writing_style || "",
    art_style: theme.art_style || theme.visual_style || theme.image_style || "",
    narration_style: theme.narration_style || "",
    music_style: theme.music_style || "",
    music_bpm: theme.music_bpm || null,
  };
}

function formStyles() {
  return {
    writing_style: styleFields.writing_style.value.trim(),
    art_style: styleFields.art_style.value.trim(),
    narration_style: styleFields.narration_style.value.trim(),
    music_style: styleFields.music_style.value.trim(),
  };
}

function stylePayload(styles) {
  const source = themeStyles(styles);
  const body = {
    writing_style: String(source.writing_style || "").trim(),
    art_style: String(source.art_style || "").trim(),
    narration_style: String(source.narration_style || "").trim(),
    music_style: String(source.music_style || "").trim(),
  };
  const bpm = Number(source.music_bpm);
  if (bpm >= 60 && bpm <= 160) body.music_bpm = bpm;
  return body;
}

function stylesReady(styles) {
  return STYLE_ORDER.every(([key]) => String(styles[key] || "").trim());
}

function styleLineText(key, styles) {
  const text = String(styles[key] || "").trim();
  if (!text) return "";
  if (key === "music_style" && styles.music_bpm) return `${text} · ${styles.music_bpm} BPM`;
  return text;
}

function styleParagraph(label, text) {
  const line = document.createElement("p");
  const name = document.createElement("span");
  name.textContent = label;
  line.append(name, document.createTextNode(text));
  return line;
}

function paintStylePanel(panel, theme) {
  let clip = panel.querySelector(".theme-styles-clip");
  if (!clip) {
    clip = document.createElement("div");
    clip.className = "theme-styles-clip";
    panel.appendChild(clip);
  }
  clip.replaceChildren();
  const styles = themeStyles(theme);
  if (!stylesReady(styles)) {
    const waiting = document.createElement("p");
    waiting.className = "theme-wait";
    waiting.textContent = theme && theme.style_tried ? "The styles did not come back." : "Writing the styles";
    clip.appendChild(waiting);
    return;
  }
  STYLE_ORDER.forEach(([key, label]) => {
    clip.appendChild(styleParagraph(label, styleLineText(key, styles)));
  });
}

function setStylePanel(panel, info, open) {
  panel.classList.toggle("open", open);
  if (info) info.setAttribute("aria-expanded", open ? "true" : "false");
}

function markStyleButton() {
  const filled = Object.values(formStyles()).some((line) => line);
  styleOpen.classList.toggle("armed", filled);
}

let shownThemeKey = "";
const themeByName = new Map();

function fillThemes(themes) {
  const key = themes.map((theme) => (typeof theme === "string" ? theme : theme.theme)).join("\n");
  const apply = () => {
    if (key && key === shownThemeKey) {
      themes.forEach((theme) => {
        const name = typeof theme === "string" ? theme : theme.theme;
        themeByName.set(name, theme);
        const card = [...prompts.querySelectorAll(".theme-card")].find((item) => item.dataset.theme === name);
        if (!card) return;
        paintStylePanel(card.querySelector(".theme-styles"), theme);
      });
      return;
    }
    shownThemeKey = key;
    themeByName.clear();
    prompts.replaceChildren();
    themes.forEach((theme, index) => {
      const name = typeof theme === "string" ? theme : theme.theme;
      themeByName.set(name, theme);
      const card = document.createElement("div");
      card.className = "theme-card reveal";
      card.style.animationDelay = `${index * 160}ms`;
      card.dataset.theme = name;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "theme-pick";
      const title = document.createElement("span");
      title.className = "theme-name";
      title.textContent = name;
      button.appendChild(title);
      button.disabled = state.busy;
      button.addEventListener("click", () => {
        if (blockedPlay()) return;
        startTheme(name, { styles: themeStyles(themeByName.get(name)) });
      });
      const info = document.createElement("button");
      info.type = "button";
      info.className = "icon-button theme-info";
      info.setAttribute("aria-label", `Styles for ${name}`);
      info.setAttribute("aria-expanded", "false");
      info.innerHTML = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" d="M5 7h14M5 12h14M5 17h10"/></svg>';
      const panel = document.createElement("div");
      panel.className = "theme-styles";
      paintStylePanel(panel, theme);
      info.addEventListener("click", () => {
        const willOpen = !panel.classList.contains("open");
        prompts.querySelectorAll(".theme-styles.open").forEach((item) => {
          if (item !== panel) setStylePanel(item, item.parentElement.querySelector(".theme-info"), false);
        });
        setStylePanel(panel, info, willOpen);
      });
      card.append(button, info, panel);
      prompts.appendChild(card);
    });
    if (themes.length) setThemeStatus("");
    promptsMotion = slideHeight(promptsSlot, themes.length > 0);
  };
  promptsMotion = promptsMotion.then(apply);
}

async function loadThemes(ticket = ++state.themeTicket) {
  reroll.disabled = true;
  setThemeStatus("Imagining new worlds", true);
  try {
    while (ticket === state.themeTicket && state.screen === "title" && !state.busy) {
      const body = await getJson("/api/themes");
      if (ticket !== state.themeTicket) return;
      if (!body.ready) {
        await sleep(700);
        continue;
      }
      fillThemes(body.themes || []);
      if (body.themes && body.themes.length) {
        setThemeStatus("");
        reroll.disabled = false;
      } else if (body.error) {
        setThemeStatus("The worlds did not come back.", false, true);
        refreshHealth().catch(() => {});
        return;
      } else {
        setThemeStatus("Type a world of your own.");
        refreshHealth().catch(() => {});
        return;
      }
      refreshHealth().catch(() => {});
      if (!body.styling) return;
      await sleep(700);
    }
  } finally {
    if (ticket === state.themeTicket) reroll.disabled = false;
  }
}

async function rollThemes() {
  if (state.busy) return;
  const ticket = ++state.themeTicket;
  shownThemeKey = "";
  reroll.classList.add("spin");
  closePrompts();
  setThemeStatus("Imagining new worlds", true);
  try {
    await getJson("/api/themes/roll", { method: "POST" });
    await loadThemes(ticket);
  } catch (error) {
    if (ticket === state.themeTicket) setThemeStatus("The worlds did not come back.", false, true);
  } finally {
    if (ticket === state.themeTicket) reroll.classList.remove("spin");
  }
}

function healthLines(body) {
  const lines = [];
  const seat = { text: "story model", image: "art model", voice: "voice", music: "music" };
  if (body.downloading) {
    const name = seat[body.download_role] || "model";
    const total = Number(body.download_total) || 0;
    const received = Number(body.download_received) || 0;
    const amount = total ? ` · ${formatBytes(received)} of ${formatBytes(total)}` : "";
    lines.push(`Downloading the ${name}${amount}`);
  }
  if (body.download) lines.push(body.download);
  const bare = { "story model": "text", "art model": "image", voice: "voice", music: "music" };
  const downloads = [];
  const choices = [];
  (body.missing || []).forEach((item) => {
    const roleId = bare[item];
    const role = roleId && modelState && (modelState.roles || []).find((entry) => entry.id === roleId);
    const onDisk = role && role.models.some((model) => model.present && !model.needs_tool);
    if (onDisk) choices.push(item);
    else downloads.push(item);
  });
  if (downloads.length && !body.downloading) {
    lines.push("These still need to be downloaded:");
    downloads.forEach((item) => lines.push("• " + item));
  }
  if (choices.length && !body.downloading) {
    const phrase = choices.map((item) => `${item === "art model" ? "an" : "a"} ${item}`);
    lines.push(`Choose ${nameList(phrase)}.`);
  }
  if (body.machine && body.machine.length) {
    lines.push("This PC is missing:");
    body.machine.forEach((item) => lines.push("• " + item));
  }
  return lines.join("\n");
}

let healthPoll = 0;

function paintBuild(version) {
  const label = document.querySelector(".build");
  if (!label) return;
  const parts = String(version || "").split(".");
  const minor = Number(parts[1]);
  if (parts.length === 3 && parts[0] === "1" && String(minor) === parts[1]) {
    label.textContent = `build ${minor}`;
  }
}

async function refreshHealth() {
  const ticket = ++healthPoll;
  const body = await getJson("/api/health");
  if (ticket !== healthPoll) return;
  paintBuild(body.version);
  if (!modelState) return;
  const promptButtons = prompts.querySelectorAll(".theme-pick");
  const story = storyOnDisk();
  const lines = healthLines(body);
  const machine = body.machine && body.machine.length;
  state.playable = story && !machine;
  state.downloading = Boolean(body.downloading);
  begin.disabled = state.busy || !state.playable;
  promptButtons.forEach((button) => {
    button.disabled = state.busy;
  });
  const showLines = Boolean(lines) && (!state.playable || body.downloading || (body.missing && body.missing.length));
  health.hidden = !showLines;
  health.textContent = showLines ? lines : "";
  if (!body.ok && (body.downloading || (body.missing && body.missing.length))) {
    setTimeout(() => {
      if (ticket === healthPoll) refreshHealth().catch(() => {});
    }, 1000);
  }
}

async function refreshContinues() {
  const body = await getJson("/api/sessions");
  continueList.replaceChildren();
  if (!body.sessions.length) {
    continues.hidden = true;
    return;
  }
  continues.hidden = false;
  for (const item of body.sessions) {
    const li = document.createElement("li");
    const resume = document.createElement("button");
    resume.type = "button";
    resume.className = "resume";
    const count = document.createElement("span");
    count.className = "resume-count";
    count.textContent = `${item.scenes} scene${item.scenes === 1 ? "" : "s"}`;
    resume.append(document.createTextNode(item.theme), count);
    const when = ago(item.updated);
    if (when) {
      const dot = document.createElement("span");
      dot.className = "resume-dot";
      dot.setAttribute("aria-hidden", "true");
      dot.textContent = "·";
      const age = document.createElement("span");
      age.className = "resume-when";
      age.textContent = when;
      resume.append(dot, age);
    }
    resume.addEventListener("click", () => openSession(item.id));
    const models = modelMark(item.models);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "delete";
    remove.textContent = "Delete";
    remove.addEventListener("click", () => deleteSession(item.id, remove));
    li.append(resume);
    if (models) li.append(models);
    li.append(remove);
    continueList.appendChild(li);
  }
}

function ago(iso) {
  const then = Date.parse(iso || "");
  if (!Number.isFinite(then)) return "";
  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (seconds < 60) return "a few seconds ago";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return unitAgo(minutes, "minute");
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return unitAgo(hours, "hour");
  const days = Math.floor(hours / 24);
  if (days < 7) return unitAgo(days, "day");
  if (days < 30) return unitAgo(Math.floor(days / 7), "week");
  if (days < 365) return unitAgo(Math.floor(days / 30), "month");
  return unitAgo(Math.floor(days / 365), "year");
}

function unitAgo(count, unit) {
  return `${count} ${unit}${count === 1 ? "" : "s"} ago`;
}

const BRAIN_MARK = `<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" d="M12 4.2a3.4 3.4 0 0 0-2.6 1.2 2.6 2.6 0 0 0-3.2 2.4 2.7 2.7 0 0 0 .4 4.2A2.8 2.8 0 0 0 9 16.8V19h6v-2.2a2.8 2.8 0 0 0 2.4-3.6 2.7 2.7 0 0 0 .4-4.2 2.6 2.6 0 0 0-2.6-2.6A3.4 3.4 0 0 0 12 4.2z"/><path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" d="M12 4.2v14.8M9.4 9.2c.7.3 1.5.4 2.6.4s1.9-.1 2.6-.4M9.2 12.8c.8.35 1.7.5 2.8.5s2-.15 2.8-.5"/></svg>`;

function splitModelTitle(text) {
  const value = String(text || "").trim();
  if (!value) return { name: "", params: "" };
  const size = /(?:\d+\.\d+|\d+)\s*[MBmb]\b/g;
  let found = null;
  for (let match = size.exec(value); match; match = size.exec(value)) found = match;
  if (found) {
    const cut = found.index + found[0].length;
    return { name: value.slice(0, cut).trim(), params: value.slice(cut).trim() };
  }
  const quant = value.match(/(?:^|\s)((?:IQ|Q)\d[\w.]*)$/i);
  if (quant && quant.index !== undefined) {
    const start = quant.index + quant[0].length - quant[1].length;
    const name = value.slice(0, start).trim();
    if (name) return { name, params: value.slice(start).trim() };
  }
  return { name: value, params: "" };
}

function modelParts(model) {
  if (!model) return { name: "", params: "" };
  return splitModelTitle(model.title || model.name || "");
}

function modelMark(models) {
  const rows = (models || []).filter((item) => item && item.name);
  if (!rows.length) return null;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "models";
  button.setAttribute("aria-label", "Models used");
  button.title = rows.map((item) => `${item.role}: ${splitModelTitle(item.name).name}`).join("\n");
  button.innerHTML = BRAIN_MARK;
  button.addEventListener("click", (event) => event.preventDefault());
  return button;
}

async function deleteSession(id, button) {
  if (button.dataset.armed !== "1") {
    for (const other of continueList.querySelectorAll(".delete")) {
      other.dataset.armed = "";
      other.textContent = "Delete";
    }
    button.dataset.armed = "1";
    button.textContent = "Delete?";
    return;
  }
  try {
    await getJson(`/api/sessions/${id}`, { method: "DELETE" });
    await refreshContinues();
  } catch (error) {
    button.dataset.armed = "";
    button.textContent = "Delete";
    health.hidden = false;
    health.textContent = error.message;
  }
}

function hasEstimate(job) {
  return Boolean(job && job.expected_seconds && job.started);
}

function meterFraction(started, expected, done) {
  if (!expected || !started) return 0;
  if (done) return 1;
  const ratio = (Date.now() / 1000 - started) / expected;
  return Math.min(1, Math.max(0.02, ratio));
}

function fractionFor(job) {
  if (!hasEstimate(job)) return 0;
  return meterFraction(job.started, job.expected_seconds, job.done && !job.error);
}

function paintProgress(job) {
  const known = hasEstimate(job);
  const mode = known ? "meter" : "spin";
  showMeter(loadingMeter, loadingSpin, mode);
  showMeter(work, workSpin, mode);
  if (!known) {
    loadingEta.textContent = "";
    loadingExpect.textContent = "";
    workExpect.textContent = "";
    paintLate(loadingLate, false);
    paintLate(workLate, false);
    return;
  }
  const width = `${Math.round(fractionFor(job) * 1000) / 10}%`;
  loadingFill.style.width = width;
  workFill.style.width = width;
  const elapsed = Date.now() / 1000 - job.started;
  const late = !job.done && elapsed > job.expected_seconds;
  paintLate(loadingLate, late);
  paintLate(workLate, late);
  const expect = job.done ? "" : formatSceneWait(job.expected_seconds);
  loadingExpect.textContent = expect;
  workExpect.textContent = expect;
  loadingEta.textContent = "";
}

function paintLate(node, on) {
  if (!on) {
    node.classList.remove("is-shown");
    return;
  }
  node.textContent = "Taking longer than usual";
  node.classList.add("is-shown");
}

function startProgress() {
  clearInterval(state.progressTimer);
  state.progressTimer = setInterval(() => paintProgress(state.job), 200);
}

function stopProgress() {
  clearInterval(state.progressTimer);
  state.progressTimer = 0;
}

function clearPage() {
  frameWrap.replaceChildren();
  delete frameWrap.dataset.pages;
  prose.textContent = "";
}

async function showTitle() {
  playToken += 1;
  state.busy = true;
  state.opened = false;
  begin.disabled = true;
  state.trouble = null;
  trouble.classList.remove("shown");
  trouble.setAttribute("aria-hidden", "true");
  hideLoadingTrouble();
  health.hidden = true;
  health.textContent = "";
  voice.pause();
  stopMusic();
  main.classList.remove("dimmed");
  state.session = null;
  paintCompact(false);
  clearPage();
  setDock("ready");
  main.classList.remove("swap", "dimmed");
  showScreen("title");
  try {
    await fetch("/api/cancel", { method: "POST" });
  } catch {
    /* The window is already leaving the scene. */
  }
  for (let attempt = 0; attempt < 50; attempt += 1) {
    try {
      const body = await getJson("/api/busy");
      if (!body.busy) break;
    } catch {
      break;
    }
    await sleep(100);
  }
  state.busy = false;
  refreshHealth().catch(() => {});
  loadThemes().catch(() => {
    setThemeStatus("Type a world of your own.");
  });
  refreshContinues().catch((error) => {
    health.hidden = false;
    health.textContent = error.message;
  });
}

function mediaUrl(sessionId, relative) {
  const [dir, name] = relative.split("/");
  return `/media/${sessionId}/${dir}/${name}`;
}

function currentScene(session) {
  return session.scenes[session.scenes.length - 1];
}

function paintState(session) {
  const notes = session.state || [];
  const key = notes.join("\n");
  if (stateList.dataset.notes === key) return;
  const arriving = stateList.dataset.notes !== undefined && !reduceMotion.matches;
  stateList.dataset.notes = key;
  stateList.replaceChildren();
  if (arriving) {
    stateList.classList.remove("arrive");
    void stateList.offsetWidth;
    stateList.classList.add("arrive");
  }
  if (!notes.length) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "Nothing carried over yet.";
    stateList.appendChild(empty);
    return;
  }
  for (const note of notes) {
    const item = document.createElement("li");
    item.textContent = note;
    stateList.appendChild(item);
  }
}

function setChoices(scene, enabled) {
  const choices = [0, 1, 2].map((index) => (scene && scene.choices ? scene.choices[index] : "") || "");
  decisions.classList.toggle("vacant", choices.every((choice) => !choice));
  choiceButtons.forEach((button, index) => {
    const choice = choices[index];
    button.textContent = choice;
    button.disabled = !enabled || !choice;
    button.onclick = () => sendAction(choice);
  });
  actionInput.disabled = !enabled;
  act.disabled = !enabled;
}

function pagesOf(scene) {
  return ((scene && scene.panels) || []).filter((panel) => panel && panel.image);
}

function paint(session) {
  const scene = currentScene(session);
  if (!scene) return;
  fadeLine(themeLabel, session.theme);
  if (instructModal && instructModal.open) paintInstruct(session.bible);
  const lore = (session.bible && session.bible.lore) || "";
  themeStyle.textContent = lore;
  themeStyle.hidden = !lore;
  fadeLine(sceneNo, `Scene ${session.scenes.length}`);
  document.title = session.theme + " — Neural Comic";
  paintState(session);
  prose.textContent = scene.prose || "";
  const pages = pagesOf(scene);
  const key = `${session.id}|${pages.map((panel) => panel.image).join("|")}|${pages.length ? "page" : state.busy ? "wait" : "bare"}`;
  if (frameWrap.dataset.pages === key) return;
  frameWrap.dataset.pages = key;
  frameWrap.replaceChildren();
  if (!pages.length) {
    if (state.busy) {
      const waiting = document.createElement("p");
      waiting.className = "frame-waiting";
      waiting.textContent = "The page is still being drawn.";
      frameWrap.appendChild(waiting);
    }
    return;
  }
  for (const panel of pages) {
    const image = document.createElement("img");
    image.alt = "Comic page";
    const reveal = () => image.classList.add("shown");
    image.addEventListener("load", reveal, { once: true });
    image.src = mediaUrl(session.id, panel.image);
    if (image.complete && image.naturalWidth) reveal();
    frameWrap.appendChild(image);
  }
}

function setDock(mode) {
  const entering = mode === "ready" && !dock.classList.contains("ready");
  dock.classList.toggle("ready", mode === "ready");
  dock.classList.toggle("working", mode === "working");
  if (!entering || reduceMotion.matches) return;
  dock.classList.remove("arrive");
  void dock.offsetWidth;
  dock.classList.add("arrive");
}

function lockDecisions() {
  choiceButtons.forEach((button) => {
    button.disabled = true;
  });
  actionInput.disabled = true;
  act.disabled = true;
  replay.hidden = true;
  finish.hidden = true;
}

async function revealScene(session) {
  if (!reduceMotion.matches) {
    main.classList.add("swap");
    await sleep(680);
  }
  actionInput.value = "";
  adopt(session, true, false);
  setDock("ready");
  main.classList.remove("swap", "dimmed");
  playNarration();
}

function hideDecisions() {
  setChoices(null, false);
  replay.hidden = true;
  finish.hidden = true;
}

function showDecisions(session) {
  const scene = currentScene(session);
  hideDecisions();
  if (!session.complete && !state.opened) return;
  if (scene.ended) {
    fadeLine(status, "This story is over.");
    replay.hidden = false;
    return;
  }
  fadeLine(status, "");
  setChoices(scene, !state.busy);
  replay.hidden = false;
  if (!state.opened) watchMemory(session.id);
  focusAction();
}

function focusAction() {
  if (actionInput.disabled || state.trouble || state.busy) return;
  const menu = document.querySelector("#model-dock");
  if (menu && menu.classList.contains("open")) return;
  if (document.querySelector("dialog[open]")) return;
  const active = document.activeElement;
  if (active && active.matches("input, textarea") && active !== actionInput) return;
  actionInput.focus({ preventScroll: true });
}

function paintCompact(active, sample) {
  if (sample) state.compactSample = sample;
  const show = Boolean(active) && !state.busy;
  state.remembering = Boolean(active);
  compact.classList.toggle("shown", show);
  compact.setAttribute("aria-hidden", show ? "false" : "true");
  if (!show) {
    clearInterval(state.compactTimer);
    state.compactTimer = 0;
    return;
  }
  paintCompactBar();
  if (!state.compactTimer) state.compactTimer = setInterval(paintCompactBar, 200);
}

function catchupPiece(job, word) {
  const detail = (job && job.detail) || "";
  if (!job || job.done || job.error || /ready/i.test(detail)) return false;
  return new RegExp(word, "i").test(detail);
}

function paintCatchupBar(meterId, fillId, spinId, track) {
  const meter = document.querySelector(meterId);
  const fill = document.querySelector(fillId);
  const spin = document.querySelector(spinId);
  const started = Boolean(track && track.started);
  const known = Boolean(started && track.expected_seconds);
  if (meter) meter.hidden = started && !known;
  if (spin) spin.hidden = !started || known;
  if (!fill) return;
  if (!known) {
    fill.style.width = "0%";
    return;
  }
  const width = meterFraction(track.started, track.expected_seconds, false);
  fill.style.width = `${Math.round(width * 1000) / 10}%`;
}

function paintCatchupBars() {
  const job = state.catchupJob;
  const tracks = (job && job.tracks) || {};
  paintCatchupBar("#catch-page-meter", "#catch-page-fill", "#catch-page-spin", tracks.page);
  paintCatchupBar("#catch-narration-meter", "#catch-narration-fill", "#catch-narration-spin", tracks.narration);
  paintCatchupBar("#catch-music-meter", "#catch-music-fill", "#catch-music-spin", tracks.music);
}

function pageStillDrawing(job) {
  if (!catchupPiece(job, "page")) return false;
  const scene = state.session && currentScene(state.session);
  const panel = scene && (scene.panels || [])[0];
  return !(panel && panel.image);
}

let catchupHide = 0;

function showCatchRow(row, on) {
  if (!row) return;
  row.classList.toggle("shown", on);
  row.setAttribute("aria-hidden", on ? "false" : "true");
}

function heldMusicTrack() {
  const held = state.musicHold;
  if (!held || held.done || held.error) return null;
  const tracks = held.tracks || {};
  if (!tracks.music && !/music/i.test(held.detail || "")) return null;
  return tracks.music || { started: null, expected_seconds: null };
}

function paintCatchup(job) {
  if (!job && state.musicHold) {
    const track = heldMusicTrack();
    if (!track) {
      state.musicHold = null;
    } else {
      showCatchRow(catchMusic, true);
      catchup.classList.add("shown");
      catchup.setAttribute("aria-hidden", "false");
      const current = state.catchupJob || {};
      state.catchupJob = {
        ...current,
        tracks: { ...(current.tracks || {}), music: track },
      };
      paintCatchupBars();
      if (!state.catchupTimer) state.catchupTimer = setInterval(paintCatchupBars, 200);
      return;
    }
  }
  const page = pageStillDrawing(job);
  const narration = catchupPiece(job, "narration");
  const music = catchupPiece(job, "music") || Boolean(heldMusicTrack());
  const show = (page || narration || music) && state.screen === "stage";
  const wasShown = catchup.classList.contains("shown");
  catchup.classList.toggle("shown", show);
  catchup.setAttribute("aria-hidden", show ? "false" : "true");
  if (!show) {
    clearInterval(state.catchupTimer);
    state.catchupTimer = 0;
    state.catchupJob = null;
    if (wasShown) {
      const token = ++catchupHide;
      window.setTimeout(() => {
        if (token !== catchupHide || catchup.classList.contains("shown")) return;
        showCatchRow(catchPage, false);
        showCatchRow(catchNarration, false);
        showCatchRow(catchMusic, false);
      }, 700);
    }
    return;
  }
  catchupHide += 1;
  showCatchRow(catchPage, page);
  showCatchRow(catchNarration, narration);
  showCatchRow(catchMusic, music);
  const tracks = { ...((job && job.tracks) || {}) };
  const carried = !catchupPiece(job, "music") && heldMusicTrack();
  if (carried) tracks.music = carried;
  state.catchupJob = { ...(job || {}), tracks };
  paintCatchupBars();
  if (!state.catchupTimer) state.catchupTimer = setInterval(paintCatchupBars, 200);
}

function paintCompactBar() {
  const fill = document.querySelector("#compact-fill");
  const meter = document.querySelector("#compact-meter");
  const spin = document.querySelector("#compact-spin");
  const sample = state.compactSample;
  const known = Boolean(sample && sample.expected_seconds && sample.started);
  if (meter) meter.hidden = !known;
  if (spin) spin.hidden = known;
  if (!known || !fill) return;
  const width = meterFraction(sample.started, sample.expected_seconds, false);
  fill.style.width = `${Math.round(width * 1000) / 10}%`;
}

function sceneClock(job) {
  return Boolean(job) && ["world", "scene", "frame", "voice", "ready"].includes(job.phase);
}

async function watchMemory(sessionId) {
  const token = ++memoryToken;
  const play = playToken;
  let started;
  try {
    started = await getJson("/api/remember", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch {
    return;
  }
  if (memoryToken !== token) return;
  if (playToken !== play) {
    paintCompact(false);
    return;
  }
  paintCompact(started.active, started);
  if (!started.active) return;
  while (memoryToken === token && playToken === play && state.session && state.session.id === sessionId) {
    await sleep(700);
    if (memoryToken !== token) return;
    if (playToken !== play) {
      paintCompact(false);
      return;
    }
    let body;
    try {
      body = await getJson(`/api/remember/${sessionId}`);
    } catch {
      return;
    }
    if (memoryToken !== token) return;
    if (playToken !== play || !state.session || state.session.id !== sessionId) {
      paintCompact(false);
      return;
    }
    paintCompact(body.active, body);
    if (!body.active) return;
  }
}

function clipIsPlaying(src) {
  if (!src || voice.paused || voice.ended) return false;
  return state.audioKey === src || voice.src.endsWith(src);
}

function playNarration(force = false) {
  const session = state.session;
  if (!session) return;
  const clips = (currentScene(session).panels || []).filter((panel) => panel && panel.audio);
  if (!clips.length) {
    setMusicDuck(false);
    return;
  }
  if (!force && clips.some((panel) => clipIsPlaying(mediaUrl(session.id, panel.audio)))) return;
  let index = 0;
  const playNext = () => {
    if (index >= clips.length) {
      setMusicDuck(false);
      return;
    }
    const src = mediaUrl(session.id, clips[index].audio);
    index += 1;
    state.audioKey = src;
    setMusicDuck(true);
    voice.src = src;
    if (force) {
      try { voice.currentTime = 0; } catch { /* The file has not loaded yet. */ }
    }
    voice.play().catch(() => setMusicDuck(false));
  };
  voice.onended = playNext;
  playNext();
}

function adopt(session, reset, speak) {
  const changed = !state.session || state.session.id !== session.id || state.session.scenes.length !== session.scenes.length;
  state.session = session;
  if (changed || reset) {
    state.audioKey = "";
    hideDecisions();
  }
  paint(session);
  handMusic(session);
  if (!state.busy && session.scenes && session.scenes.length && !session.complete && !state.opened) {
    hideDecisions();
    finish.hidden = false;
  }
  if ((session.complete || state.opened) && !state.busy) showDecisions(session);
  if (speak) playNarration();
}

function sceneHasAudio(session) {
  return ((currentScene(session) && currentScene(session).panels) || []).some((panel) => panel && panel.audio);
}

async function showOpenScene(session, opening, first) {
  if (first && !opening && !reduceMotion.matches) {
    main.classList.add("swap");
    await sleep(680);
  }
  if (first && opening) showScreen("stage");
  if (first) actionInput.value = "";
  adopt(session, first, false);
  main.classList.remove("swap", "dimmed");
  if (!state.heardScene && sceneHasAudio(session)) {
    state.heardScene = true;
    playNarration();
  }
}

function settleCaughtUp(session) {
  if (!session || !state.session || state.session.id !== session.id) return;
  if (state.session.scenes.length !== session.scenes.length) return;
  state.session = session;
  paint(session);
  handMusic(session);
  if (!state.heardScene && sceneHasAudio(session)) {
    state.heardScene = true;
    playNarration();
  }
}

async function poll(jobId, opening, token = playToken, generation = 0) {
  if (!generation) generation = ++pollGeneration;
  const owns = () => pollGeneration === generation && playToken === token;
  state.busy = true;
  state.heardScene = false;
  let shown = false;
  let choicesOpen = false;
  if (!opening) {
    lockDecisions();
    if (!state.remembering) setDock("working");
  }
  startProgress();
  paintCatchup(null);
  try {
    while (true) {
      if (playToken !== token) {
        if (pollGeneration !== generation) return;
        throw cancelled();
      }
      const job = await getJson(`/api/jobs/${jobId}`);
      if (playToken !== token) {
        if (pollGeneration !== generation) return;
        throw cancelled();
      }
      if (!owns()) {
        if (state.musicHold && state.musicHold.id === jobId) state.musicHold = job;
        if (!job.done) {
          if (state.musicHold && state.musicHold.id === jobId) paintCatchup(null);
          await sleep(700);
          continue;
        }
        if (state.musicHold && state.musicHold.id === jobId) {
          state.musicHold = null;
          const live = state.job;
          paintCatchup(live && live.id !== jobId ? live : null);
        }
        if (job.session_id && !job.error) {
          try {
            settleCaughtUp(await getJson(`/api/sessions/${job.session_id}`));
          } catch (error) {
            /* The next scene already owns the page. */
          }
        }
        return;
      }
      state.job = job;
      const writing = !state.remembering || sceneClock(job);
      if (!choicesOpen && !opening && writing) {
        if (!dock.classList.contains("working")) {
          workFill.style.transition = "none";
          workFill.style.width = "0%";
          void workFill.offsetWidth;
          workFill.style.transition = "";
        }
        setDock("working");
      }
      if (!choicesOpen && writing) paintProgress(job);
      const onStage = shown || (!opening && state.screen === "stage");
      if (choicesOpen && !job.done && !job.error && owns()) {
        paintCatchup(job);
      } else if (!writing && !job.error) {
        /* Compaction keeps its own corner chip. The scene bar waits. */
      } else if (job.error && !job.done) {
        const message = explainProblem(job.error);
        if (onStage) fadeLine(status, message);
        else if (opening) fadeLine(loadingStatus, message);
        else fadeLine(status, message);
      } else if (onStage) {
        fadeLine(status, job.detail || "");
      } else if (opening) {
        const detail = job.detail || "";
        if (detail && detail !== "Starting") fadeLine(loadingStatus, detail);
        if (job.styles) revealLoadingStyles(job.styles);
        if (job.lore) revealLoadingLore(job.lore);
      } else {
        fadeLine(status, job.detail || "");
      }
      if ((job.visible || job.done) && job.session_id && !job.error) {
        const session = await getJson(`/api/sessions/${job.session_id}`);
        if (!owns()) {
          if (job.done) {
            settleCaughtUp(session);
            return;
          }
          await sleep(700);
          continue;
        }
        if (!shown) {
          if (job.done) {
            hideTrouble();
            hideLoadingTrouble();
          } else {
            dismissTrouble();
          }
          await showOpenScene(session, opening, true);
          if (!owns()) {
            if (job.done) return;
            shown = true;
            await sleep(700);
            continue;
          }
          shown = true;
        } else if (!job.done) {
          settleCaughtUp(session);
        }
        if (!job.done && !choicesOpen) {
          choicesOpen = true;
          state.busy = false;
          state.opened = true;
          setDock("ready");
          stopProgress();
          paintLate(workLate, false);
          fadeLine(status, "");
          showDecisions(session);
          if (owns()) paintCatchup(job);
        }
        if (job.done) {
          state.busy = false;
          state.opened = false;
          if (!shown) {
            hideTrouble();
            hideLoadingTrouble();
            if (opening) {
              showScreen("stage");
              main.classList.remove("dimmed");
              adopt(session, true, true);
            } else {
              await revealScene(session);
            }
          } else {
            adopt(session, false, false);
            if (!state.heardScene && sceneHasAudio(session)) {
              state.heardScene = true;
              playNarration();
            }
            setDock("ready");
            showDecisions(session);
          }
          break;
        }
      } else if (job.done) {
        if (!owns()) return;
        state.busy = false;
        state.opened = false;
        if (job.error) {
          const failure = new Error(job.error);
          failure.sessionId = job.session_id;
          throw failure;
        }
        break;
      }
      await sleep(700);
    }
  } finally {
    if (owns()) {
      stopProgress();
      paintProgress(state.job);
      paintCatchup(null);
    }
  }
}

function cancelled() {
  const error = new Error("cancelled");
  error.name = "Cancelled";
  return error;
}

function explainProblem(raw) {
  const text = String(raw || "").split("\n")[0].trim();
  const lower = text.toLowerCase();
  if (!text || lower === "cancelled") return "Something went wrong while making this scene.";
  if (lower.includes("json") || lower.includes("unreadable")) return "The story came back in a form that could not be read.";
  if (lower.includes("image generation") || lower.includes("could not be drawn")) return "The page could not be drawn.";
  if (lower.includes("narration") || lower.includes("voice") || lower.includes("audio")) return "The narration could not be recorded.";
  if (lower.includes("already being made")) return "A scene is already being made.";
  if (lower.includes("unfinished") || lower.includes("interrupted")) return "This scene was left unfinished.";
  if (lower.includes("already ended")) return "This story has already ended.";
  if (lower.includes("not installed") || lower.includes("not ready") || lower.includes("bundled")) return "A piece of the game is missing.";
  if (lower.includes("failed to fetch") || lower.includes("networkerror") || lower.includes("network error")) return "The game could not be reached.";
  if (text.length <= 160 && !/traceback|exception/i.test(text)) return text.endsWith(".") ? text : `${text}.`;
  return "Something went wrong while making this scene.";
}

function pageProblem(message) {
  return message === "The page could not be drawn."
    || message === "The page came out blank."
    || message.startsWith("The page failed")
    || message.startsWith("The page took too long")
    || message.startsWith("The card ran out of memory");
}

function optionalRole(message) {
  if (pageProblem(message)) return "image";
  if (message.startsWith("The narration")) return "voice";
  if (message.startsWith("The music")) return "music";
  return "";
}

function showSkip(optional) {
  const open = Boolean(optional);
  troubleSkip.hidden = !open;
  loadingSkip.hidden = !open;
}

function troubleLine(problem, retrying) {
  if (retrying) return `${problem.message} Trying again.`;
  if (problem.held) return problem.message;
  return `${problem.message} Trying again did not work.`;
}

function paintTrouble(retrying) {
  const problem = state.trouble;
  if (!problem) return;
  troubleText.textContent = troubleLine(problem, retrying);
  troubleRetry.disabled = retrying;
  troubleSkip.disabled = retrying;
  showSkip(problem.optional);
  fadeLine(status, "");
  trouble.setAttribute("aria-hidden", "false");
  trouble.classList.add("shown");
}

function dismissTrouble() {
  trouble.classList.remove("shown");
  trouble.setAttribute("aria-hidden", "true");
  loadingTrouble.classList.remove("shown");
  loadingTrouble.setAttribute("aria-hidden", "true");
}

function hideTrouble() {
  state.trouble = null;
  dismissTrouble();
}

function hideLoadingTrouble() {
  loadingTrouble.classList.remove("shown");
  loadingTrouble.setAttribute("aria-hidden", "true");
}

function paintLoadingTrouble(retrying) {
  const problem = state.trouble;
  if (!problem) return;
  loadingTroubleText.textContent = troubleLine(problem, retrying);
  fadeLine(loadingStatus, "");
  loadingEta.textContent = "";
  loadingExpect.textContent = "";
  workExpect.textContent = "";
  showMeter(loadingMeter, loadingSpin, "off");
  loadingRetry.disabled = retrying;
  loadingSkip.disabled = retrying;
  showSkip(problem.optional);
  loadingTrouble.setAttribute("aria-hidden", "false");
  loadingTrouble.classList.add("shown");
  trouble.classList.remove("shown");
  trouble.setAttribute("aria-hidden", "true");
  showScreen("loading");
}

async function presentOpeningFailure(error, theme, token, styles = {}) {
  if (playToken !== token || error.name === "Cancelled") return;
  const session = await rememberSession(error.sessionId);
  const message = explainProblem(error.message);
  const music = optionalRole(message) === "music";
  let mode = "start";
  if (session && (session.scenes || []).length && (!session.complete || music)) mode = "finish";
  state.trouble = {
    message,
    mode,
    action: "",
    theme: theme || (session && session.theme) || "",
    styles: stylePayload(styles),
    opening: true,
  };
  state.busy = false;
  begin.disabled = !state.playable;
  health.hidden = true;
  health.textContent = "";
  const page = pageProblem(message);
  state.trouble.optional = optionalRole(message);
  state.trouble.held = Boolean(state.trouble.optional) || page;
  if (state.trouble.held) paintLoadingTrouble(false);
  else await beginOpeningRepair({ silent: true });
}

async function beginOpeningRepair({ silent = false } = {}) {
  const problem = state.trouble;
  if (!problem || !problem.opening) return;
  const token = playToken;
  if (!silent) paintLoadingTrouble(true);
  try {
    if (problem.mode === "finish") await finishScene({ repair: true, opening: true });
    else await startTheme(problem.theme, { repair: true, styles: problem.styles || {} });
    if (playToken !== token || !state.trouble) return;
    hideLoadingTrouble();
    state.trouble = null;
  } catch (error) {
    if (playToken !== token || error.name === "Cancelled") return;
    if (!state.trouble) state.trouble = problem;
    const session = await rememberSession(error.sessionId);
    const failedMusic = optionalRole(state.trouble.message) === "music";
    if (session && (session.scenes || []).length && (!session.complete || failedMusic)) state.trouble.mode = "finish";
    state.trouble.message = explainProblem(error.message);
    state.trouble.optional = optionalRole(state.trouble.message);
    state.trouble.held = false;
    state.trouble.opening = true;
    state.busy = false;
    begin.disabled = !state.playable;
    health.hidden = true;
    health.textContent = "";
    paintLoadingTrouble(false);
  }
}

async function rememberSession(sessionId) {
  const id = sessionId || (state.session && state.session.id);
  if (!id) return state.session;
  try {
    const session = await getJson(`/api/sessions/${id}`);
    state.session = session;
    return session;
  } catch {
    return state.session;
  }
}

async function beginRepair({ silent = false } = {}) {
  const problem = state.trouble;
  if (!problem) return;
  const token = playToken;
  if (!silent) paintTrouble(true);
  try {
    if (problem.mode === "finish") await finishScene({ repair: true });
    else if (problem.mode === "start") await startTheme(problem.theme, { repair: true, styles: problem.styles || {} });
    else await sendAction(problem.action, { repair: true });
    if (playToken !== token || !state.trouble) return;
    hideTrouble();
  } catch (error) {
    if (playToken !== token || error.name === "Cancelled") return;
    if (!state.trouble) state.trouble = problem;
    const showing = state.session ? state.session.scenes.length : 0;
    const session = await rememberSession(error.sessionId);
    if (session && !session.complete && (session.scenes || []).length) {
      state.trouble.mode = "finish";
      if (state.screen === "stage" && showing >= session.scenes.length) paint(session);
      else if (state.screen === "stage") state.session = settledView(session, showing);
    }
    state.trouble.message = explainProblem(error.message);
    state.trouble.optional = optionalRole(state.trouble.message);
    state.trouble.held = false;
    state.busy = false;
    setDock("ready");
    paintTrouble(false);
  }
}

function settledView(session, shownCount) {
  if (!session || !session.scenes.length) return session;
  if (session.complete || session.scenes.length <= shownCount) return session;
  return { ...session, scenes: session.scenes.slice(0, -1), complete: true };
}

async function handleFailure(error, context) {
  if (playToken !== context.token || error.name === "Cancelled") return;
  let mode = context.mode;
  const shownCount = state.session ? state.session.scenes.length : 0;
  const session = await rememberSession(error.sessionId);
  const message = explainProblem(error.message);
  const music = optionalRole(message) === "music";
  if (session && session.scenes.length) {
    const view = settledView(session, shownCount);
    if (!session.complete || music) mode = "finish";
    showScreen("stage");
    main.classList.remove("dimmed", "swap");
    setDock("ready");
    state.session = view;
    paint(view);
    hideDecisions();
  }
  state.trouble = {
    message,
    mode,
    action: context.action || "",
    theme: context.theme || (session && session.theme) || "",
  };
  state.busy = false;
  const page = pageProblem(message);
  state.trouble.optional = optionalRole(message);
  state.trouble.held = Boolean(state.trouble.optional) || page;
  if (state.trouble.held) paintTrouble(false);
  else await beginRepair({ silent: true });
}

function clearLoadingStyle() {
  loadingStyleSlot.replaceChildren();
  loadingLore.replaceChildren();
  loadingStyles.hidden = true;
  setLoadingStylesOpen(true);
}

function setLoadingStylesOpen(open) {
  loadingStylePanel.classList.toggle("open", open);
  loadingStylesToggle.setAttribute("aria-expanded", open ? "true" : "false");
}

function showLoadingStyles() {
  if (loadingStyles.hidden) loadingStyles.hidden = false;
}

function collapseLoadingStyles() {
  if (!loadingStyleSlot.childElementCount) return;
  showLoadingStyles();
  setLoadingStylesOpen(false);
}

function revealLoadingLore(text) {
  const lore = String(text || "").trim();
  if (!lore || loadingLore.querySelector(".loading-line")) return;
  const line = document.createElement("div");
  line.className = "loading-line";
  const block = document.createElement("div");
  block.className = "lore-block";
  const kicker = document.createElement("p");
  kicker.className = "kicker";
  kicker.textContent = "Lore";
  const copy = document.createElement("p");
  copy.className = "lore-copy";
  copy.textContent = lore;
  block.append(kicker, copy);
  line.appendChild(block);
  loadingLore.appendChild(line);
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      line.classList.add("open");
      collapseLoadingStyles();
    });
  });
}

function revealLoadingStyles(styles, animate = true) {
  const incoming = themeStyles(styles);
  let added = false;
  STYLE_ORDER.forEach(([key, label]) => {
    const text = styleLineText(key, incoming);
    if (!text) return;
    let line = loadingStyleSlot.querySelector(`[data-style="${key}"]`);
    if (!line) {
      line = document.createElement("div");
      line.className = "loading-line";
      line.dataset.style = key;
      line.appendChild(styleParagraph(label, text));
      loadingStyleSlot.appendChild(line);
      if (animate) added = true;
      else line.classList.add("open", "settled");
    } else {
      const body = line.querySelector("p");
      if (line.dataset.text !== text && body) {
        body.replaceChildren();
        const name = document.createElement("span");
        name.textContent = label;
        body.append(name, document.createTextNode(text));
      }
    }
    line.dataset.text = text;
  });
  if (loadingStyleSlot.childElementCount) showLoadingStyles();
  if (!added) return;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      loadingStyleSlot.querySelectorAll(".loading-line:not(.open)").forEach((line) => {
        line.classList.add("open");
      });
    });
  });
}

async function startTheme(theme, options = {}) {
  const trimmed = String(theme || "").trim();
  const styles = stylePayload(options.styles || {});
  const token = playToken;
  if (!trimmed || state.busy || (!options.repair && !state.playable)) {
    if (options.repair) throw new Error("The opening could not be tried again.");
    return;
  }
  state.busy = true;
  begin.disabled = true;
  if (!options.repair) {
    hideLoadingTrouble();
    state.trouble = null;
    health.hidden = true;
    health.textContent = "";
    loadingEta.textContent = "";
    loadingExpect.textContent = "";
  }
  clearPage();
  loadingTheme.textContent = trimmed;
  clearLoadingStyle();
  revealLoadingStyles(styles, false);
  const bpm = Number(styles.music_bpm);
  const stylesKnown = styles.writing_style && styles.art_style && styles.narration_style && styles.music_style
    && bpm >= 60 && bpm <= 160;
  fadeLine(loadingStatus, stylesKnown ? "Writing the world" : "Writing the styles");
  loadingFill.style.width = "0%";
  showScreen("loading");
  try {
    const body = await getJson("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ theme: trimmed, ...styles }),
    });
    await poll(body.job_id, true, token);
  } catch (error) {
    if (playToken !== token || error.name === "Cancelled") {
      if (options.repair) throw error;
      return;
    }
    state.busy = false;
    begin.disabled = !state.playable;
    if (options.repair) throw error;
    await presentOpeningFailure(error, trimmed, token, styles);
  }
}

async function openSession(id) {
  const session = await getJson(`/api/sessions/${id}`);
  state.job = null;
  state.busy = false;
  state.opened = false;
  showScreen("stage");
  main.classList.remove("dimmed", "swap");
  setDock("ready");
  const view = !session.complete && session.scenes.length > 1
    ? { ...session, scenes: session.scenes.slice(0, -1), complete: true }
    : session;
  adopt(view, true, false);
  if (!session.complete) {
    state.trouble = {
      message: "This scene was left unfinished.",
      mode: "finish",
      action: "",
      theme: session.theme || "",
    };
    await beginRepair({ silent: true });
  }
}

async function sendAction(action, options = {}) {
  const trimmed = action.trim();
  const token = playToken;
  if (!state.session || state.busy || !trimmed) {
    if (options.repair) throw new Error("The action could not be tried again.");
    return;
  }
  const generation = ++pollGeneration;
  const folding = state.remembering;
  if (state.catchupJob && catchMusic && catchMusic.classList.contains("shown")) {
    state.musicHold = { ...state.catchupJob, id: state.job && state.job.id };
    showCatchRow(catchPage, false);
    showCatchRow(catchNarration, false);
  } else {
    state.musicHold = null;
  }
  paintCatchup(null);
  state.busy = true;
  state.opened = false;
  lockDecisions();
  paintCompact(false);
  setDock("working");
  workFill.style.transition = "none";
  workFill.style.width = "0%";
  void workFill.offsetWidth;
  workFill.style.transition = "";
  fadeLine(status, folding ? "Compacting" : "Writing the next scene");
  try {
    const body = await getJson("/api/act", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.session.id, action: trimmed }),
    });
    await poll(body.job_id, false, token, generation);
  } catch (error) {
    if (playToken !== token || error.name === "Cancelled") {
      if (options.repair) throw error;
      return;
    }
    state.busy = false;
    setDock("ready");
    main.classList.remove("swap", "dimmed");
    if (options.repair) throw error;
    await handleFailure(error, { mode: "act", action: trimmed, token });
  }
}

async function finishScene(options = {}) {
  const token = playToken;
  if (!state.session || state.busy) {
    if (options.repair) throw new Error("This scene could not be finished.");
    return;
  }
  const generation = ++pollGeneration;
  state.busy = true;
  state.opened = false;
  finish.hidden = true;
  lockDecisions();
  if (!state.remembering) {
    setDock("working");
    workFill.style.width = "0%";
  }
  try {
    const body = await getJson("/api/finish", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.session.id }),
    });
    await poll(body.job_id, Boolean(options.opening), token, generation);
  } catch (error) {
    if (playToken !== token || error.name === "Cancelled") {
      if (options.repair) throw error;
      return;
    }
    state.busy = false;
    setDock("ready");
    main.classList.remove("swap", "dimmed");
    if (options.repair) throw error;
    await handleFailure(error, { mode: "finish", token });
  }
}

themeForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (blockedPlay()) return;
  startTheme(themeInput.value, { styles: formStyles() });
});

function openDialog(dialog) {
  if (!dialog || dialog.open) return;
  dialog.classList.remove("shown", "closing");
  dialog.showModal();
  requestAnimationFrame(() => {
    requestAnimationFrame(() => dialog.classList.add("shown"));
  });
}

function closeDialog(dialog) {
  if (!dialog || !dialog.open || dialog.classList.contains("closing")) return;
  dialog.classList.add("closing");
  dialog.classList.remove("shown");
  let settled = false;
  const finish = () => {
    if (settled) return;
    settled = true;
    dialog.removeEventListener("transitionend", onEnd);
    dialog.classList.remove("closing");
    if (dialog.open) dialog.close();
  };
  const onEnd = (event) => {
    if (event.target === dialog && event.propertyName === "opacity") finish();
  };
  dialog.addEventListener("transitionend", onEnd);
  if (reduceMotion.matches) finish();
  else setTimeout(finish, motionMs() + 80);
}

function paintInstruct(bible) {
  if (!instructLines) return;
  instructLines.replaceChildren();
  const styles = themeStyles(bible);
  if (!stylesReady(styles)) {
    const waiting = document.createElement("p");
    waiting.className = "theme-wait";
    waiting.textContent = bible && bible.style_tried ? "The styles did not come back." : "Writing the styles";
    instructLines.appendChild(waiting);
    return;
  }
  STYLE_ORDER.forEach(([key, label]) => {
    instructLines.appendChild(styleParagraph(label, styleLineText(key, styles)));
  });
}

function openStyleModal() {
  openDialog(styleModal);
}

function closeStyleModal() {
  closeDialog(styleModal);
}

function openInstructModal() {
  const bible = state.session && state.session.bible;
  paintInstruct(bible);
  openDialog(instructModal);
}

styleOpen.addEventListener("click", openStyleModal);
themeInstruct.addEventListener("click", openInstructModal);
instructModal.addEventListener("cancel", (event) => {
  event.preventDefault();
  closeDialog(instructModal);
});
instructModal.querySelector("form").addEventListener("submit", (event) => {
  event.preventDefault();
  closeDialog(instructModal);
});
loadingStylesToggle.addEventListener("click", () => {
  setLoadingStylesOpen(!loadingStylePanel.classList.contains("open"));
});
styleModal.addEventListener("cancel", (event) => {
  event.preventDefault();
  closeStyleModal();
});
styleModal.querySelector("form").addEventListener("submit", (event) => {
  event.preventDefault();
  closeStyleModal();
});

Object.values(styleFields).forEach((field) => {
  field.addEventListener("input", markStyleButton);
});

document.querySelector("#dock").addEventListener("submit", (event) => {
  event.preventDefault();
  sendAction(actionInput.value);
});

finish.addEventListener("click", () => {
  finishScene();
});

troubleRetry.addEventListener("click", async () => {
  if (!state.trouble || troubleRetry.disabled) return;
  troubleRetry.disabled = true;
  beginRepair();
});

async function skipPiece() {
  const problem = state.trouble;
  if (!problem || !problem.optional || !state.session) return;
  troubleSkip.disabled = true;
  loadingSkip.disabled = true;
  const opening = Boolean(problem.opening);
  try {
    await getJson("/api/skip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.session.id, role: problem.optional }),
    });
    hideTrouble();
    hideLoadingTrouble();
    state.trouble = null;
    state.busy = false;
    await finishScene({ repair: true, opening });
  } catch (error) {
    if (error.name === "Cancelled") return;
    if (!state.trouble) {
      state.trouble = problem;
    }
    state.trouble.message = explainProblem(error.message);
    state.trouble.optional = optionalRole(state.trouble.message) || problem.optional;
    state.busy = false;
    if (opening) paintLoadingTrouble(false);
    else paintTrouble(false);
  }
}

troubleSkip.addEventListener("click", () => {
  if (!state.trouble || troubleSkip.disabled) return;
  skipPiece();
});

loadingSkip.addEventListener("click", () => {
  if (!state.trouble || !state.trouble.opening || loadingSkip.disabled) return;
  skipPiece();
});

troubleAbort.addEventListener("click", showTitle);

loadingRetry.addEventListener("click", async () => {
  if (!state.trouble || !state.trouble.opening || loadingRetry.disabled) return;
  loadingRetry.disabled = true;
  beginOpeningRepair();
});

loadingAbort.addEventListener("click", showTitle);

replay.addEventListener("click", () => {
  if (!state.session) return;
  playNarration(true);
});

home.addEventListener("click", showTitle);

document.addEventListener("keydown", (event) => {
  if (state.screen !== "stage" || state.busy || state.trouble) return;
  if (event.target === actionInput) return;
  const index = Number(event.key) - 1;
  if (index >= 0 && index < choiceButtons.length && !choiceButtons[index].disabled) {
    choiceButtons[index].click();
  }
});

reroll.addEventListener("click", () => {
  rollThemes().catch(() => {
    setThemeStatus("The worlds did not come back.", false, true);
  });
});
themeRetry.addEventListener("click", () => {
  rollThemes().catch(() => {
    setThemeStatus("The worlds did not come back.", false, true);
  });
});

const modelDock = document.querySelector("#model-dock");
const modelSimple = document.querySelector("#model-simple");
const modelAdvanced = document.querySelector("#model-advanced");
const modelMenuClip = document.querySelector("#model-menu-clip");
const modelSeats = document.querySelector("#model-seats");
const modelSeatEdit = document.querySelector("#model-seat-edit");
const modelPolicy = document.querySelector("#model-policy");
const modelSimpleNote = document.querySelector("#model-simple-note");
const modelConfirm = document.querySelector("#model-confirm");
const modelPlaceLabel = document.querySelector("#model-place-label");
const modelPlaces = document.querySelector("#model-places");
const modelCancel = document.querySelector("#model-cancel");
const modelUse = document.querySelector("#model-use");
const modelList = document.querySelector("#model-list");
const modelMap = document.querySelector("#model-map");
const modelHolds = document.querySelector("#model-holds");
const modelNote = document.querySelector("#model-note");
const modelButtons = {
  text: document.querySelector("#model-text"),
  image: document.querySelector("#model-image"),
  voice: document.querySelector("#model-voice"),
  music: document.querySelector("#model-music"),
};
const modelRoleIds = ["text", "image", "voice", "music"];
function musicBpm(session) {
  const bpm = session && session.bible && Number(session.bible.music_bpm);
  if (!bpm || bpm < 60 || bpm > 160) return 90;
  return bpm;
}

function musicBarSeconds(session) {
  return (4 * 60) / musicBpm(session);
}

const MUSIC_OPEN = 0.32;
const MUSIC_DUCK = 0.1;
const MUSIC_DUCK_MS = 420;
function makeMusicVoice() {
  return { gain: null, node: null, level: 0, buffer: null, origin: 0 };
}
let musicCtx = null;
let musicMaster = null;
let musicLive = makeMusicVoice();
let musicIdle = makeMusicVoice();
let musicSrc = "";
let musicPending = "";
let musicGain = MUSIC_OPEN;
let musicRest = MUSIC_OPEN;
let musicFade = 0;
let musicGainRamp = 0;
const musicBuffers = new Map();
document.addEventListener("pointerdown", () => musicGraph(), true);
document.addEventListener("keydown", () => musicGraph(), true);

function musicGraph() {
  if (musicCtx) {
    if (musicCtx.state === "suspended") musicCtx.resume();
    return musicCtx;
  }
  const Ctx = window.AudioContext || window.webkitAudioContext;
  musicCtx = new Ctx();
  musicMaster = musicCtx.createGain();
  musicMaster.gain.value = musicGain;
  musicMaster.connect(musicCtx.destination);
  for (const voice of [musicLive, musicIdle]) {
    voice.gain = musicCtx.createGain();
    voice.gain.gain.value = voice.level;
    voice.gain.connect(musicMaster);
  }
  return musicCtx;
}

function loadMusic(src) {
  const cached = musicBuffers.get(src);
  if (cached) return cached;
  const pending = fetch(src).then((response) => {
    if (!response.ok) throw new Error(String(response.status));
    return response.arrayBuffer();
  }).then((bytes) => musicGraph().decodeAudioData(bytes));
  musicBuffers.set(src, pending);
  pending.catch(() => musicBuffers.delete(src));
  return pending;
}

function applyMusicLevel(voice, amount) {
  if (!voice) return;
  voice.level = amount;
  if (voice.gain) voice.gain.gain.value = Math.max(0, Math.min(1, amount));
}

function paintMusicGain() {
  if (musicMaster) musicMaster.gain.value = musicGain;
  for (const voice of [musicLive, musicIdle]) {
    if (voice.gain) voice.gain.gain.value = Math.max(0, Math.min(1, voice.level));
  }
}

function rampMusicGain(target, ms) {
  const token = musicGainRamp + 1;
  musicGainRamp = token;
  const from = musicGain;
  const started = performance.now();
  const step = () => {
    if (musicGainRamp !== token) return;
    const t = Math.min(1, (performance.now() - started) / Math.max(1, ms));
    const eased = t * t * (3 - 2 * t);
    musicGain = from + (target - from) * eased;
    paintMusicGain();
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setMusicDuck(on) {
  musicRest = on ? MUSIC_DUCK : MUSIC_OPEN;
  // A clip that has not started yet fades toward this level from silence.
  if (!musicSrc) return;
  rampMusicGain(musicRest, MUSIC_DUCK_MS);
}

function stopVoice(voice) {
  if (!voice || !voice.node) return;
  try {
    voice.node.stop();
  } catch {
    /* The phrase already ended. */
  }
  voice.node.disconnect();
  voice.node = null;
  voice.buffer = null;
  voice.origin = 0;
}

function stopMusic() {
  musicFade += 1;
  musicGainRamp += 1;
  musicSrc = "";
  musicPending = "";
  musicRest = MUSIC_OPEN;
  musicGain = MUSIC_OPEN;
  for (const slot of [musicLive, musicIdle]) {
    stopVoice(slot);
    slot.level = 0;
    if (slot.gain) {
      try {
        slot.gain.disconnect();
      } catch {
        /* The gain node is already gone. */
      }
      slot.gain = null;
    }
  }
  const ctx = musicCtx;
  musicCtx = null;
  musicMaster = null;
  if (ctx && ctx.state !== "closed") ctx.close().catch(() => {});
}

window.addEventListener("pagehide", () => {
  voice.pause();
  voice.removeAttribute("src");
  stopMusic();
});

function sceneMusic(session) {
  const scene = currentScene(session);
  const panel = scene && (scene.panels || [])[0];
  if (!scene || !panel || !panel.music) return { src: "", hold: false, mode: "hold" };
  return {
    src: mediaUrl(session.id, panel.music),
    hold: scene.music === "hold",
    mode: scene.music || "hold",
  };
}

function voicePosition(voice) {
  if (!voice.buffer || !musicCtx) return 0;
  const duration = voice.buffer.duration;
  let elapsed = musicCtx.currentTime - voice.origin;
  elapsed %= duration;
  if (elapsed < 0) elapsed += duration;
  return elapsed;
}

function alignedOffset(outgoing, buffer, session) {
  const bar = musicBarSeconds(session);
  const there = voicePosition(outgoing);
  const phase = there % bar;
  const duration = buffer.duration;
  if (!duration || !Number.isFinite(duration)) return 0;
  const sameBar = Math.floor(there / bar) * bar + phase;
  if (sameBar < duration) return sameBar;
  if (phase < duration) return phase;
  return 0;
}

function startVoice(voice, buffer, when, offset) {
  musicGraph();
  stopVoice(voice);
  const duration = buffer.duration;
  if (!duration) return;
  const wrapped = ((offset % duration) + duration) % duration;
  const startAt = Math.max(when, musicCtx.currentTime);
  const position = (wrapped + Math.max(0, startAt - when)) % duration;
  const node = musicCtx.createBufferSource();
  node.buffer = buffer;
  // The device repeats the phrase. An audio element would seek to the
  // start and play silence while it does, and the page would have to stay
  // awake to keep feeding a buffer.
  node.loop = true;
  node.connect(voice.gain);
  node.start(startAt, position);
  voice.node = node;
  voice.buffer = buffer;
  voice.origin = startAt - position;
}

function handMusic(session) {
  if (!session) return;
  const next = sceneMusic(session);
  if (!next.src) return;
  if (next.hold && musicSrc) return;
  if (next.src === musicSrc || next.src === musicPending) return;
  const fadeToken = musicFade + 1;
  musicFade = fadeToken;
  const starting = !musicSrc;
  musicPending = next.src;
  loadMusic(next.src).then((buffer) => {
    if (musicFade !== fadeToken) return;
    if (starting) musicGain = 0;
    musicGraph();
    musicSrc = next.src;
    musicPending = "";
    if (starting) {
      // The first phrase has nothing under it, so it rises from silence.
      // Narration already playing holds that rise at the ducked level.
      applyMusicLevel(musicLive, 1);
      paintMusicGain();
      startVoice(musicLive, buffer, musicCtx.currentTime, 0);
      rampMusicGain(musicRest, musicBarSeconds(session) * 1000);
      return;
    }
    const outgoing = musicLive;
    const incoming = musicIdle;
    // A lean sits on the loop already playing for two bars, on the same beat.
    const bars = next.mode === "lean" ? 2 : 1;
    const fadeMs = musicBarSeconds(session) * bars * 1000;
    applyMusicLevel(incoming, 0);
    startVoice(incoming, buffer, musicCtx.currentTime, alignedOffset(outgoing, buffer, session));
    const started = performance.now();
    const step = () => {
      if (musicFade !== fadeToken) return;
      const t = Math.min(1, (performance.now() - started) / fadeMs);
      applyMusicLevel(outgoing, 1 - t);
      applyMusicLevel(incoming, t);
      if (t < 1) {
        requestAnimationFrame(step);
        return;
      }
      stopVoice(outgoing);
      applyMusicLevel(outgoing, 0);
      musicLive = incoming;
      musicIdle = outgoing;
    };
    requestAnimationFrame(step);
  }).catch(() => {
    if (musicFade === fadeToken) musicPending = "";
  });
}
let modelState = null;
let modelBaseline = null;
let modelDraft = null;
let modelCommitting = false;
let modelView = "simple";
let modelPanesRevealed = false;
let modelOpenRole = "text";
let modelTouched = false;
let modelSnap = null;
let modelApplying = false;

const GB = 1_000_000_000;

function copyChoice(state) {
  const choice = {};
  for (const role of state.roles) {
    choice[role.id] = {
      id: role.selected.id,
      device: role.selected.device,
      hold: role.selected.hold !== false,
    };
  }
  return choice;
}

function sameChoice(left, right) {
  if (!left || !right) return false;
  return JSON.stringify(left) === JSON.stringify(right);
}

function draftPick(roleId) {
  const choice = (modelDraft || {})[roleId];
  const role = modelState.roles.find((item) => item.id === roleId);
  if (!role || !choice) return null;
  if (!choice.id) return null;
  const model = role.models.find((item) => item.id === choice.id);
  const device = model && model.devices.find((item) => item.id === choice.device);
  if (!model || !device) return null;
  return { role, model, device, hold: choice.hold };
}

function formatBytes(value) {
  if (value >= GB) return `${(value / GB).toFixed(1)} GB`;
  if (value >= 1_000_000) return `${Math.round(value / 1_000_000)} MB`;
  return `${Math.round(value / 1024)} KB`;
}

function formatLoad(seconds) {
  if (!seconds) return "";
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  return `${Math.round(seconds)}s`;
}

function formatSum(left, right) {
  const total = Math.round((parseFloat(left) + parseFloat(right)) * 10) / 10;
  if (Number.isInteger(total)) return `${total}s`;
  return `${total.toFixed(1)}s`;
}

function formatSceneWait(seconds) {
  const whole = Math.max(1, Math.round(seconds));
  if (whole < 60) return `${whole}s`;
  const minutes = Math.floor(whole / 60);
  const remain = whole % 60;
  return remain ? `${minutes}m ${remain}s` : `${minutes}m`;
}

function costParts(device, roleId) {
  if (!device) return { total: 0, text: "", rows: [] };
  const plan = scheduleDraft();
  const kept = (roleId === "text" && plan.keep_text) || (roleId === "image" && plan.keep_image);
  const load = kept ? 0 : Number(device.load_seconds) || 0;
  const work = Number(device.work_seconds) || 0;
  if (load && work) {
    const loadText = formatLoad(load);
    const workText = formatLoad(work);
    return {
      total: load + work,
      text: formatSum(loadText, workText),
      rows: [
        `${loadText} to load the model`,
        `${workText} for the model to do the work`,
      ],
    };
  }
  if (work) return { total: work, text: formatLoad(work), rows: [] };
  if (load) return { total: load, text: formatLoad(load), rows: [] };
  // A story startup is hidden once that model stays loaded. An unsplit
  // sample for any other seat is the whole run, including a long picture.
  const step = kept && roleId === "text" ? 0 : Number(device.step_seconds) || 0;
  if (!step) return { total: 0, text: "", rows: [] };
  return { total: step, text: formatLoad(step), rows: [] };
}

function mediaMark(roleId, total) {
  if (!modelDraft || roleId === "text" || !total) return "";
  const choice = modelDraft[roleId];
  if (!choice) return "";
  if (choice.hold === false) return "skipped";
  if (roleId === "music") return "";
  const otherId = roleId === "image" ? "voice" : "image";
  const other = draftPick(otherId);
  if (!other || other.hold === false || other.model.engine === "none") return "";
  const otherTotal = costParts(other.device, otherId).total;
  if (!otherTotal || total >= otherTotal) return "";
  return "parallel";
}

function describeCost(device, roleId) {
  const parts = costParts(device, roleId);
  return { text: parts.text, rows: parts.rows, mark: mediaMark(roleId, parts.total) };
}

function seatTime(described) {
  if (!described || !described.text) return "";
  if (described.mark === "skipped") return `${described.text} (no wait)`;
  if (described.mark === "parallel") return `${described.text} (in parallel)`;
  return described.text;
}

let costTip = null;

function ensureCostTip() {
  if (costTip) return costTip;
  costTip = document.createElement("div");
  costTip.className = "cost-tip";
  costTip.hidden = true;
  document.body.append(costTip);
  return costTip;
}

function showCostTip(anchor, rows) {
  const tip = ensureCostTip();
  tip.replaceChildren(...rows.map((row) => {
    const line = document.createElement("div");
    line.textContent = row;
    return line;
  }));
  tip.hidden = false;
  const box = anchor.getBoundingClientRect();
  const tipBox = tip.getBoundingClientRect();
  let left = box.left;
  let top = box.bottom + 8;
  if (left + tipBox.width > window.innerWidth - 8) left = window.innerWidth - tipBox.width - 8;
  if (top + tipBox.height > window.innerHeight - 8) top = Math.max(8, box.top - tipBox.height - 8);
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${top}px`;
}

function hideCostTip() {
  if (costTip) costTip.hidden = true;
}

function attachCostTip(node, rows) {
  if (!rows || rows.length < 2) return;
  node.addEventListener("mouseenter", () => showCostTip(node, rows));
  node.addEventListener("mouseleave", hideCostTip);
  node.addEventListener("focus", () => showCostTip(node, rows));
  node.addEventListener("blur", hideCostTip);
}

window.addEventListener("scroll", hideCostTip, true);

const modelAsk = document.querySelector("#model-ask");
const modelAskTitle = document.querySelector("#model-ask-title");
const modelAskBody = document.querySelector("#model-ask-body");
const modelAskYes = document.querySelector("#model-ask-yes");
const modelAskNo = document.querySelector("#model-ask-no");
let pendingDownload = null;
let watchingDownload = false;

function paintModelTips() {
  if (!modelState) return;
  const open = modelDock.classList.contains("open");
  for (const role of modelState.roles) {
    const picked = (modelDraft && modelDraft[role.id]) || role.selected;
    const model = role.models.find((item) => item.id === picked.id);
    const title = model ? modelParts(model).name : "";
    const device = model && model.devices.find((item) => item.id === picked.device);
    const described = device ? describeCost(device, role.id) : null;
    const load = described ? described.text : "";
    const label = model ? (load ? `${title} · ${load}` : title) : "None chosen";
    const button = modelButtons[role.id];
    const breakdown = described && described.rows.length ? `\n${described.rows.join("\n")}` : "";
    button.title = label + breakdown;
    button.setAttribute("aria-label", `${role.title}. ${label}`);
    button.classList.toggle("active", open);
  }
}

function stackedBar(parts, kind) {
  const bar = document.createElement("span");
  bar.className = "mem-bar";
  const total = parts.reduce((sum, part) => sum + part.bytes, 0);
  if (total <= 0) {
    const empty = document.createElement("i");
    empty.className = "mem-seg free";
    bar.append(empty);
    return bar;
  }
  parts.forEach((part) => {
    if (part.bytes <= 0) return;
    const seg = document.createElement("i");
    seg.className = `mem-seg ${part.name} ${kind}`;
    seg.style.flexGrow = String(part.bytes);
    if (part.role) seg.dataset.role = part.role;
    bar.append(seg);
  });
  return bar;
}

function projectSlices(side, slices) {
  if (modelState && modelState.memory_ready === false) return [{ name: "free", bytes: 1 }];
  const total = Math.max(0, side.total || 0);
  const others = Math.min(Math.max(0, side.others || 0), total);
  const room = total - others;
  let parts = slices.map((slice) => ({ ...slice, bytes: Math.max(0, slice.bytes || 0) })).filter((slice) => slice.bytes > 0);
  const want = parts.reduce((sum, part) => sum + part.bytes, 0);
  if (want > room && want > 0) {
    let used = 0;
    parts = parts.map((part, index) => {
      const bytes = index === parts.length - 1 ? Math.max(0, room - used) : Math.round(room * part.bytes / want);
      used += bytes;
      return { ...part, bytes };
    }).filter((part) => part.bytes > 0);
  }
  const shown = parts.reduce((sum, part) => sum + part.bytes, 0);
  return [
    ...parts,
    { name: "others", bytes: others },
    { name: "free", bytes: Math.max(0, room - shown) },
  ];
}

function memoryHead(name, amount, rate, detail) {
  const item = document.createElement("span");
  item.className = "mem-col";
  const title = document.createElement("span");
  title.className = "mem-title";
  title.textContent = name;
  const figure = document.createElement("span");
  figure.className = "mem-figure";
  const size = document.createElement("span");
  size.className = "mem-free";
  size.textContent = amount || "—";
  figure.append(size);
  if (rate) {
    const dot = document.createElement("span");
    dot.className = "mem-dot";
    dot.setAttribute("aria-hidden", "true");
    dot.textContent = "·";
    const extra = document.createElement("span");
    extra.className = "mem-rate";
    extra.textContent = rate;
    figure.append(dot, extra);
  }
  item.append(title, figure);
  if (detail) {
    const note = document.createElement("span");
    note.className = "mem-detail";
    note.textContent = detail;
    item.append(note);
  }
  return item;
}

function placedBytes(pick, key) {
  return (pick && pick.device && pick.device[key]) || 0;
}

function seatOf(roleId) {
  const pick = draftPick(roleId);
  if (!pick || pick.model.engine === "none") return null;
  return {
    gpu: placedBytes(pick, "gpu_bytes"),
    ram: placedBytes(pick, "ram_bytes"),
    cpu: pick.device.id === "cpu",
  };
}

function memoryRoom() {
  const picture = (modelState && modelState.memory) || {};
  const vram = picture.vram || {};
  const ram = picture.ram || {};
  return {
    vram: Math.max(0, (vram.total || 0) - (vram.others || 0)),
    ram: Math.max(0, (ram.total || 0) - (ram.others || 0)),
  };
}

function fitsLoad(seats, room) {
  let gpu = 0;
  let ram = 0;
  for (const seat of seats) {
    if (!seat) continue;
    gpu += seat.gpu || 0;
    ram += seat.ram || 0;
  }
  return gpu <= room.vram && ram <= room.ram;
}

const WATCH_LOW_COMMIT = 1500000000;
const WATCH_LOAD = { text: 5, image: 60, voice: 10, music: 20 };

function watchRoom() {
  const watch = modelState && modelState.watch;
  if (!watch || !watch.total_commit) return null;
  const totalVram = watch.total_vram || 0;
  return {
    commit: Math.min(watch.total_commit, (watch.free_commit || 0) + (watch.our_commit || 0)),
    vram: totalVram ? Math.min(totalVram, (watch.free_vram || 0) + (watch.our_vram || 0)) : 0,
    totalVram,
  };
}

function watchAsk(roleId) {
  const pick = draftPick(roleId);
  if (!pick || pick.model.engine === "none" || !pick.device) return null;
  const load = Number(pick.device.load_seconds);
  return {
    commit: pick.device.commit_bytes || 0,
    // The card share of the file. A mixed placement's full-card guess would
    // keep every phase apart, including a model small enough to share.
    vram: Math.min(pick.device.vram_need || 0, pick.device.gpu_bytes || 0) || (pick.device.gpu_bytes || 0),
    load: load > 0 ? load : (WATCH_LOAD[roleId] || 30),
    cpu: pick.device.id === "cpu",
  };
}

function watchFits(roles, room) {
  let commit = 0;
  let vram = 0;
  for (const role of roles) {
    const ask = watchAsk(role);
    if (!ask) continue;
    commit += ask.commit;
    vram += ask.vram;
  }
  if (room.commit < commit + WATCH_LOW_COMMIT) return false;
  if (vram <= 0 || room.totalVram <= 0) return true;
  return room.vram >= vram;
}

// Same rules as residency.plan_phases.
function scheduleFromWatch(room) {
  const has = (role) => Boolean(watchAsk(role));
  const music = watchAsk("music");
  const musicCpu = Boolean(music && music.cpu);
  const musicLater = Boolean(music && !music.cpu);
  const imageInWrite = has("text") && has("image") && watchFits(["text", "image"], room);
  const drawPresent = ["image", "voice", musicCpu ? "music" : ""].filter((role) => role && has(role));
  const textInDraw = has("text") && watchFits(["text", ...drawPresent], room);
  let kept = ["text", "image"].filter(has);
  if (musicLater) {
    while (kept.length && !watchFits(["music", ...kept], room)) {
      kept.sort((a, b) => watchAsk(a).load - watchAsk(b).load || a.localeCompare(b));
      kept.shift();
    }
  }
  const scoreOver = musicLater && !watchFits(["music", ...kept], room);
  if (scoreOver) kept = [];
  const moment = (id, roles, over) => {
    const chosen = ["text", "image", "voice", "music"].filter((role) => roles.includes(role) && has(role));
    if (!chosen.length) return null;
    let gpu = 0;
    let ram = 0;
    for (const role of chosen) {
      const seat = seatOf(role);
      gpu += (seat && seat.gpu) || 0;
      ram += (seat && seat.ram) || 0;
    }
    return { id, roles: chosen, gpu, ram, over };
  };
  const moments = [
    moment("write", ["text", ...(imageInWrite ? ["image"] : [])], has("text") && !watchFits(["text"], room)),
    moment("draw", [...(textInDraw ? ["text"] : []), ...drawPresent], drawPresent.length > 0 && !watchFits(drawPresent, room)),
    musicLater ? moment("score", ["music", ...kept], scoreOver) : null,
  ].filter(Boolean);
  return { keep_text: textInDraw, keep_image: imageInWrite, moments };
}

function scheduleDraft() {
  const room = watchRoom();
  if (room && ["text", "image", "voice", "music"].some((role) => {
    const ask = watchAsk(role);
    return ask && (ask.commit || ask.vram);
  })) return scheduleFromWatch(room);
  return scheduleFromFiles();
}

function scheduleFromFiles() {
  const seats = {
    text: seatOf("text"),
    image: seatOf("image"),
    voice: seatOf("voice"),
    music: seatOf("music"),
  };
  const room = memoryRoom();
  const text = seats.text;
  const image = seats.image;
  const voice = seats.voice;
  const music = seats.music;
  const musicCpu = Boolean(music && music.cpu);
  const musicLater = Boolean(music && !music.cpu);
  const draw = [image, voice, musicCpu ? music : null].filter(Boolean);
  const keepText = Boolean(text) && fitsLoad([text, ...draw], room);
  const keepImage = Boolean(text && image) && fitsLoad([text, image], room);
  let textInScore = false;
  let imageInScore = false;
  if (musicLater) {
    const carried = keepText && text ? [text] : [];
    if (image && fitsLoad([image, music, ...carried], room)) {
      imageInScore = true;
      textInScore = carried.length > 0;
    } else if (image && fitsLoad([image, music], room)) {
      imageInScore = true;
    } else if (carried.length && fitsLoad([text, music], room)) {
      textInScore = true;
    }
  }
  const moment = (id, label, included) => {
    const roles = ["text", "image", "voice", "music"].filter((role) => included.has(role) && seats[role]);
    if (!roles.length) return null;
    let gpu = 0;
    let ram = 0;
    for (const role of roles) {
      gpu += seats[role].gpu || 0;
      ram += seats[role].ram || 0;
    }
    return { id, label, roles, gpu, ram };
  };
  const moments = [
    moment("write", "While writing", new Set(["text", ...(keepImage ? ["image"] : [])])),
    moment("draw", "While drawing", new Set([
      ...(keepText ? ["text"] : []),
      ...(image ? ["image"] : []),
      ...(voice ? ["voice"] : []),
      ...(musicCpu ? ["music"] : []),
    ])),
    moment("score", "While composing", new Set([
      ...(textInScore ? ["text"] : []),
      ...(imageInScore ? ["image"] : []),
      ...(musicLater ? ["music"] : []),
    ])),
  ].filter(Boolean);
  return {
    keep_text: keepText,
    keep_image: keepImage,
    moments,
  };
}

function policyLine(plan) {
  if (plan.keep_text && plan.keep_image) return "The story and the art stay loaded.";
  if (plan.keep_text && !seatOf("image")) return "The story stays loaded.";
  if (plan.keep_text) return "The story stays loaded. The art model loads for each page.";
  if (plan.keep_image) return "The art stays loaded. The story model loads to write, then leaves.";
  return "Each model loads for its turn, then leaves.";
}

function sideRefused(roleId, kind) {
  const pick = draftPick(roleId);
  if (!pick || !pick.device || pick.device.fits !== false) return false;
  if (kind === "gpu") return pick.device.id === "gpu";
  return (pick.device.ram_bytes || 0) > 0;
}

function residentSlices(moment, kind) {
  const slices = [];
  for (const role of ["text", "image", "voice", "music"]) {
    if (!moment.roles.includes(role)) continue;
    const seat = seatOf(role);
    const bytes = (seat && seat[kind]) || 0;
    if (bytes <= 0) continue;
    const resident = role === "text" || role === "image" ? "ours" : "join";
    slices.push({ role, bytes, name: sideRefused(role, kind) ? "over" : resident });
  }
  return slices;
}

function phaseLabel(ids, onlyRow) {
  // All loaded is the one row that already holds every phase. A merged
  // stretch beside another row is named for the phases inside it.
  const order = ["write", "draw", "score"].filter((id) => ids.has(id));
  if (onlyRow && order.length > 1) return "All loaded";
  const names = { write: "writing", draw: "drawing", score: "composing" };
  const words = order.map((id) => names[id]);
  if (!words.length) return "While writing";
  return `While ${words.join(" and ")}`;
}

function memoryBars(moments) {
  const groups = [];
  for (const moment of moments) {
    const group = groups[groups.length - 1];
    const departed = group && ["text", "image"].some((role) => {
      return group.last.roles.includes(role) && !moment.roles.includes(role);
    });
    if (!group || departed) groups.push({ moments: [moment], last: moment });
    else {
      group.moments.push(moment);
      group.last = moment;
    }
  }
  const onlyRow = groups.length === 1;
  return groups.map((group) => {
    const ids = new Set(group.moments.map((item) => item.id));
    const label = phaseLabel(ids, onlyRow);
    const key = ["write", "draw", "score"].filter((id) => ids.has(id)).join("+");
    const present = { roles: ["text", "image", "voice", "music"].filter((role) => group.moments.some((moment) => moment.roles.includes(role))) };
    const gpu = residentSlices(present, "gpu");
    const ram = residentSlices(present, "ram");
    const stayed = [...gpu, ...ram].some((slice) => slice.name === "ours");
    const joined = [...gpu, ...ram].some((slice) => slice.name === "join");
    const over = [...gpu, ...ram].some((slice) => slice.name === "over");
    return { key, label, gpu, ram, stayed, joined, over };
  });
}

const MEM_SEG_ORDER = ["text", "image", "voice", "music", "others", "free"];

function syncHead(node, name, amount, rate, detail) {
  node.querySelector(".mem-title").textContent = name;
  node.querySelector(".mem-free").textContent = amount || "—";
  const figure = node.querySelector(".mem-figure");
  let dot = figure.querySelector(".mem-dot");
  let rateNode = figure.querySelector(".mem-rate");
  if (rate) {
    if (!dot) {
      dot = document.createElement("span");
      dot.className = "mem-dot";
      dot.setAttribute("aria-hidden", "true");
      dot.textContent = "·";
      figure.append(dot);
    }
    if (!rateNode) {
      rateNode = document.createElement("span");
      rateNode.className = "mem-rate";
      figure.append(rateNode);
    }
    rateNode.textContent = rate;
  } else {
    if (dot) dot.remove();
    if (rateNode) rateNode.remove();
  }
  let note = node.querySelector(".mem-detail");
  if (detail) {
    if (!note) {
      note = document.createElement("span");
      note.className = "mem-detail";
      node.append(note);
    }
    note.textContent = detail;
  } else if (note) {
    note.remove();
  }
}

function dropSeg(seg) {
  if (seg._drop) return;
  seg.style.flexGrow = "0";
  if (reduceMotion.matches) {
    seg.remove();
    return;
  }
  seg._drop = window.setTimeout(() => {
    seg.remove();
  }, motionMs());
}

function syncBar(bar, parts) {
  const byKey = new Map();
  for (const part of parts) {
    if (!part || part.bytes <= 0) continue;
    byKey.set(part.role || part.name, part);
  }
  let previous = null;
  for (const key of MEM_SEG_ORDER) {
    const part = byKey.get(key);
    let seg = bar.querySelector(`[data-seg="${key}"]`);
    if (!part) {
      if (!seg) continue;
      dropSeg(seg);
      if (!seg.isConnected) continue;
      const held = previous ? previous.nextSibling : bar.firstChild;
      if (seg !== held) bar.insertBefore(seg, previous ? previous.nextSibling : bar.firstChild);
      previous = seg;
      continue;
    }
    const fresh = !seg;
    if (!seg) {
      seg = document.createElement("i");
      seg.dataset.seg = key;
      seg.style.flexGrow = "0";
      bar.append(seg);
    } else if (seg._drop) {
      window.clearTimeout(seg._drop);
      seg._drop = 0;
    }
    seg.className = `mem-seg ${part.name}`;
    if (part.role) seg.dataset.role = part.role;
    else delete seg.dataset.role;
    const target = String(part.bytes);
    if (fresh && modelMap.dataset.live === "1" && !reduceMotion.matches) {
      window.requestAnimationFrame(() => {
        seg.style.flexGrow = target;
      });
    } else {
      seg.style.flexGrow = target;
    }
    const anchor = previous ? previous.nextSibling : bar.firstChild;
    if (seg !== anchor) bar.insertBefore(seg, previous ? previous.nextSibling : bar.firstChild);
    previous = seg;
  }
}

function ensureMemoryMap() {
  if (modelMap.dataset.built === "1") return;
  modelMap.replaceChildren();
  const gpu = memoryHead("GPU", "", "", "");
  gpu.dataset.side = "gpu";
  const ram = memoryHead("RAM", "", "", "");
  ram.dataset.side = "ram";
  const stage = document.createElement("div");
  stage.className = "mem-stage";
  stage._rows = new Map();
  const legend = document.createElement("p");
  legend.className = "mem-legend";
  modelMap.append(document.createElement("span"), gpu, ram, stage, legend);
  modelMap.dataset.built = "1";
}

function clearMemoryMap() {
  const stage = modelMap.querySelector(".mem-stage");
  if (stage && stage._rows) {
    for (const row of stage._rows.values()) {
      if (row._leave) window.clearTimeout(row._leave);
      for (const seg of row.querySelectorAll(".mem-seg")) {
        if (seg._drop) window.clearTimeout(seg._drop);
      }
    }
  }
  modelMap.replaceChildren();
  delete modelMap.dataset.built;
  delete modelMap.dataset.live;
}

function paintMemoryMap() {
  if (!modelState || !modelDraft) {
    clearMemoryMap();
    return;
  }
  ensureMemoryMap();
  const picture = livePicture();
  const vram = picture.vram || {};
  const ram = picture.ram || {};
  modelMap.style.setProperty("--mem-cols", `16.5rem minmax(0, ${Math.max(vram.total || 0, 1)}fr) minmax(0, ${Math.max(ram.total || 0, 1)}fr)`);
  syncHead(modelMap.querySelector('[data-side="gpu"]'), "GPU", vram.label, vram.rate, vram.detail);
  syncHead(modelMap.querySelector('[data-side="ram"]'), "RAM", ram.label, ram.rate, ram.detail);
  const bars = memoryBars(scheduleDraft().moments);
  const stage = modelMap.querySelector(".mem-stage");
  const rows = stage._rows;
  const animate = modelMap.dataset.live === "1" && !reduceMotion.matches;
  const seen = new Set();
  bars.forEach((bar, index) => {
    seen.add(bar.key);
    let row = rows.get(bar.key);
    const fresh = !row;
    if (!row) {
      row = document.createElement("div");
      row.className = "mem-row";
      row.dataset.key = bar.key;
      const title = document.createElement("span");
      title.className = "mem-label";
      const gpuBar = document.createElement("span");
      gpuBar.className = "mem-bar";
      const ramBar = document.createElement("span");
      ramBar.className = "mem-bar";
      row.append(title, gpuBar, ramBar);
      rows.set(bar.key, row);
      stage.append(row);
    } else if (row._leave) {
      window.clearTimeout(row._leave);
      row._leave = 0;
      row.classList.remove("is-out");
    }
    row.querySelector(".mem-label").textContent = bar.label;
    row.querySelector(".mem-label").dataset.roles = [...new Set([...bar.gpu, ...bar.ram].map((slice) => slice.role).filter(Boolean))].join(" ");
    row.style.top = `calc(${index} * (var(--mem-row) + var(--mem-gap)))`;
    syncBar(row.children[1], projectSlices(vram, bar.gpu));
    syncBar(row.children[2], projectSlices(ram, bar.ram));
    if (fresh && animate) {
      row.classList.add("is-in");
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => row.classList.remove("is-in"));
      });
    }
  });
  for (const [key, row] of rows) {
    if (seen.has(key) || row._leave) continue;
    row.classList.add("is-out");
    if (!animate) {
      row.remove();
      rows.delete(key);
      continue;
    }
    row._leave = window.setTimeout(() => {
      row.remove();
      rows.delete(key);
    }, motionMs());
  }
  const stayed = bars.some((bar) => bar.stayed);
  const joined = bars.some((bar) => bar.joined);
  const over = bars.some((bar) => bar.over);
  const swatch = (name, text) => `<i class="swatch ${name}"></i> ${text}`;
  modelMap.querySelector(".mem-legend").innerHTML = [
    stayed ? swatch("ours", "In use") : "",
    joined ? swatch("join", "Joins, then leaves") : "",
    over ? swatch("over", "Doesn't fit") : "",
    swatch("others", "Other apps"),
    swatch("free", "Free"),
  ].filter(Boolean).join(" ");
  modelMap.dataset.live = "1";
  refreshResident();
}

let residentPointer = null;

function residentLines(roleId) {
  const pick = draftPick(roleId);
  const role = modelState && modelState.roles.find((item) => item.id === roleId);
  const title = (role && role.title) || roleId;
  const name = pick ? modelParts(pick.model).name : "";
  return [title, name].filter(Boolean);
}

function clearResident() {
  modelMap.classList.remove("is-picking");
  for (const node of modelMap.querySelectorAll(".is-hot")) node.classList.remove("is-hot");
  hideCostTip();
}

function showResident(roleId, anchor) {
  modelMap.classList.add("is-picking");
  for (const node of modelMap.querySelectorAll(".is-hot")) node.classList.remove("is-hot");
  for (const seg of modelMap.querySelectorAll(`.mem-seg[data-role="${roleId}"]`)) seg.classList.add("is-hot");
  for (const item of modelMap.querySelectorAll(".mem-label")) {
    const roles = (item.dataset.roles || "").split(" ");
    if (roles.includes(roleId)) item.classList.add("is-hot");
  }
  showCostTip(anchor, residentLines(roleId));
}

function refreshResident() {
  if (!residentPointer) return;
  const node = document.elementFromPoint(residentPointer.x, residentPointer.y);
  const seg = node && node.closest ? node.closest(".mem-seg[data-role]") : null;
  if (!seg || !modelMap.contains(seg)) {
    clearResident();
    return;
  }
  showResident(seg.dataset.role, seg);
}

if (!modelMap.dataset.residents) {
  modelMap.dataset.residents = "1";
  modelMap.addEventListener("mousemove", (event) => {
    residentPointer = { x: event.clientX, y: event.clientY };
    const seg = event.target.closest ? event.target.closest(".mem-seg[data-role]") : null;
    if (!seg) {
      clearResident();
      return;
    }
    showResident(seg.dataset.role, seg);
  });
  modelMap.addEventListener("mouseleave", () => {
    residentPointer = null;
    clearResident();
  });
}

let memoryPoll = 0;

function livePicture() {
  const picture = (modelState && modelState.memory) || {};
  const watch = modelState && modelState.watch;
  if (!watch || !watch.total_vram) return picture;
  const vram = Object.assign({}, picture.vram || {});
  const total = watch.total_vram;
  const free = Math.max(0, watch.free_vram || 0);
  const ours = Math.min(Math.max(0, watch.our_vram || 0), Math.max(0, total - free));
  vram.total = total;
  vram.free = free;
  vram.ours = ours;
  vram.others = Math.max(0, total - free - ours);
  return Object.assign({}, picture, { vram });
}

function applyRuntime(body) {
  if (!modelState || !body) return false;
  modelState.memory = body.memory;
  modelState.vram_next_bytes = body.vram_next_bytes;
  modelState.ram_next_bytes = body.ram_next_bytes;
  if (body.setup) modelState.setup = body.setup;
  if (body.recommend) modelState.recommend = body.recommend;
  if (typeof body.stay === "boolean") modelState.stay = body.stay;
  if (typeof body.text_running === "boolean") modelState.text_running = body.text_running;
  if (typeof body.sizes_ready === "boolean") modelState.sizes_ready = body.sizes_ready;
  let listChanged = false;
  const fetchKey = JSON.stringify(body.fetch || null);
  if (fetchKey !== JSON.stringify(modelState.fetch || null)) {
    modelState.fetch = body.fetch || modelState.fetch;
    listChanged = true;
  }
  for (const role of body.roles || []) {
    const have = modelState.roles.find((item) => item.id === role.id);
    if (!have) continue;
    const order = role.models.map((model) => model.id).join("\n");
    const previous = have.models.map((model) => model.id).join("\n");
    for (const model of role.models) {
      const local = have.models.find((item) => item.id === model.id);
      if (!local) continue;
      if (local.bytes !== model.bytes || local.size !== model.size) {
        local.bytes = model.bytes;
        local.size = model.size;
        local.label = model.label;
        listChanged = true;
      }
      if (
        local.present !== model.present
        || local.downloadable !== model.downloadable
        || local.needs_tool !== model.needs_tool
        || local.removable !== model.removable
      ) {
        local.present = model.present;
        local.downloadable = model.downloadable;
        local.needs_tool = model.needs_tool;
        local.removable = model.removable;
        local.note = model.note;
        listChanged = true;
      }
      for (const device of model.devices) {
        const slot = local.devices.find((item) => item.id === device.id);
        if (!slot) continue;
        if (slot.fits !== device.fits || slot.ok !== device.ok || slot.reason !== device.reason || slot.supported !== device.supported) {
          listChanged = true;
        }
        slot.fits = device.fits;
        slot.ok = device.ok;
        slot.reason = device.reason;
        slot.supported = device.supported;
        slot.gpu_bytes = device.gpu_bytes;
        slot.ram_bytes = device.ram_bytes;
        slot.gpu = device.gpu;
        slot.ram = device.ram;
        if (slot.commit_bytes !== device.commit_bytes || slot.vram_need !== device.vram_need) {
          slot.commit_bytes = device.commit_bytes;
          slot.vram_need = device.vram_need;
          listChanged = true;
        }
        if (
          slot.load_seconds !== device.load_seconds
          || slot.work_seconds !== device.work_seconds
          || slot.step_seconds !== device.step_seconds
        ) {
          slot.load_seconds = device.load_seconds;
          slot.work_seconds = device.work_seconds;
          slot.step_seconds = device.step_seconds;
          listChanged = true;
        }
      }
    }
    if (order !== previous) {
      const byId = new Map(have.models.map((model) => [model.id, model]));
      have.models = role.models.map((model) => byId.get(model.id)).filter(Boolean);
      listChanged = true;
    }
  }
  return listChanged;
}

function beginMemoryWatch() {
  const ticket = ++memoryPoll;
  const tick = async () => {
    if (ticket !== memoryPoll || !modelDock.classList.contains("open")) return;
    try {
      const body = await getJson("/api/runtime?watch=1");
      if (ticket !== memoryPoll || !modelState) return;
      const previousAt = Number(modelState.memory_at || 0);
      const previousWatch = JSON.stringify(modelState.watch || null);
      const nextAt = Number(body.memory_at || 0);
      const previousSetup = JSON.stringify(modelState.setup || null);
      const listChanged = applyRuntime(body);
      modelState.memory_at = nextAt;
      modelState.memory_ready = Boolean(body.memory_ready);
      if (body.watch) modelState.watch = body.watch;
      const watchChanged = JSON.stringify(modelState.watch || null) !== previousWatch;
      const setupChanged = JSON.stringify(modelState.setup || null) !== previousSetup;
      if (usingSuggestion()) fillFromSetup();
      if (nextAt !== previousAt || setupChanged || listChanged || watchChanged) paintModelMenu();
      if (!modelAsk.hidden) paintAsk();
      if (choiceFits() && modelNote.textContent === "Choose a placement that fits.") {
        modelNote.textContent = storyOnDisk()
          ? "The next scene uses this choice."
          : "Choose a story model.";
      }
    } catch {
      /* The last reading stays up. */
    }
    if (ticket === memoryPoll) setTimeout(tick, 1000);
  };
  tick();
}

function endMemoryWatch() {
  memoryPoll += 1;
}

function storyOnDisk() {
  if (!modelState) return false;
  const role = modelState.roles.find((item) => item.id === "text");
  if (!role) return false;
  const draft = modelDraft && modelDraft.text;
  const draftModel = draft && role.models.find((item) => item.id === draft.id);
  if (draftModel && draftModel.present) return true;
  const base = modelBaseline && modelBaseline.text;
  const baseModel = base && role.models.find((item) => item.id === base.id);
  if (baseModel && baseModel.present) return true;
  const saved = role.models.find((item) => item.id === role.selected.id);
  return Boolean(saved && saved.present);
}

function paintTitleGate() {
  if (!modelState || state.screen !== "title") return;
  if (!storyOnDisk()) {
    state.themeTicket += 1;
    state.worldsStarted = false;
    lede.textContent = "Choose a story model.";
    setThemeStatus("");
    begin.disabled = state.busy;
    reroll.hidden = true;
    if (!state.storyPrompted) {
      state.storyPrompted = true;
      modelDock.classList.add("open");
      beginMemoryWatch();
      paintModelTips();
      paintModelMenu();
    }
    refreshHealth().catch(() => {});
    return;
  }
  lede.textContent = "Choose a world";
  reroll.hidden = false;
  if (!state.worldsStarted) {
    state.worldsStarted = true;
    loadThemes().catch(() => setThemeStatus("Type a world of your own."));
  }
  refreshHealth().catch(() => {});
}

const SPEED_MARK = `<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" d="M13 3L5 13h6l-1 8 9-12h-6l0-6z"/></svg>`;
const QUALITY_MARK = `<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" d="M12 3.5l6.5 6.5L12 20.5 5.5 10z"/></svg>`;
const BIN_MARK = `<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" d="M9 4h6M4 7h16M7 7l1 13h8l1-13"/></svg>`;
const DOWNLOAD_MARK = `<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" d="M12 4v10M8 10l4 4 4-4M5 19h14"/></svg>`;
const CANCEL_MARK = `<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" d="M6 6l12 12M18 6L6 18"/></svg>`;

function appendModelMeta(card, role, model) {
  const mid = document.createElement("div");
  mid.className = "model-mid";
  const tag = document.createElement("div");
  tag.className = "model-tag";
  tag.textContent = model.tag || "";
  mid.append(tag);
  const picks = (modelState.recommend && modelState.recommend[role.id]) || {};
  const row = document.createElement("div");
  row.className = "model-recs";
  for (const [key, label, icon] of [
    ["speed", "Speed recommendation", SPEED_MARK],
    ["quality", "Quality recommendation", QUALITY_MARK],
  ]) {
    if (picks[key] !== model.id) continue;
    const rec = document.createElement("span");
    rec.className = "model-rec";
    const text = document.createElement("span");
    text.className = "rec-label";
    text.textContent = label;
    const mark = document.createElement("span");
    mark.className = "model-mark";
    mark.title = label;
    mark.innerHTML = icon;
    rec.append(text, mark);
    row.append(rec);
  }
  if (row.childElementCount) mid.append(row);
  card.append(mid);
}

function placeWord(id) {
  if (id === "hybrid") return "MIXED";
  if (id === "cpu") return "RAM";
  return "GPU";
}

function appendTimes(card, role, model) {
  const row = document.createElement("div");
  row.className = "time-read";
  const chosen = (modelDraft || {})[role.id];
  for (const device of model.devices) {
    const item = document.createElement("span");
    const described = describeCost(device, role.id);
    const open = device.supported !== false && described.text;
    if (chosen && chosen.device === device.id) item.classList.add("here");
    item.textContent = open ? `${placeWord(device.id)} ${described.text}` : `${placeWord(device.id)} —`;
    if (device.supported !== false) attachCostTip(item, described.rows);
    row.append(item);
  }
  card.append(row);
}

function settleModelCards(role) {
  const nextIds = role.models.map((model) => model.id);
  const current = [...modelList.querySelectorAll(".model-card")];
  const sameCards = current.length > 0
    && current.length === nextIds.length
    && current.every((card) => nextIds.includes(card.dataset.id));
  const orderChanged = sameCards && current.some((card, index) => card.dataset.id !== nextIds[index]);
  const origin = new Map();
  if (orderChanged && !reduceMotion.matches && !modelAdvanced.hidden) {
    for (const card of current) {
      const box = card.getBoundingClientRect();
      if (box.width > 1 && box.height > 1) origin.set(card.dataset.id, box);
    }
  }
  modelList.replaceChildren(...role.models.map((model) => appendModel(role, model)));
  if (!origin.size) return;
  const fresh = [...modelList.querySelectorAll(".model-card")];
  for (const card of fresh) {
    const before = origin.get(card.dataset.id);
    if (!before) continue;
    const after = card.getBoundingClientRect();
    const dx = before.left - after.left;
    const dy = before.top - after.top;
    if (Math.abs(dx) < 1 && Math.abs(dy) < 1) continue;
    card.style.transition = "none";
    card.style.transform = `translate(${dx}px, ${dy}px)`;
    card.classList.add("is-moving");
    card.addEventListener("transitionend", () => card.classList.remove("is-moving"), { once: true });
  }
  void modelList.offsetWidth;
  for (const card of fresh) {
    if (!card.classList.contains("is-moving")) continue;
    card.style.transition = "";
    card.style.transform = "";
  }
}

function fadeLongNames() {
  document.querySelectorAll(".model-name").forEach((name) => {
    name.classList.toggle("fades", name.scrollWidth > name.clientWidth + 1);
  });
}

function appendModel(role, model) {
  const picked = (modelDraft || {})[role.id];
  const card = document.createElement("div");
  card.className = "model-card";
  card.dataset.id = model.id;
  if (picked && model.id === picked.id) card.classList.add("selected");
  if (model.builtin) card.classList.add("builtin");
  if (!model.present) card.classList.add("missing");
  const line = document.createElement("div");
  line.className = "model-line";
  const parts = modelParts(model);
  const name = document.createElement("div");
  name.className = "model-name";
  name.title = parts.name;
  name.append(document.createTextNode(parts.name));
  if (parts.params) {
    const quant = document.createElement("span");
    quant.className = "model-params";
    quant.textContent = parts.params;
    name.append(quant);
  }
  const job = fetchJob(role.id, model.id);
  const busy = job && (job.state === "waiting" || job.state === "active");
  if (busy) card.classList.add("is-fetching");
  const size = document.createElement("div");
  size.className = "model-size";
  size.textContent = busy ? fetchLabel(job) : (model.size || "");
  line.append(name, size);
  if (model.removable) {
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "model-remove";
    remove.title = "Delete";
    remove.setAttribute("aria-label", "Delete");
    remove.innerHTML = BIN_MARK;
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      removeModel(role, model, remove);
    });
    line.append(remove);
  }
  if (busy) line.append(cancelControl(role.id, model.id));
  if (job && job.state === "active" && !job.total) {
    const spin = document.createElement("span");
    spin.className = "bar-spinner";
    line.append(spin);
  }
  if ((!busy && !model.present && model.downloadable) || (!busy && model.needs_tool)) {
    const fetch = document.createElement("button");
    fetch.type = "button";
    fetch.className = "model-download";
    fetch.title = "Download";
    fetch.setAttribute("aria-label", "Download");
    fetch.innerHTML = DOWNLOAD_MARK;
    fetch.addEventListener("click", (event) => {
      event.stopPropagation();
      const picked = (modelDraft || {})[role.id];
      const device = picked && picked.id === model.id
        ? model.devices.find((item) => item.id === picked.device) || null
        : null;
      openAsk(role.id, model, device);
    });
    line.append(fetch);
  }
  card.append(line);
  if (job && job.state === "error" && job.message) {
    const note = document.createElement("p");
    note.className = "model-fetch-note";
    note.textContent = job.message;
    card.append(note);
  }
  appendFetchMeter(card, job);
  appendModelMeta(card, role, model);
  if (model.engine === "none") {
    card.addEventListener("click", (event) => {
    event.stopPropagation();
    chooseModel(role.id, model, { id: "cpu", ok: true, supported: true });
  });
    return card;
  }
  appendTimes(card, role, model);
  card.addEventListener("click", (event) => {
    event.stopPropagation();
    const prefer = (modelDraft[role.id] && modelDraft[role.id].device) || "hybrid";
    const device = model.devices.find((item) => item.id === prefer) || model.devices[0];
    if (device) chooseModel(role.id, model, device);
  });
  return card;
}

function appendHold(role) {
  const picked = modelDraft[role.id];
  const hold = document.createElement("label");
  hold.className = "hold-choice";
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = picked.hold !== false;
  box.addEventListener("click", (event) => event.stopPropagation());
  box.addEventListener("change", () => {
    modelDraft[role.id].hold = box.checked;
    modelTouched = true;
    paintModelMenu();
  });
  const title = document.createElement("span");
  title.className = "hold-title";
  const holdCopy = {
    image: "Wait for the art before the scene opens",
    voice: "Wait for the narration before the scene opens",
    music: "Wait for the music before the scene opens",
  };
  title.textContent = holdCopy[role.id] || "Wait for this before the scene opens";
  hold.append(box, title);
  return hold;
}

function usingSuggestion() {
  const saved = modelBaseline && modelBaseline.text && modelBaseline.text.id;
  return !saved && !modelTouched;
}

function fillFromSetup() {
  const setup = modelState && modelState.setup;
  if (!usingSuggestion() || !setup) return;
  for (const roleId of modelRoleIds) {
    const pick = setup[roleId];
    if (!pick || !pick.id || !modelDraft[roleId]) continue;
    modelDraft[roleId] = { id: pick.id, device: pick.device, hold: modelDraft[roleId].hold !== false };
  }
}

function missingPicks() {
  const missing = [];
  for (const roleId of modelRoleIds) {
    const pick = draftPick(roleId);
    if (!pick || pick.model.engine === "none") continue;
    if (pick.model.present && !pick.model.needs_tool) continue;
    missing.push(pick);
  }
  return missing;
}

function fitProblem() {
  if (!modelState || !modelDraft) return "";
  for (const roleId of modelRoleIds) {
    const pick = draftPick(roleId);
    if (!pick) return roleId === "text" ? "Choose a story model." : "";
    if (pick.model.engine === "none") continue;
    if (pick.device.supported === false) return pick.device.reason || `${modelParts(pick.model).name}. Only runs in memory`;
    if (pick.device.fits === false) return pick.device.reason || `${modelParts(pick.model).name} does not fit.`;
  }
  return "";
}

function choiceFits() {
  return !fitProblem() && missingPicks().length === 0;
}

function cancelControl(role, id) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "model-download";
  button.title = "Cancel";
  button.setAttribute("aria-label", "Cancel download");
  button.innerHTML = CANCEL_MARK;
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    cancelDownload(role, id);
  });
  return button;
}

async function cancelDownload(role, id) {
  try {
    modelState = await getJson("/api/runtime/download/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role, model: id }),
    });
    if (modelDock.classList.contains("open")) paintModelMenu();
    paintModelTips();
  } catch (error) {
    modelNote.textContent = error.message;
  }
}

function seatCard(role, mode) {
  const clickable = mode === "open" || mode === "select";
  const pick = draftPick(role.id);
  const job = pick && pick.model ? fetchJob(role.id, pick.model.id) : null;
  const fetching = job && (job.state === "waiting" || job.state === "active");
  const card = document.createElement(clickable && !fetching ? "button" : "div");
  card.className = "choice-seat";
  if (clickable) card.classList.add("is-hit");
  if (mode === "open") card.title = `Change ${role.title.toLowerCase()}`;
  if (clickable && !fetching) card.type = "button";
  if (mode === "select" && modelOpenRole === role.id) card.classList.add("on");
  if (pick && pick.device && (pick.device.fits === false || pick.device.supported === false)) card.classList.add("bad");
  const kicker = document.createElement("div");
  kicker.className = "seat-kicker";
  kicker.textContent = role.title;
  const name = document.createElement("span");
  name.className = "seat-name";
  name.textContent = pick ? modelParts(pick.model).name : "None chosen";
  card.append(kicker, name);
  const note = document.createElement("span");
  note.className = "seat-note";
  note.textContent = fetching ? fetchLabel(job) : ((pick && pick.model.tag) || "");
  card.append(note);
  if (fetching) card.append(cancelControl(role.id, pick.model.id));
  const time = document.createElement("div");
  time.className = "seat-time";
  const described = pick ? describeCost(pick.device, role.id) : null;
  if (described && described.mark) time.classList.add("is-skipped");
  time.textContent = seatTime(described);
  if (described) attachCostTip(time, described.rows);
  card.append(time);
  if (fetching) appendFetchMeter(card, job);
  if (clickable) {
    card.addEventListener("click", (event) => {
      event.stopPropagation();
      if (mode === "open") {
        enterAdvanced(role.id);
        return;
      }
      modelOpenRole = role.id;
      paintModelMenu();
    });
  }
  return card;
}

function flashMenu() {
  const menu = document.querySelector("#model-menu");
  menu.classList.remove("refuse");
  void menu.offsetWidth;
  menu.classList.add("refuse");
  setTimeout(() => menu.classList.remove("refuse"), 700);
}

function paintModelMenu() {
  hideCostTip();
  if (!modelState || !modelDraft || modelApplying) return;
  fillFromSetup();
  const problem = fitProblem();
  const missing = missingPicks();
  const simple = modelView === "simple";
  const reveal = modelPanesRevealed;
  if (!reveal) {
    modelSimple.style.transition = "none";
    modelAdvanced.style.transition = "none";
  }
  modelSimple.classList.toggle("is-on", simple);
  modelSimple.classList.toggle("is-off", !simple);
  modelAdvanced.classList.toggle("is-on", !simple);
  modelAdvanced.classList.toggle("is-off", simple);
  modelSimple.hidden = reveal ? false : !simple;
  modelAdvanced.hidden = reveal ? false : simple;
  modelSimple.inert = !simple;
  modelAdvanced.inert = simple;
  if (!reveal) {
    void modelMenuClip.offsetHeight;
    modelSimple.style.transition = "";
    modelAdvanced.style.transition = "";
  }
  modelPolicy.textContent = policyLine(scheduleDraft());
  modelSimpleNote.textContent = problem;
  modelConfirm.textContent = missing.length ? "Download and play" : (state.screen === "title" ? "Play" : "Done");
  modelConfirm.disabled = Boolean(problem);
  modelNote.textContent = problem || "The next scene uses these.";
  modelUse.disabled = Boolean(problem);
  modelSeats.replaceChildren(...modelState.roles.map((role) => seatCard(role, "open")));
  modelSeatEdit.replaceChildren(...modelState.roles.map((role) => seatCard(role, "select")));
  const open = modelState.roles.find((role) => role.id === modelOpenRole) || modelState.roles[0];
  modelPlaceLabel.textContent = open ? `Where ${open.title.toLowerCase()} runs` : "";
  modelPlaces.replaceChildren();
  const openPick = open && draftPick(open.id);
  // None has nowhere to run. The row stays, so the list below does not jump.
  if (open) {
    const placeable = Boolean(openPick && openPick.model.engine !== "none");
    const devices = placeable
      ? openPick.model.devices
      : [{ id: "gpu" }, { id: "hybrid" }, { id: "cpu" }];
    for (const device of devices) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "place";
      if (placeable && device.id === openPick.device.id) button.classList.add("selected");
      if (!placeable || device.supported === false) button.classList.add("unavailable");
      if (!placeable || device.supported === false) button.disabled = true;
      button.textContent = placeWord(device.id);
      if (placeable && device.supported !== false) {
        const described = describeCost(device, open.id);
        if (described.text) {
          const time = document.createElement("span");
          time.className = "place-time";
          time.textContent = described.text;
          attachCostTip(time, described.rows);
          button.append(document.createTextNode(" "), time);
        }
        button.addEventListener("click", (event) => {
          event.stopPropagation();
          chooseModel(open.id, openPick.model, device);
        });
      }
      modelPlaces.append(button);
    }
  }
  paintMemoryMap();
  modelHolds.replaceChildren();
  if (open) {
    settleModelCards(open);
    if (open.id !== "text") {
      const chosen = open.models.find((item) => item.id === (modelDraft[open.id] || {}).id);
      if (chosen) {
        const opening = document.createElement("div");
        opening.className = "scene-open";
        const idle = chosen.engine === "none";
        if (idle) opening.classList.add("is-idle");
        const heading = document.createElement("p");
        heading.className = "scene-open-title";
        heading.textContent = "Opening a scene";
        const hold = appendHold(open);
        if (idle) hold.querySelector("input").disabled = true;
        opening.append(heading, hold);
        modelHolds.append(opening);
      }
    }
  }
  requestAnimationFrame(fadeLongNames);
}

async function refreshModels() {
  modelState = await getJson("/api/runtime");
  if (!modelDraft) {
    modelBaseline = copyChoice(modelState);
    modelDraft = copyChoice(modelState);
  }
  try {
    paintModelTips();
    if (modelDock.classList.contains("open")) paintModelMenu();
  } finally {
    paintTitleGate();
  }
}

function settleHypothetical() {
  if (!modelDraft || !modelBaseline) return;
  for (const roleId of modelRoleIds) {
    const pick = draftPick(roleId);
    if (!pick || pick.model.present) continue;
    modelDraft[roleId] = {
      id: modelBaseline[roleId].id,
      device: modelBaseline[roleId].device,
      hold: modelDraft[roleId].hold,
    };
  }
}

async function commitDraft() {
  if (modelCommitting) return false;
  settleHypothetical();
  try {
    applyRuntime(await getJson("/api/runtime"));
  } catch {
    /* The last reading decides. */
  }
  if (!choiceFits()) {
    paintModelMenu();
    return false;
  }
  if (!modelDraft || !modelBaseline || sameChoice(modelDraft, modelBaseline)) return true;
  modelCommitting = true;
  const applied = [];
  try {
    for (const roleId of ["image", "voice", "music", "text"]) {
      const next = modelDraft[roleId];
      const prev = modelBaseline[roleId];
      if (next.id === prev.id && next.device === prev.device && next.hold === prev.hold) continue;
      if (roleId === "text" && (next.id !== prev.id || next.device !== prev.device)) {
        modelNote.textContent = "Loading the story model.";
      }
      const body = { role: roleId, model: next.id, device: next.device };
      if (roleId !== "text") body.hold = next.hold;
      modelState = await getJson("/api/runtime", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (roleId === "text" && modelState.text_queued) {
        modelNote.textContent = "The story model changes when this request finishes.";
      }
      applied.push(roleId);
    }
    modelBaseline = copyChoice(modelState);
    modelDraft = copyChoice(modelState);
    return true;
  } catch (error) {
    for (const roleId of applied) {
      const prev = modelBaseline[roleId];
      const body = { role: roleId, model: prev.id, device: prev.device };
      if (roleId !== "text") body.hold = prev.hold;
      try {
        await getJson("/api/runtime", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      } catch (restoreError) {
        modelNote.textContent = restoreError.message;
      }
    }
    modelNote.textContent = error.message;
    return false;
  } finally {
    modelCommitting = false;
  }
}

function findModel(role, id) {
  const group = modelState && modelState.roles.find((item) => item.id === role);
  return group && group.models.find((item) => item.id === id);
}

function fetchJob(role, id) {
  const jobs = (modelState && modelState.fetch && modelState.fetch.jobs) || [];
  return jobs.find((job) => job.role === role && job.model === id) || null;
}

function fetchLabel(job) {
  if (!job || job.state === "waiting") return "Waiting";
  if (job.total) return `${formatBytes(job.received)} of ${formatBytes(job.total)}`;
  return job.message || "Downloading";
}

function appendFetchMeter(parent, job) {
  if (!job || (job.state !== "waiting" && job.state !== "active")) return;
  const meter = document.createElement("div");
  meter.className = "model-meter";
  const fill = document.createElement("div");
  const total = Number(job.total) || 0;
  const received = Number(job.received) || 0;
  if (job.state === "active" && !total) meter.classList.add("is-unknown");
  else fill.style.width = total ? `${Math.min(100, (received / total) * 100)}%` : "0%";
  meter.append(fill);
  parent.append(meter);
}

let askFade = 0;

function afterFade(node, done) {
  let settled = false;
  const finish = () => {
    if (settled) return;
    settled = true;
    node.removeEventListener("transitionend", onEnd);
    done();
  };
  const onEnd = (event) => {
    if (event.target === node && event.propertyName === "opacity") finish();
  };
  node.addEventListener("transitionend", onEnd);
  if (reduceMotion.matches) finish();
  else setTimeout(finish, motionMs() + 80);
}

function revealAsk() {
  askFade += 1;
  modelAsk.hidden = false;
  modelAsk.classList.remove("closing");
  if (modelAsk.classList.contains("shown")) return;
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      if (!modelAsk.hidden && !modelAsk.classList.contains("closing")) modelAsk.classList.add("shown");
    });
  });
}

function hideAsk() {
  if (modelAsk.hidden || modelAsk.classList.contains("closing")) return;
  const token = ++askFade;
  modelAsk.classList.add("closing");
  modelAsk.classList.remove("shown");
  afterFade(modelAsk, () => {
    if (askFade !== token) return;
    modelAsk.classList.remove("closing");
    modelAsk.hidden = true;
  });
}

function closeAsk() {
  hideAsk();
  pendingDownload = null;
}

function dismissAsk() {
  closeAsk();
}

function askItems() {
  return (pendingDownload && pendingDownload.items) || [];
}

function askName(item) {
  const model = findModel(item.role, item.id);
  return (model && modelParts(model).name) || splitModelTitle(item.name).name;
}

function nameList(names) {
  if (names.length <= 1) return names[0] || "";
  if (names.length === 2) return `${names[0]} and ${names[1]}`;
  return `${names.slice(0, -1).join(", ")}, and ${names[names.length - 1]}`;
}

function toolLead(models) {
  const needing = models.filter((model) => model.needs_tool);
  if (!needing.length) return "";
  if (needing.every((model) => model.role === "music")) return "The music program is installed first. ";
  if (needing.every((model) => model.role !== "music")) return "The voice tool is installed first. ";
  return "The missing programs are installed first. ";
}

function pendingStill() {
  return askItems().filter((item) => {
    const model = findModel(item.role, item.id);
    if (!model) return true;
    if (model.needs_tool) return true;
    return !model.present;
  });
}

function paintAsk() {
  if (!pendingDownload || !modelState) return;
  const items = askItems();
  const still = pendingStill();
  const one = still.length === 1 ? findModel(still[0].role, still[0].id) : null;
  const singleName = one ? askName(still[0]) : "";
  if (still.length > 1) modelAskTitle.textContent = "Download these?";
  else if (one && one.downloadable && !one.present) modelAskTitle.textContent = `Download ${singleName}?`;
  else if (one && one.needs_tool) modelAskTitle.textContent = one.role === "music" ? "Install the music program?" : "Install the voice tool?";
  else modelAskTitle.textContent = singleName || (items[0] && askName(items[0])) || "";
  const canFetch = still.some((item) => {
    const model = findModel(item.role, item.id);
    return model && ((model.downloadable && !model.present) || model.needs_tool);
  });
  modelAskYes.hidden = !canFetch;
  modelAskNo.textContent = modelAskYes.hidden ? "Close" : "Not now";
  if (still.length > 1) {
    const models = still.map((item) => findModel(item.role, item.id)).filter(Boolean);
    if (!canFetch) {
      const first = models[0];
      modelAskBody.textContent = (first && first.note) || "There is no download for this model.";
      return;
    }
    const known = models.length === still.length && models.every((model) => model.present || model.bytes > 0);
    const bytes = known ? models.reduce((sum, model) => sum + (model.present ? 0 : model.bytes), 0) : 0;
    const tool = toolLead(models);
    const size = bytes
      ? `${formatBytes(bytes)} from Hugging Face. `
      : models.some((model) => !model.present)
        ? "They come from Hugging Face. "
        : "";
    modelAskBody.textContent = `${tool}${nameList(still.map(askName))}. ${size}They stay on this PC.`;
    return;
  }
  const model = one || (items.length === 1 ? findModel(items[0].role, items[0].id) : null);
  if (model && model.needs_tool && !model.present) {
    if (model.engine === "supertonic" || model.engine === "espeak") {
      modelAskBody.textContent = "It is downloaded once and stays on this PC.";
      return;
    }
    modelAskBody.textContent = model.role === "music"
      ? "The music program is installed first, then the weights. Both stay on this PC."
      : "The voice tool is installed first, then the weights. Both stay on this PC.";
    return;
  }
  if (model && model.needs_tool) {
    modelAskBody.textContent = model.role === "music"
      ? "The music program is installed so this model can play. It stays on this PC."
      : "The voice tool is installed so this voice can speak. It stays on this PC.";
    return;
  }
  if (!model || model.present) {
    modelAskBody.textContent = items.length > 1 ? "They are on this PC." : "It is on this PC.";
    modelAskYes.hidden = true;
    modelAskNo.textContent = "Close";
    return;
  }
  if (!model.downloadable) {
    modelAskBody.textContent = model.note || "There is no download for this model.";
    return;
  }
  const where = still[0] && still[0].device;
  const fit = where && where.fits
    ? ` The next scene can run it on ${where.label}.`
    : where && where.reason
      ? ` ${where.reason}`
      : "";
  modelAskBody.textContent = `${model.quant ? model.quant + " · " : ""}${model.size} from Hugging Face. It stays on this PC.${fit}`;
}

function openAsk(role, model, device) {
  const job = fetchJob(role, model.id);
  if (job && (job.state === "waiting" || job.state === "active")) return;
  pendingDownload = {
    play: false,
    items: [{ role, id: model.id, name: model.name, bytes: model.bytes || 0, device }],
  };
  revealAsk();
  paintAsk();
}

function openMissing(picks) {
  pendingDownload = {
    play: true,
    items: picks.map((pick) => ({
      role: pick.role.id,
      id: pick.model.id,
      name: modelParts(pick.model).name,
      bytes: pick.model.bytes || 0,
      device: pick.device,
    })),
  };
  revealAsk();
  paintAsk();
}

function showDownloads() {
  if (!modelDock.classList.contains("open")) {
    modelDock.classList.add("open");
    beginMemoryWatch();
  }
  paintModelMenu();
}

function blockedPlay() {
  if (state.playable || state.busy || state.screen !== "title") return false;
  const fetching = state.downloading || (modelState && modelState.fetch && modelState.fetch.downloading);
  const missing = missingPicks();
  if (!fetching && !missing.length) return false;
  showDownloads();
  if (fetching) return true;
  openMissing(missing);
  return true;
}

function beginWorlds() {
  let running = false;
  return () => {
    if (running || state.worldsStarted || state.screen !== "title") return;
    if (!modelDraft || !modelDraft.text) return;
    const pick = draftPick("text");
    if (!pick || !pick.model.present || pick.model.needs_tool) return;
    const job = fetchJob("text", pick.model.id);
    if (job && (job.state === "waiting" || job.state === "active")) return;
    running = true;
    startWorlds(pick).catch(() => {
      running = false;
    });
  };
}

async function startWorlds(pick) {
  const base = modelBaseline && modelBaseline.text;
  const same = base && base.id === pick.model.id && base.device === pick.device.id;
  if (!(same && modelState.text_running)) {
    const seen = modelState;
    const body = await getJson("/api/runtime", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role: "text", model: pick.model.id, device: pick.device.id }),
    });
    if (modelState === seen) modelState = body;
    else if (modelState) modelState.text_running = Boolean(body.text_running);
    if (modelBaseline && modelDraft && modelDraft.text) {
      modelBaseline.text = {
        id: modelDraft.text.id,
        device: modelDraft.text.device,
        hold: modelDraft.text.hold,
      };
    }
    paintModelTips();
    if (modelDock.classList.contains("open")) paintModelMenu();
  }
  if (state.screen !== "title" || state.worldsStarted) return;
  state.worldsStarted = true;
  lede.textContent = "Choose a world";
  reroll.hidden = false;
  loadThemes().catch(() => setThemeStatus("Type a world of your own."));
}

async function watchDownload() {
  if (watchingDownload) return;
  watchingDownload = true;
  const imagine = beginWorlds();
  try {
    imagine();
    while (modelState && modelState.fetch && modelState.fetch.downloading) {
      await sleep(700);
      modelState = await getJson("/api/runtime");
      paintModelTips();
      if (modelDock.classList.contains("open")) paintModelMenu();
      if (!modelAsk.hidden) paintAsk();
      imagine();
    }
    modelState = await getJson("/api/runtime");
    paintModelTips();
    if (modelDock.classList.contains("open")) paintModelMenu();
    const pending = pendingDownload;
    if (pending) await keepFinishedDownloads(pending);
    if (pending && pending.play && !pendingStill().length) {
      closeAsk();
      await applyChoice(modelConfirm);
      return;
    }
    const item = pending && !pending.play && askItems().length === 1 ? askItems()[0] : null;
    const model = item && findModel(item.role, item.id);
    const freshDevice = model && item.device && model.devices.find((slot) => slot.id === item.device.id);
    if (model && model.present && !model.needs_tool && freshDevice && freshDevice.ok) {
      await chooseReady(item.role, item.id, freshDevice.id);
      closeAsk();
      return;
    }
    if (!modelAsk.hidden) paintAsk();
    else pendingDownload = null;
  } catch (error) {
    modelNote.textContent = error.message;
  } finally {
    watchingDownload = false;
  }
}

async function keepFinishedDownloads(pending) {
  for (const item of pending.items || []) {
    const model = findModel(item.role, item.id);
    const deviceId = item.device && item.device.id;
    const device = model && deviceId && model.devices.find((slot) => slot.id === deviceId);
    if (!model || !model.present || model.needs_tool || !device || !device.ok) continue;
    const saved = modelBaseline && modelBaseline[item.role];
    if (saved && saved.id === item.id && saved.device === deviceId) continue;
    await chooseReady(item.role, item.id, deviceId);
  }
}

async function chooseReady(role, id, device) {
  modelState = await getJson("/api/runtime", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role, model: id, device }),
  });
  if (modelDraft && modelDraft[role]) {
    const hold = modelDraft[role].hold;
    modelDraft[role] = { id, device, hold };
    if (modelBaseline) modelBaseline[role] = { id, device, hold };
  }
  modelNote.textContent = modelState.text_queued
    ? "The story model changes when this request finishes."
    : "The next scene uses this choice.";
  paintModelTips();
  paintModelMenu();
  paintTitleGate();
}

async function removeModel(role, model, button) {
  if (button.dataset.armed !== "1") {
    for (const other of modelList.querySelectorAll(".model-remove")) {
      other.dataset.armed = "";
      other.title = "Delete";
      other.setAttribute("aria-label", "Delete");
    }
    button.dataset.armed = "1";
    button.title = "Delete?";
    button.setAttribute("aria-label", "Delete?");
    return;
  }
  try {
    modelState = await getJson("/api/runtime/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role: role.id, model: model.id }),
    });
    const saved = (modelState.roles.find((item) => item.id === role.id) || {}).selected || {};
    for (const choice of [modelDraft, modelBaseline]) {
      if (!choice || !choice[role.id] || choice[role.id].id !== model.id) continue;
      choice[role.id] = {
        id: saved.id || "",
        device: saved.device || "",
        hold: choice[role.id].hold,
      };
    }
    modelNote.textContent = "Removed from this PC.";
    paintModelTips();
    paintModelMenu();
    paintTitleGate();
    refreshHealth().catch(() => {});
  } catch (error) {
    button.dataset.armed = "";
    button.title = "Delete";
    button.setAttribute("aria-label", "Delete");
    modelNote.textContent = error.message;
  }
}

function chooseModel(role, model, device) {
  const fresh = findModel(role, model.id) || model;
  const freshDevice = device && (fresh.devices || []).find((item) => item.id === device.id);
  if (!freshDevice) return;
  modelDraft[role] = {
    id: fresh.id,
    device: freshDevice.id,
    hold: modelDraft[role] ? modelDraft[role].hold : role === "image",
  };
  modelTouched = true;
  paintModelTips();
  paintModelMenu();
  paintTitleGate();
  if (!fresh.present || fresh.needs_tool) return;
  if ((freshDevice.supported === false || !freshDevice.ok) && freshDevice.reason) modelNote.textContent = freshDevice.reason;
}

function releaseModelClip() {
  modelMenuClip.style.height = "";
  modelMenuClip.style.overflow = "";
  modelMenuClip.style.transition = "";
}

function closeModelMenu() {
  endMemoryWatch();
  hideCostTip();
  modelMenuClip._viewToken = (modelMenuClip._viewToken || 0) + 1;
  modelPanesRevealed = false;
  releaseModelClip();
  modelDock.classList.remove("open");
  paintModelTips();
}

function setModelView(next) {
  const animate = modelView !== next && !reduceMotion.matches && modelDock.classList.contains("open");
  if (!animate) {
    modelView = next;
    releaseModelClip();
    paintModelMenu();
    return;
  }
  const token = (modelMenuClip._viewToken = (modelMenuClip._viewToken || 0) + 1);
  const from = modelMenuClip.offsetHeight;
  modelMenuClip.style.overflow = "hidden";
  modelMenuClip.style.height = `${from}px`;
  modelPanesRevealed = true;
  modelSimple.hidden = false;
  modelAdvanced.hidden = false;
  void modelMenuClip.offsetHeight;
  modelView = next;
  paintModelMenu();
  modelMenuClip.style.height = "auto";
  const to = modelMenuClip.offsetHeight;
  modelMenuClip.style.height = `${from}px`;
  void modelMenuClip.offsetHeight;
  modelMenuClip.style.transition = "height var(--motion) ease";
  modelMenuClip.style.height = `${to}px`;
  const finish = () => {
    if (modelMenuClip._viewToken !== token) return;
    modelMenuClip.removeEventListener("transitionend", onEnd);
    modelPanesRevealed = false;
    releaseModelClip();
    modelSimple.hidden = modelView !== "simple";
    modelAdvanced.hidden = modelView !== "advanced";
  };
  const onEnd = (event) => {
    if (event.target === modelMenuClip && event.propertyName === "height") finish();
  };
  modelMenuClip.addEventListener("transitionend", onEnd);
  setTimeout(finish, motionMs() + 80);
}

function setApplying(button, on) {
  modelApplying = on;
  const menu = document.querySelector("#model-menu");
  menu.classList.toggle("is-applying", on);
  button.classList.toggle("is-busy", on);
  if (on) {
    button.dataset.label = button.textContent;
    const spin = document.createElement("span");
    spin.className = "bar-spinner";
    button.replaceChildren(spin);
    return;
  }
  button.textContent = button.dataset.label || button.textContent;
}

async function applyChoice(button) {
  if (modelApplying) return;
  try {
    modelState = await getJson("/api/runtime");
    paintModelMenu();
  } catch {
    /* The menu already on screen is the offer. */
  }
  if (fitProblem()) return;
  const missing = missingPicks();
  if (missing.length) {
    openMissing(missing);
    return;
  }
  const pending = !sameChoice(modelDraft, modelBaseline);
  if (!pending && modelState.text_running) {
    modelTouched = false;
    closeModelMenu();
    paintTitleGate();
    return;
  }
  setApplying(button, true);
  let failed = "";
  try {
    if (pending) {
      const ok = await commitDraft();
      if (!ok) {
        failed = modelNote.textContent || "That model could not be kept.";
        return;
      }
    }
    if (!modelState.text_running && !modelState.text_queued) {
      modelState = await getJson("/api/runtime/warm", { method: "POST" });
    }
    modelTouched = false;
    modelBaseline = copyChoice(modelState);
    modelDraft = copyChoice(modelState);
    closeModelMenu();
    paintTitleGate();
  } catch (error) {
    failed = error.message;
  } finally {
    setApplying(button, false);
    paintModelMenu();
    if (failed) {
      const note = modelView === "advanced" ? modelNote : modelSimpleNote;
      note.textContent = failed;
    }
  }
}

let menuGeneration = 0;

function showKnownMenu() {
  if (!modelState) return;
  modelBaseline = copyChoice(modelState);
  modelDraft = copyChoice(modelState);
  fillFromSetup();
  paintModelTips();
  paintModelMenu();
}

async function toggleModelMenu() {
  if (modelApplying) return;
  if (modelDock.classList.contains("open")) {
    menuGeneration += 1;
    closeModelMenu();
    paintTitleGate();
    return;
  }
  const generation = ++menuGeneration;
  modelView = "simple";
  if (modelTouched && modelDraft) {
    paintModelTips();
    paintModelMenu();
  } else {
    showKnownMenu();
  }
  modelDock.classList.add("open");
  beginMemoryWatch();
  try {
    const body = await getJson("/api/runtime");
    if (generation !== menuGeneration || !modelDock.classList.contains("open")) return;
    modelState = body;
    if (!modelTouched) showKnownMenu();
    else {
      paintModelTips();
      paintModelMenu();
    }
  } catch (error) {
    if (generation === menuGeneration) modelNote.textContent = error.message;
  }
}

for (const button of Object.values(modelButtons)) {
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    toggleModelMenu();
  });
}

function enterAdvanced(roleId) {
  modelSnap = {
    draft: JSON.parse(JSON.stringify(modelDraft)),
    touched: modelTouched,
  };
  const known = modelState && modelState.roles.some((role) => role.id === roleId);
  modelOpenRole = known ? roleId : "text";
  setModelView("advanced");
}

function cancelAdvanced() {
  if (modelSnap) {
    modelDraft = modelSnap.draft;
    modelTouched = modelSnap.touched;
  }
  paintModelTips();
  setModelView("simple");
}

document.addEventListener("click", (event) => {
  if (modelApplying) return;
  if (!modelAsk.hidden || modelAsk.contains(event.target)) return;
  if (!modelDock.classList.contains("open") || modelDock.contains(event.target)) return;
  if (modelView === "advanced") {
    cancelAdvanced();
    return;
  }
  closeModelMenu();
  paintTitleGate();
});

modelConfirm.addEventListener("click", (event) => {
  event.stopPropagation();
  applyChoice(modelConfirm);
});

modelCancel.addEventListener("click", (event) => {
  event.stopPropagation();
  cancelAdvanced();
});

modelUse.addEventListener("click", (event) => {
  event.stopPropagation();
  if (missingPicks().length) {
    setModelView("simple");
    return;
  }
  applyChoice(modelUse);
});

modelAsk.addEventListener("click", (event) => {
  event.stopPropagation();
  if (event.target === modelAsk) dismissAsk();
});

modelAskNo.addEventListener("click", dismissAsk);

modelAskYes.addEventListener("click", async () => {
  if (!pendingDownload) return;
  modelAskYes.disabled = true;
  try {
    modelState = await getJson("/api/runtime/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        models: pendingDownload.items.map((item) => ({
          role: item.role,
          model: item.id,
          device: (item.device && item.device.id) || "",
        })),
      }),
    });
    hideAsk();
    paintModelMenu();
    watchDownload().catch(() => {});
  } catch (error) {
    try {
      modelState = await getJson("/api/runtime");
      paintModelMenu();
    } catch {
      /* The error below is what the dialog shows. */
    }
    if (pendingDownload && pendingDownload.play && !pendingStill().length) {
      closeAsk();
      applyChoice(modelConfirm);
      return;
    }
    paintAsk();
    if (!modelAskYes.hidden) modelAskBody.textContent = error.message;
  } finally {
    modelAskYes.disabled = false;
  }
});

boot().catch(() => {});
