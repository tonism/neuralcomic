const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { setImmediate: flush } = require("node:timers/promises");
const vm = require("node:vm");

const script = new vm.Script(readFileSync(path.join(__dirname, "../neuralcomic/static/app.js"), "utf8"));

function element(selector) {
  const classes = new Set();
  return {
    id: selector.slice(1), dataset: {}, style: {},
    classList: {
      add: (...names) => names.forEach((name) => classes.add(name)),
      remove: (...names) => names.forEach((name) => classes.delete(name)),
      contains: (name) => classes.has(name),
      toggle: (name, on) => on ? classes.add(name) : classes.delete(name),
    },
    addEventListener() {}, setAttribute() {}, replaceChildren() {}, querySelector: element,
  };
}

function scenePage(polls) {
  const timers = new Set();
  const calls = { paints: 0, narration: 0, memory: 0 };
  const audio = {
    stop() {}, stopNarration() {},
    narrate() { calls.narration += 1; },
  };
  const page = {
    document: { body: element("body"), querySelector: element, addEventListener() {} },
    addEventListener() {}, matchMedia: () => ({ matches: true }),
    requestAnimationFrame() {}, // Do not start setup or access a real server.
    setInterval(fn) { timers.add(fn); return fn; },
    clearInterval(fn) { timers.delete(fn); },
    setTimeout() {},
    createSceneAudio: () => audio,
    fetch: async () => ({}),
  };
  page.window = page;
  script.runInNewContext(page);
  const state = vm.runInContext("state", page);
  page.paint = () => { calls.paints += 1; };
  page.sleep = page.refreshHealth = page.refreshContinues = page.loadThemes = async () => {};
  page.getJson = async (url) => {
    if (url === "/api/jobs/job") return { visible: true, done: polls.shift(), session_id: "s" };
    if (url === "/api/sessions/s") {
      return { id: "s", complete: !polls.length, scenes: [{ panels: [{ audio: "voice/one.wav" }] }] };
    }
    if (url === "/api/remember") calls.memory += 1;
    return {};
  };
  return { page, state, calls, timers };
}

test("instant and progressive scenes narrate once and start one memory watcher", async () => {
  for (const polls of [[true], [false, false, true]]) {
    const paints = polls.length;
    const { page, calls, timers } = scenePage(polls);
    await page.poll("job", true);
    assert.deepEqual(calls, { paints, narration: 1, memory: 1 });
    assert.equal(timers.size, 0);
  }
});

test("New theme during the scene swap cancels the reveal and all stage meters", async () => {
  const { page, state, calls, timers } = scenePage([true]);
  vm.runInContext("reduceMotion.matches = false", page);
  page.showScreen("stage");
  let reveal;
  page.sleep = () => new Promise((resolve) => { reveal = resolve; });
  const pending = page.poll("job", false);
  await flush();
  state.musicHold = { tracks: { music: {} } };
  page.paintCatchup(null);
  assert.equal(timers.size, 2);
  await page.showTitle();
  reveal();
  await pending;
  assert.equal(state.screen, "title");
  assert.equal(page.document.title, "Neural Comic");
  assert.equal(state.session, null);
  assert.equal(state.musicHold, null);
  assert.equal(timers.size, 0);
  assert.deepEqual(calls, { paints: 0, narration: 0, memory: 0 });
});
