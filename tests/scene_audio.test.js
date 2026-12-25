const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const { setImmediate: flush } = require("node:timers/promises");
const vm = require("node:vm");

const script = new vm.Script(readFileSync(path.join(__dirname, "../neuralcomic/static/scene-audio.js"), "utf8"));

function player() {
  const requests = [];
  const contexts = [];
  const voice = {
    paused: true,
    hasAttribute() { return Boolean(this.src); },
    getAttribute() { return this.src; },
    removeAttribute() { delete this.src; },
    pause() { this.paused = true; },
    load() {},
    async play() { this.paused = false; },
  };
  class AudioContext {
    constructor() {
      contexts.push(this);
      this.currentTime = 0;
      this.gains = [];
      this.sources = [];
    }
    async close() { this.state = "closed"; }
    async decodeAudioData(buffer) { return buffer; }
    createGain() {
      const gain = {
        cancelScheduledValues() {},
        setValueAtTime(value) { this.value = value; },
        linearRampToValueAtTime(value, end) { this.value = value; this.end = end; },
      };
      this.gains.push(gain);
      return { gain, connect() {}, disconnect() {} };
    }
    createBufferSource() {
      const source = {
        connect() {},
        disconnect() { this.disconnected = true; },
        start(time, offset) { this.offset = offset; },
        stop(time) { this.stopTime = time; },
      };
      this.sources.push(source);
      return source;
    }
  }
  const page = {
    AbortController,
    window: { AudioContext },
    async fetch(src, { signal }) {
      requests.push({ src, signal });
      return { ok: true, arrayBuffer: () => ({ src, duration: 16 }) };
    },
  };
  script.runInNewContext(page);
  return { audio: page.createSceneAudio(voice), voice, requests, contexts, page };
}

test("menu gestures and a cancelled download never open a music device", async () => {
  const { audio, page, contexts } = player();
  audio.resume();
  let complete;
  page.fetch = async () => ({
    ok: true,
    arrayBuffer: () => new Promise((resolve) => { complete = resolve; }),
  });
  const loading = audio.setMusic("first");
  await flush();
  audio.stop();
  complete({ duration: 16 });
  await loading;
  assert.equal(contexts.length, 0);
});

test("an obsolete decode cannot take over or clear a newer request", async () => {
  const { audio, contexts, requests, page } = player();
  const decodes = [];
  page.window.AudioContext.prototype.decodeAudioData = () => new Promise((resolve) => decodes.push(resolve));
  const first = audio.setMusic("first");
  await flush();
  const next = audio.setMusic("next");
  await flush();
  assert.equal(requests[0].signal.aborted, true);
  decodes[0]({ duration: 16 });
  await first;
  assert.equal(contexts[0].sources.length, 0);
  await audio.setMusic("next");
  assert.equal(requests.length, 2);
  audio.stop();
  decodes[1]({ duration: 16 });
  await next;
  assert.equal(contexts[0].sources.length, 0);
  assert.equal(contexts[0].state, "closed");
});

test("hold, lean and break use the audio clock, without retaining old loops", async () => {
  const { audio, contexts, requests } = player();
  await audio.setMusic("a", "break", 120);
  const ctx = contexts[0];
  assert.equal(ctx.gains[0].end, 2);
  assert.equal(ctx.sources[0].loop, true);
  await audio.setMusic("a", "break", 120);
  await audio.setMusic("b", "hold", 120);
  assert.equal(requests.length, 1);
  ctx.currentTime = 19.5;
  await audio.setMusic("b", "lean", 120);
  assert.equal(ctx.sources[1].offset, 3.5);
  assert.equal(ctx.sources[0].stopTime, 23.5);
  ctx.currentTime = 24;
  ctx.sources[0].onended();
  assert.equal(ctx.sources[0].disconnected, true);
  await audio.setMusic("a", "break", 120);
  assert.equal(ctx.sources[1].stopTime, 26);
  assert.deepEqual(requests.map(({ src }) => src), ["a", "b", "a"]);
});

test("late play rejection cannot unduck a replay; teardown releases queued clips", async () => {
  const { audio, contexts, voice } = player();
  let rejectPlay;
  const play = voice.play;
  voice.play = () => new Promise((_, reject) => { rejectPlay = reject; });
  audio.narrate(["one", "two"]);
  await audio.setMusic("music");
  const master = contexts[0].gains[0];
  assert.equal(master.value, 0.1);
  voice.play = play;
  audio.narrate(["one", "two"], true);
  rejectPlay(new Error("interrupted"));
  await flush();
  assert.equal(master.value, 0.1);
  voice.onended();
  assert.equal(voice.src, "two");
  voice.onended();
  assert.equal(master.value, 0.32);
  assert.equal(master.end, 0.42);
  audio.narrate(["one", "two"], true);
  const advance = voice.onended;
  audio.stop();
  advance();
  assert.equal(voice.paused, true);
  assert.equal(voice.src, undefined);
  assert.equal(voice.onended, null);
  assert.equal(voice.onerror, null);
});
