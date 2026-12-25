// One player for the lifetime of the page. The scene controller supplies URLs,
// never session objects, so a looping track cannot keep a whole story alive.
function createSceneAudio(voice) {
  const OPEN = 0.32;
  const DUCK = 0.1;
  const DUCK_SECONDS = 0.42;
  let context = null;
  let master = null;
  let current = null;
  let pending = null;
  let level = OPEN;

  function resume() {
    if (context && context.state === "suspended") context.resume().catch(() => {});
  }

  function musicContext() {
    if (!context) {
      const Audio = window.AudioContext || window.webkitAudioContext;
      context = new Audio();
      master = context.createGain();
      master.gain.value = 0;
      master.connect(context.destination);
    }
    resume();
    return context;
  }

  // Use the device clock, including when the WebView stops painting frames.
  // Short linear segments preserve the eased rise and can be interrupted by
  // narration without leaving an overlapping AudioParam curve scheduled.
  function rampMaster(seconds) {
    const now = context.currentTime;
    const gain = master.gain;
    const from = gain.value;
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(from, now);
    for (let step = 1; step <= 16; step += 1) {
      const t = step / 16;
      const eased = t * t * (3 - 2 * t);
      gain.linearRampToValueAtTime(from + (level - from) * eased, now + seconds * t);
    }
  }

  function duck(on) {
    const target = on ? DUCK : OPEN;
    if (level === target) return;
    level = target;
    if (current) rampMaster(DUCK_SECONDS);
  }

  function alignedOffset(now, duration, bar) {
    if (!current) return 0;
    const position = (now - current.origin) % current.source.buffer.duration;
    if (position < duration) return position;
    const phase = position % bar;
    return phase < duration ? phase : 0;
  }

  function startLoop(src, buffer, mode, bpm) {
    if (!buffer.duration) return;
    const bar = 240 / (bpm >= 60 && bpm <= 160 ? bpm : 90);
    const now = context.currentTime;
    const offset = alignedOffset(now, buffer.duration, bar);
    const source = context.createBufferSource();
    const volume = context.createGain();
    source.buffer = buffer;
    source.loop = true;
    source.connect(volume);
    volume.connect(master);
    source.onended = () => {
      source.disconnect();
      volume.disconnect();
    };
    volume.gain.setValueAtTime(current ? 0 : 1, now);
    source.start(now, offset);
    if (current) {
      // A lean shares two bars with the previous loop, a break just one.
      const end = now + bar * (mode === "lean" ? 2 : 1);
      volume.gain.linearRampToValueAtTime(1, end);
      const outgoing = current.volume.gain;
      const from = outgoing.value;
      outgoing.cancelScheduledValues(now);
      outgoing.setValueAtTime(from, now);
      outgoing.linearRampToValueAtTime(0, end);
      current.source.stop(end);
    } else {
      rampMaster(bar);
    }
    current = { src, source, volume, origin: now - offset };
  }

  function cancelLoad() {
    if (pending) pending.controller.abort();
    pending = null;
  }

  async function setMusic(src, mode, bpm) {
    if (!src || (pending && pending.src === src)) return;
    cancelLoad();
    if (current && (mode === "hold" || src === current.src)) return;
    const controller = new AbortController();
    const { signal } = controller;
    pending = { src, controller };
    try {
      const response = await fetch(src, { signal });
      if (!response.ok || signal.aborted) return;
      const bytes = await response.arrayBuffer();
      if (signal.aborted) return;
      // Decoding cannot be aborted. Neither a late response nor a late decode
      // may restart music after a new scene or a return to the title.
      const buffer = await musicContext().decodeAudioData(bytes);
      if (!signal.aborted) startLoop(src, buffer, mode, bpm);
    } catch {
      // Music is optional. Leave the current loop playing and allow a retry.
    } finally {
      if (!signal.aborted) pending = null;
    }
  }

  function narrate(clips, replay = false) {
    if (!clips.length) return;
    if (!replay && !voice.paused && !voice.ended && clips.includes(voice.getAttribute("src"))) return;
    let index = 0;
    const finish = () => {
      // Replacing src can reject a previous play() after replay has started.
      if (voice.onended !== playNext) return;
      voice.onended = null;
      voice.onerror = null;
      duck(false);
    };
    const playNext = () => {
      if (voice.onended !== playNext) return;
      if (index === clips.length) return finish();
      voice.src = clips[index++];
      voice.play().catch(finish);
    };
    voice.onended = playNext;
    voice.onerror = finish;
    duck(true);
    playNext();
  }

  function stopNarration() {
    voice.onended = null;
    voice.onerror = null;
    if (voice.hasAttribute("src")) {
      voice.pause();
      voice.removeAttribute("src");
      voice.load();
    }
    duck(false);
  }

  function stop() {
    cancelLoad();
    // Closing the graph stops both the live loop and any fading sources.
    if (context && context.state !== "closed") context.close().catch(() => {});
    current = null;
    master = null;
    context = null;
    stopNarration();
  }

  return { resume, setMusic, narrate, stopNarration, stop };
}
