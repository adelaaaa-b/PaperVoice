let playing = null;
export function stopAudio() {
  playing?.pause();
}
export function bindExclusive(audio) {
  audio.addEventListener("play", () => {
    if (playing && playing !== audio) playing.pause();
    playing = audio;
  });
  return audio;
}
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
export class Player {
  constructor(root, { compact = false } = {}) {
    this.root = root;
    root.classList.toggle("compact", compact);
    this.audio = bindExclusive(new Audio());
    this.audio.preload = "metadata";
    this.sources = {};
    this.mode = null;
    this.epoch = 0;
    this.peaks = [];
    this.root.replaceChildren();
    const box = el("div", null, "player");
    this.ab = el("div", null, "ab");
    this.ab.setAttribute("role", "group");
    this.ab.setAttribute("aria-label", "Compare audio");
    this.modeButtons = {};
    for (const [mode, title] of [
      ["original", "Original"],
      ["anonymous", "Anonymized"],
    ]) {
      const button = el("button", title);
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => this.changeMode(mode);
      this.ab.append(button);
      this.modeButtons[mode] = button;
    }
    this.wave = el("div", null, "wave");
    this.canvas = el("canvas");
    this.canvas.setAttribute("aria-hidden", "true");
    this.seek = el("input", null, "seek");
    Object.assign(this.seek, {
      type: "range",
      min: "0",
      max: "1",
      step: ".01",
      value: "0",
    });
    this.seek.setAttribute("aria-label", "Playback position in seconds");
    this.seek.oninput = () => {
      if (Number.isFinite(this.audio.duration))
        this.audio.currentTime = Math.min(
          Number(this.seek.value),
          this.audio.duration,
        );
      this.update();
    };
    this.wave.append(this.canvas, this.seek);
    const controls = el("div", null, "play-controls");
    this.button = el("button", "▷ Play", "secondary");
    this.button.onclick = async () => {
      if (!this.audio.paused) {
        this.audio.pause();
        return;
      }
      stopAudio();
      if (this.audio.ended) this.audio.currentTime = 0;
      this.button.textContent = "Loading…";
      try {
        await this.audio.play();
      } catch {
        this.fail();
      }
    };
    this.time = el("span", "--:-- / --:--", "player-time");
    const volume = el("label", "Volume", "volume"),
      slider = el("input");
    Object.assign(slider, { type: "range", min: 0, max: 100, value: 100 });
    slider.setAttribute("aria-label", "Volume");
    slider.oninput = () => (this.audio.volume = Number(slider.value) / 100);
    volume.append(slider);
    controls.append(this.button, this.time, volume);
    this.feedback = el("p", "", "error");
    this.feedback.hidden = true;
    this.retry = el("button", "Try again", "text");
    this.retry.hidden = true;
    this.retry.onclick = () => this.load(this.audio.currentTime, false);
    box.append(this.ab, this.wave, controls, this.feedback, this.retry);
    root.append(box);
    for (const event of [
      "playing",
      "pause",
      "ended",
      "timeupdate",
      "loadedmetadata",
      "durationchange",
    ])
      this.audio.addEventListener(event, () => this.update());
    this.audio.addEventListener("error", () => this.fail());
    this.audio.addEventListener("waiting", () => {
      this.button.textContent = "Loading…";
    });
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this.canvas);
  }
  static peaks(buffer) {
    const x = buffer.getChannelData(0),
      result = [];
    for (let i = 0; i < 160; i++) {
      const start = Math.floor((i * x.length) / 160),
        end = Math.floor(((i + 1) * x.length) / 160);
      let lo = 0,
        hi = 0;
      for (let k = start; k < end; k++) {
        lo = Math.min(lo, x[k]);
        hi = Math.max(hi, x[k]);
      }
      result.push([lo, hi]);
    }
    return result;
  }
  setSources(sources, mode, time = 0, resume = false) {
    this.sources = sources;
    this.mode = mode;
    this.ab.hidden = !sources.original || !sources.anonymous;
    this.load(time, resume);
  }
  changeMode(mode) {
    if (mode === this.mode || !this.sources[mode]) return;
    const time = this.audio.currentTime,
      resume = !this.audio.paused && !this.audio.ended;
    this.mode = mode;
    this.load(time, resume);
  }
  async load(time = 0, resume = false) {
    const epoch = ++this.epoch,
      source = this.sources[this.mode];
    if (!source) return;
    this.audio.pause();
    this.feedback.hidden = true;
    this.retry.hidden = true;
    this.button.disabled = true;
    this.peaks = source.peaks || [];
    this.draw();
    for (const [key, button] of Object.entries(this.modeButtons))
      button.setAttribute("aria-pressed", String(key === this.mode));
    if (this.onMetadata)
      this.audio.removeEventListener("loadedmetadata", this.onMetadata);
    this.onMetadata = async () => {
      if (epoch !== this.epoch) return;
      this.audio.currentTime = Math.max(
        0,
        Math.min(
          time,
          Number.isFinite(this.audio.duration) ? this.audio.duration : 0,
        ),
      );
      this.button.disabled = false;
      this.update();
      if (resume) {
        try {
          await this.audio.play();
        } catch {
          if (epoch === this.epoch) this.fail();
        }
      }
    };
    this.audio.addEventListener("loadedmetadata", this.onMetadata, {
      once: true,
    });
    this.audio.src = source.url;
    this.audio.load();
    if (!source.peaks) {
      let context;
      try {
        const r = await fetch(source.url);
        if (!r.ok) throw new Error();
        context = new AudioContext();
        const buffer = await context.decodeAudioData(await r.arrayBuffer());
        if (epoch !== this.epoch) return;
        source.peaks = Player.peaks(buffer);
        this.peaks = source.peaks;
        this.draw();
      } catch {
        if (epoch === this.epoch && !this.audio.error) {
          this.feedback.textContent =
            "Waveform unavailable. Playback may still be supported by your browser.";
          this.feedback.hidden = false;
        }
      } finally {
        await context?.close();
      }
    }
  }
  update() {
    const a = this.audio,
      format = (s) =>
        Number.isFinite(s)
          ? Math.floor(s / 60) +
            ":" +
            String(Math.floor(s % 60)).padStart(2, "0")
          : "--:--";
    this.button.textContent = !a.paused && !a.ended ? "Ⅱ Pause" : "▷ Play";
    this.button.setAttribute(
      "aria-label",
      !a.paused && !a.ended ? "Pause recording" : "Play recording",
    );
    this.time.textContent = format(a.currentTime) + " / " + format(a.duration);
    this.seek.max = Number.isFinite(a.duration) ? a.duration : 1;
    this.seek.value = a.currentTime || 0;
    this.seek.disabled = !Number.isFinite(a.duration);
    this.draw();
  }
  fail() {
    this.audio.pause();
    this.button.disabled = false;
    this.button.textContent = "▷ Play";
    this.feedback.textContent = "We couldn’t play this recording. Try again.";
    this.feedback.hidden = false;
    this.retry.hidden = false;
  }
  draw() {
    const width = this.canvas.clientWidth,
      height = this.canvas.clientHeight;
    if (!width || !height) return;
    const scale = devicePixelRatio || 1;
    this.canvas.width = width * scale;
    this.canvas.height = height * scale;
    const ctx = this.canvas.getContext("2d");
    ctx.scale(scale, scale);
    const max = Math.max(0.001, ...this.peaks.flat().map(Math.abs));
    const progress = this.audio.duration
      ? this.audio.currentTime / this.audio.duration
      : 0;
    for (let i = 0; i < this.peaks.length; i++) {
      const amplitude = Math.max(...this.peaks[i].map(Math.abs)) / max;
      const bar = Math.max(2, amplitude * (height - 8)),
        x = ((i + 0.5) * width) / this.peaks.length;
      ctx.fillStyle = i / this.peaks.length < progress ? "#1b1b1b" : "#d4d1c8";
      ctx.fillRect(
        x,
        (height - bar) / 2,
        Math.max(1, Math.min(3, (width / this.peaks.length) * 0.5)),
        bar,
      );
    }
  }
  clear() {
    ++this.epoch;
    this.audio.pause();
    this.audio.removeAttribute("src");
    this.audio.load();
    this.sources = {};
    this.mode = null;
    this.peaks = [];
    this.draw();
  }
}
