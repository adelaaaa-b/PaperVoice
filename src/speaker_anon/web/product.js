import { Player, stopAudio, bindExclusive } from "./player.js";
const $ = (s) => document.querySelector(s),
  $$ = (s) => [...document.querySelectorAll(s)];
const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const S = {
  boot: null,
  workspaces: new Map(),
  wid: null,
  file: null,
  local: null,
  meta: null,
  voice: "voice-01",
  take: null,
  phase: null,
  intent: null,
  validation: 0,
  validating: false,
  sampleLoading: false,
  expanded: true,
  unknown: false,
  overlay: null,
  polling: false,
  serverOffset: 0,
};
const storage = {
  target(k) {
    // A second tab must not erase this tab's unresolved submission/deletion.
    return ["intent", "delete-intent", "current"].includes(k)
      ? sessionStorage
      : localStorage;
  },
  get(k) {
    try {
      return JSON.parse(
        this.target(k).getItem("pv4-" + k) ||
          (k === "current" ? localStorage.getItem("pv4-current") : null),
      );
    } catch {
      return null;
    }
  },
  set(k, v) {
    try {
      if (v == null) this.target(k).removeItem("pv4-" + k);
      else this.target(k).setItem("pv4-" + k, JSON.stringify(v));
      if (k === "current")
        localStorage.setItem("pv4-current", JSON.stringify(v));
    } catch {}
  },
};
const preferences = storage.get("preferences") || {};
const previews = new Map();
let inputKey = "",
  resultKey = "",
  overlayOrigin = null,
  overlayScroll = 0,
  returnFocus = null,
  deleteReturnFocus = null,
  deleteTarget = null,
  deletedUnknown = storage.get("delete-intent"),
  takeListKey = "",
  sessionListKey = "";
const inputPlayer = new Player($("#input-player"), { compact: true }),
  resultPlayer = new Player($("#result-player")),
  homePlayer = new Player($("#home-player"));
const messages = {
  FILE_TOO_LARGE: "Choose a recording of 10 MiB (10,485,760 bytes) or smaller.",
  INVALID_AUDIO:
    "We couldn’t read this recording. Choose another WAV or FLAC file.",
  UNSUPPORTED_FORMAT:
    "This file format isn’t supported. Choose a WAV or FLAC file.",
  DURATION_OUT_OF_RANGE: "Choose a recording between 3 and 20 seconds.",
  SERVER_UNAVAILABLE:
    "Processing is temporarily unavailable. Check again shortly.",
  SERVER_BUSY: "The server queue is full. Try again shortly.",
  JOB_CONFLICT:
    "Your session already has an active task. Open it from Recent recordings.",
  WORKSPACE_EXPIRED: "This recording has expired. Upload again.",
  WORKSPACE_DELETED: "Your files have been deleted.",
  SESSION_EXPIRED:
    "Your session is no longer available. Reload to start a new session.",
  IDEMPOTENCY_CONFLICT:
    "This request conflicts with an earlier submission. Check the saved task before trying again.",
};
async function api(path, options = {}) {
  const r = await fetch("/api/v2" + path, {
    ...options,
    credentials: "same-origin",
    signal: AbortSignal.timeout(30000),
  });
  let d = await r.json().catch(() => ({}));
  if (!r.ok) {
    const e = new Error(
      messages[d.error?.code] ||
        "The request could not be completed. Please try again.",
    );
    e.code = d.error?.code;
    e.status = r.status;
    e.details = d.error;
    throw e;
  }
  return d;
}
function error(message, target = "#global-error") {
  $(target).textContent = message || "";
  $(target).hidden = !message;
}
function w() {
  return S.workspaces.get(S.wid);
}
function voice(id) {
  return S.boot?.voices.find((v) => v.id === id);
}
function busy() {
  return !!S.phase || !!w()?.active_job;
}
function activeSession() {
  return [...S.workspaces.values()].some((x) => x.active_job);
}
function save() {
  if (S.wid) {
    preferences[S.wid] = { voice: S.voice, take: S.take };
    storage.set("preferences", preferences);
  }
  storage.set("current", { wid: S.wid, voice: S.voice, take: S.take });
  storage.set("intent", S.intent);
}
function merge(data) {
  const old = S.workspaces.get(data.id);
  if (old && data.revision < old.revision) return;
  if (!old || data.revision >= old.revision) S.workspaces.set(data.id, data);
  if (data.id === S.wid && data.active_job) S.voice = data.active_job.voice_id;
  if (data.server_now) S.serverOffset = data.server_now * 1000 - Date.now();
  if (data.id === S.wid && data.lifecycle !== "active") {
    stopAudio();
    resultPlayer.clear();
    inputPlayer.clear();
    resultKey = "";
    inputKey = "";
  }
}
function chooseTake(tid) {
  const t = w()?.takes.find((t) => t.id === tid);
  if (!t) return;
  S.take = tid;
  resultKey = "";
  render();
  save();
}
function portrait(id, size = "desktop") {
  const p = el("span", null, "portrait " + size + "-portrait");
  const n = id?.slice(-2) || "01";
  let base = "/static/assets/";
  if (n !== "03") {
    const name =
      size === "desktop"
        ? n === "01"
          ? "v04-result-imgOriginalVectorPortrait1.svg"
          : "v04-result-imgOriginalVectorPortrait2.svg"
        : size === "small"
          ? n === "01"
            ? "v04-result-imgOriginalVectorPortrait.svg"
            : "small-portrait-02.svg"
          : "portrait-" + n + ".svg";
    const img = el("img");
    img.src = base + name;
    img.alt = "";
    p.append(img);
  } else {
    const box = el("span", null, "portrait-three");
    for (const [i, part] of ["head", "beard", "face", "glasses"].entries()) {
      const img = el("img");
      img.alt = "";
      img.src =
        base +
        (size === "desktop"
          ? "v04-result-imgFrame" + (i || "") + ".svg"
          : size === "small"
            ? "small-portrait-03-" + part + ".svg"
            : "portrait-03-" + part + ".svg");
      box.append(img);
    }
    p.append(box);
  }
  return p;
}
function identity(id, text) {
  const e = el("div", null, "identity");
  e.append(portrait(id, "small"), el("span", text || voice(id)?.name || id));
  return e;
}
function until(workspace) {
  const d = new Date(workspace.expires_at * 1000),
    now = new Date(Date.now() + S.serverOffset);
  return (
    "Available until " +
    d.toLocaleString(undefined, {
      ...(d.toDateString() !== now.toDateString()
        ? { month: "short", day: "numeric" }
        : {}),
      hour: "2-digit",
      minute: "2-digit",
    })
  );
}
function mountVoices() {
  const root = $("#voices");
  root.replaceChildren();
  for (const v of S.boot.voices) {
    const card = el("div", null, "voice-card");
    card.dataset.voice = v.id;
    const label = el("label", null, "voice-choice"),
      radio = el("input");
    radio.type = "radio";
    radio.name = "voice";
    radio.value = v.id;
    radio.setAttribute("aria-label", v.name);
    radio.addEventListener("change", () => {
      S.voice = v.id;
      render();
      save();
    });
    const description = el("span", null, "voice-description");
    description.append(el("span", v.name, "voice-name"));
    const mobileSignature = el("img");
    mobileSignature.src = "/static/assets/voice-signature.svg";
    mobileSignature.alt = "";
    mobileSignature.className = "signature-mobile";
    description.append(mobileSignature);
    label.append(radio, portrait(v.id, "mobile"), description, portrait(v.id));
    const sig = el("img");
    sig.src = "/static/assets/v04-result-imgHandDrawnVoiceSignature.svg";
    sig.alt = "";
    sig.className = "signature-desktop";
    label.append(sig);
    const button = el("button", "▷ Preview", "preview");
    button.setAttribute("aria-label", "Preview " + v.name);
    button.setAttribute("aria-pressed", "false");
    button.disabled = !v.preview_available;
    const feedback = el("p", "", "preview-error");
    feedback.hidden = true;
    const audio = bindExclusive(new Audio(v.preview_url));
    previews.set(v.id, audio);
    const update = (e) => {
      const yes = e.type === "playing";
      button.textContent = yes ? "Ⅱ Pause" : "▷ Preview";
      button.setAttribute("aria-pressed", String(yes));
      button.setAttribute("aria-label", (yes ? "Pause " : "Preview ") + v.name);
    };
    for (const ev of ["playing", "pause", "ended", "error"])
      audio.addEventListener(ev, update);
    audio.addEventListener("error", () => {
      feedback.textContent = "We couldn’t play this preview. Try again.";
      feedback.hidden = false;
    });
    button.addEventListener("click", async () => {
      feedback.hidden = true;
      if (!audio.paused) {
        audio.pause();
        return;
      }
      stopAudio();
      if (audio.ended) audio.currentTime = 0;
      button.textContent = "Loading…";
      try {
        await audio.play();
      } catch {
        update({ type: "error" });
        feedback.textContent = "We couldn’t play this preview. Try again.";
        feedback.hidden = false;
      }
    });
    card.append(
      label,
      button,
      el("span", "Select voice", "choice-status"),
      feedback,
    );
    root.append(card);
  }

}
function render() {
  if (!S.boot) return;
  const current = w(),
    take = current?.takes.find((t) => t.id === S.take) || current?.takes.at(-1);
  if (take) S.take = take.id;
  const locked = busy(),
    deletionPending = !!deletedUnknown && deletedUnknown === S.wid,
    source = S.file ? S.meta : current?.source,
    live = !current || current.lifecycle === "active";
  $("#service-badge").textContent = locked
    ? "● Processing"
    : S.boot.service_state === "ready"
      ? "● Ready"
      : "● Service unavailable";
  for (const c of $$(".voice-card")) {
    const selected = c.dataset.voice === S.voice;
    c.classList.toggle("selected", selected);
    const radio = c.querySelector("input");
    radio.checked = selected;
    radio.disabled =
      locked || deletionPending || !voice(c.dataset.voice)?.enabled;
    c.querySelector(".choice-status").textContent = locked
      ? selected
        ? "✓ In use"
        : "Locked"
      : selected
        ? "✓ Selected"
        : "Select voice";
  }
  for (const q of [
    "#choose-file",
    "#replace-file",
    "#clear-file",
    "#file-input",
  ])
    $(q).disabled = locked || deletionPending;
  $$("[data-sample]").forEach(
    (b) => (b.disabled = !!S.phase || S.sampleLoading || !!current?.active_job),
  );
  $$("[data-record]").forEach(b => b.disabled = locked || deletionPending || S.validating || S.sampleLoading);
  // An expired or deleted workspace still has source metadata. Keep the input
  // controls visible so a returning user can start a new recording.
  $("#dropzone").hidden = !!source && live;
  $("#source-panel").hidden = !source || !live;
  $("#ready-badge").hidden = !source || locked || !live;
  if (source && live) {
    const name = S.file?.name || source.original_filename;
    $("#file-name").textContent = name;
    $("#file-name").title = name;
    $("#file-meta").textContent =
      (source.duration_seconds != null
        ? source.duration_seconds.toFixed(1) + " seconds"
        : "Ready to upload — checked on server") +
      " · " +
      source.detected_format;
    $("#summary-name").textContent = name;
    $("#summary-name").title = name;
    $("#summary-meta").textContent = $("#file-meta").textContent;
    $("#clear-file").textContent = S.file ? "Clear selection" : "Start over";
    const key = S.file ? S.local : current.id;
    if (inputKey !== key) {
      inputKey = key;
      inputPlayer.setSources(
        {
          original: {
            url: S.file ? S.local : source.audio_url,
            peaks: source.waveform_peaks,
          },
        },
        "original",
      );
    }
  } else if (inputKey) {
    inputKey = "";
    inputPlayer.clear();
  }
  $("#recording-summary").hidden = !take || !live;
  $("#studio-page").classList.toggle(
    "collapsed",
    !!take && !S.expanded && !locked && live,
  );
  const matching = current?.takes.find(
    (t) => t.voice_id === S.voice && t.model_version === S.boot.model_version,
  );
  const failed =
    current?.last_job?.status === "failed" ? current.last_job : null;
  $("#generate").textContent =
    S.phase === "uploading"
      ? "Uploading…"
      : S.phase
        ? "Preparing your task…"
        : current?.active_job
          ? current.active_job.status === "queued"
            ? "Waiting for a slot…"
            : "Creating your new voice…"
          : matching
            ? "View existing take"
            : failed && failed.voice_id === S.voice
              ? "Try again with " + voice(S.voice).name
              : take
                ? "Generate with " + voice(S.voice).name
                : "Anonymize audio";
  $("#generate").disabled =
    !live ||
    deletionPending ||
    (!S.file && !current) ||
    locked ||
    S.validating ||
    S.sampleLoading ||
    S.unknown ||
    (!matching && (S.boot.service_state !== "ready" || activeSession()));
  for (const q of ["#input-player", "#result-player"])
    $(q).inert = deletionPending;
  $("#download-take").disabled = deletionPending;
  $("#action-hint").textContent = deletionPending
    ? "Deletion has not been confirmed. Check again before using this recording."
    : S.unknown
      ? "Reconnecting to your task. Check the saved request before submitting again."
      : !live
        ? "Choose a new recording to continue."
        : S.boot.service_state !== "ready"
          ? "Processing is temporarily unavailable."
          : activeSession() && !locked
            ? "Another recording in this session is processing."
            : S.validating
              ? "Checking your recording…"
              : S.sampleLoading
                ? "Loading the sample…"
                : current
                  ? "Use this recording with another voice, or start a new recording."
                  : !S.file
                    ? "Record or choose an audio file to enable this button."
                    : "Ready to use " + voice(S.voice).name + ". Your recording uploads when you continue.";
  $("#check-connection").hidden =
    !deletionPending && !S.unknown && S.boot.service_state === "ready";
  $("#result").hidden = !current && !take && !locked && live;
  $("#progress").hidden = !locked;
  $("#result-ready").hidden = !take || locked || !live;
  $("#take-history").hidden = !current || current.takes.length < 2;
  $("#lifecycle-state").hidden = live;
  $("#lifecycle").hidden = !current || !live;
  if (current && live) $("#expiry").textContent = until(current);
  if (locked) {
    const j = current?.active_job;
    $("#progress-badge").textContent =
      S.phase === "uploading"
        ? "UPLOADING"
        : S.phase
          ? "PREPARING"
          : j?.status === "queued"
            ? "QUEUED"
            : "IN PROGRESS";
    $("#progress-title").textContent =
      S.phase === "uploading"
        ? "Uploading your recording"
        : S.phase
          ? "Preparing your task"
          : j?.status === "queued"
            ? "You’re in the queue"
            : "Creating your new voice";
    $("#progress-identity").textContent =
      (S.file?.name || current?.source.original_filename || "Recording") +
      " → " +
      (voice(S.intent?.voiceId || j?.voice_id || S.voice)?.name || "");
    $("#progress-note").textContent = S.phase
      ? "Keep this tab open until your task has been accepted."
      : "Recording uploaded. You can return in this browser while this task continues.";
  }
  error(
    failed
      ? "We couldn’t create " +
          voice(failed.voice_id)?.name +
          ". " +
          (take
            ? "Your earlier takes are still available."
            : "Your recording is still available. Choose the same voice to retry.")
      : "",
    "#job-error",
  );
  if (take && live) {
    $("#take-identity").replaceChildren(
      ...identity(take.voice_id, "Generated with " + voice(take.voice_id)?.name)
        .childNodes,
    );
    $("#take-duration").textContent =
      take.duration_seconds.toFixed(1) + " seconds · WAV";
    if (resultKey !== take.id) {
      const seconds = resultPlayer.audio.currentTime || 0;
      resultKey = take.id;
      resultPlayer.setSources(
        {
          original: {
            url: current.source.audio_url,
            peaks: current.source.waveform_peaks,
          },
          anonymous: { url: take.audio_url, peaks: take.waveform_peaks },
        },
        "anonymous",
        seconds,
        false,
      );
    }
    $("#take-count").textContent =
      current.takes.length +
      (current.takes.length === 1 ? " version" : " versions");
    const list = $("#take-list"),
      listKey = current.takes.map((t) => t.id).join(",") + ":" + take.id;
    if (listKey !== takeListKey) {
      takeListKey = listKey;
      list.replaceChildren();
      for (const t of current.takes) {
        const b = el(
          "button",
          null,
          "take-chip" + (t.id === take.id ? " selected" : ""),
        );
        b.append(
          portrait(t.voice_id, "small"),
          el("span", voice(t.voice_id)?.name + " · Take " + t.take_number),
        );
        b.setAttribute("aria-pressed", String(t.id === take.id));
        b.onclick = () => {
          if (S.take !== t.id) chooseTake(t.id);
        };
        list.append(b);
      }
    }
  }
  if (!live) {
    const panel = $("#lifecycle-state");
    panel.replaceChildren(
      el(
        "h2",
        current.lifecycle === "expired"
          ? "This recording has expired"
          : "Your files have been deleted",
      ),
    );
    const b = el(
      "button",
      current.lifecycle === "expired"
        ? "Upload again"
        : "Start a new recording",
      "secondary",
    );
    b.onclick = () => {
      newDraft();
      if (current.lifecycle === "expired") $("#file-input").click();
    };
    panel.append(b);
  }
}
async function selectFile(file) {
  if (!file || busy()) return;
  const epoch = ++S.validation;
  S.validating = true;
  render();
  error("", "#input-error");
  try {
    if (!/\.(wav|flac)$/i.test(file.name))
      throw new Error("Choose a WAV or FLAC file.");
    if (!file.size) throw new Error("This file is empty.");
    if (file.size > S.boot.capabilities.max_bytes)
      throw new Error(messages.FILE_TOO_LARGE);
    let decoded = null;
    const ac = new AudioContext();
    try {
      decoded = await ac.decodeAudioData(await file.arrayBuffer());
    } catch {
    } finally {
      await ac.close();
    }
    if (epoch !== S.validation) return;
    if (decoded && decoded.duration < S.boot.capabilities.min_duration_seconds)
      throw new Error("Choose a recording that is at least 3 seconds long.");
    if (decoded && decoded.duration > S.boot.capabilities.max_duration_seconds)
      throw new Error("Choose a recording no longer than 20 seconds.");
    stopAudio();
    save();
    if (S.local) URL.revokeObjectURL(S.local);
    S.file = file;
    S.local = URL.createObjectURL(file);
    S.meta = {
      duration_seconds: decoded?.duration,
      detected_format: file.name.split(".").pop().toUpperCase(),
      waveform_peaks: decoded ? Player.peaks(decoded) : null,
    };
    S.wid = null;
    S.take = null;
    S.intent = null;
    S.expanded = true;
    S.unknown = false;
    resultPlayer.clear();
    resultKey = "";
    save();
  } catch (e) {
    if (epoch === S.validation) error(e.message, "#input-error");
  } finally {
    if (epoch === S.validation) {
      S.validating = false;
      render();
    }
  }
}
function newDraft() {
  if (S.phase) return;
  save();
  stopAudio();
  ++S.validation;
  S.validating = false;
  if (S.local) URL.revokeObjectURL(S.local);
  Object.assign(S, {
    wid: null,
    file: null,
    local: null,
    meta: null,
    take: null,
    voice: "voice-01",
    intent: null,
    unknown: false,
    expanded: true,
  });
  $("#file-input").value = "";
  error("", "#input-error");
  inputPlayer.clear();
  resultPlayer.clear();
  inputKey = "";
  resultKey = "";
  save();
  render();
}
async function sample() {
  if (!S.boot || S.sampleLoading || busy()) return;
  const epoch = ++S.validation;
  S.validating = false;
  S.sampleLoading = true;
  render();
  try {
    const r = await fetch(S.boot.sample.original_url);
    if (!r.ok) throw new Error("The sample is unavailable. Try again.");
    const blob = await r.blob();
    if (epoch !== S.validation) return;
    await selectFile(
      new File([blob], "papervoice-sample.wav", { type: "audio/wav" }),
    );
  } catch (e) {
    if (epoch === S.validation) error(e.message);
  } finally {
    S.sampleLoading = false;
    render();
  }
}
async function submit() {
  if ($("#generate").disabled) return;
  const existing = w()?.takes.find(
    (t) => t.voice_id === S.voice && t.model_version === S.boot.model_version,
  );
  if (existing) {
    chooseTake(existing.id);
    $("#result").scrollIntoView({ block: "start" });
    return;
  }
  const failed = w()?.last_job;
  S.intent = {
    uploadId: crypto.randomUUID(),
    jobId: crypto.randomUUID(),
    voiceId: S.voice,
    wid: S.wid,
    retryOf:
      failed?.status === "failed" && failed.voice_id === S.voice
        ? failed.id
        : null,
  };
  save();
  await continueSubmission();
}
async function continueSubmission() {
  const intent = S.intent;
  if (!intent) return;
  error("");
  S.unknown = false;
  stopAudio();
  try {
    if (!intent.wid) {
      S.phase = "uploading";
      render();
      let result;
      try {
        result = (await api("/requests/" + intent.uploadId)).workspace;
      } catch (e) {
        if (e.status !== 404) throw e;
      }
      if (!result) {
        if (!S.file) {
          S.phase = null;
          S.unknown = false;
          S.intent = null;
          save();
          throw new Error(
            "Your file was not uploaded. Choose it again to continue.",
          );
        }
        const form = new FormData();
        form.append("file", S.file);
        form.append("upload_request_id", intent.uploadId);
        result = await api("/workspaces", { method: "POST", body: form });
      }
      merge(result);
      intent.wid = result.id;
      S.wid = result.id;
      S.file = null;
      if (S.local) URL.revokeObjectURL(S.local);
      S.local = null;
      save();
    }
    S.phase = "preparing";
    render();
    let result;
    try {
      result = (await api("/requests/" + intent.jobId)).workspace;
    } catch (e) {
      if (e.status !== 404) throw e;
    }
    if (!result)
      result = await api("/workspaces/" + intent.wid + "/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          voice_id: intent.voiceId,
          job_request_id: intent.jobId,
          retry_of_job_id: intent.retryOf,
        }),
      });
    merge(result);
    S.intent = null;
    S.phase = null;
    save();
    render();
    pollSoon();
  } catch (e) {
    S.phase = null;
    S.unknown = !e.status;
    if (e.status === 503) S.boot.service_state = "unavailable";
    if (e.status && e.status !== 503 && e.status !== 429) {
      S.intent = null;
      save();
    }
    error(
      S.unknown
        ? "Connection interrupted. Your request may have been accepted. Check again to recover it."
        : e.message,
    );
    render();
  }
}
async function download(workspace, take) {
  if (workspace.id === deletedUnknown) {
    showDeletionUnknown();
    return;
  }
  try {
    const r = await fetch(take.audio_url + "?download=true", {
      credentials: "same-origin",
    });
    if (!r.ok) throw new Error();
    const url = URL.createObjectURL(await r.blob()),
      a = el("a");
    a.href = url;
    a.download = take.download_filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  } catch {
    error("We couldn’t download this take. Try again.");
    await refresh().catch(() => {});
  }
}
async function refresh() {
  const data = await api("/workspaces");
  if (!S.intent && S.unknown) {
    S.unknown = false;
    error("");
  }
  for (const x of data.workspaces) {
    const old = S.workspaces.get(x.id);
    merge(x);
    if (
      x.id === S.wid &&
      old?.active_job &&
      !x.active_job &&
      x.takes.length > old.takes.length
    ) {
      if (resultPlayer.audio.paused) {
        S.take = x.takes.at(-1).id;
        S.expanded = false;
      } else
        error(
          "A new take is ready. Choose it in Your takes when you are ready.",
        );
    }
  }
  render();
  save();
  if (S.overlay === "session") renderSession();
}
let pollTimer = null,
  delay = 2000,
  lastServiceCheck = 0;
function pollSoon() {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, 250);
}
async function poll() {
  if (S.polling) return;
  S.polling = true;
  try {
    if (
      S.boot?.service_state !== "ready" ||
      Date.now() - lastServiceCheck > 30000
    ) {
      S.boot = await api("/bootstrap");
      lastServiceCheck = Date.now();
    }
    await refresh();
    delay = 2000;
  } catch (e) {
    delay = Math.min(delay * 2, 15000);
    S.unknown = true;
    error(
      w()?.active_job
        ? "Reconnecting to your task. The server may still be processing."
        : "Connection interrupted. Check again before submitting a new task.",
    );
    render();
  } finally {
    S.polling = false;
    clearTimeout(pollTimer);
    const active =
      activeSession() || S.unknown || S.boot?.service_state !== "ready";
    const expiry = Math.min(
      ...[...S.workspaces.values()]
        .filter((x) => x.lifecycle === "active")
        .map((x) =>
          Math.max(500, x.expires_at * 1000 - Date.now() - S.serverOffset),
        ),
    );
    pollTimer = setTimeout(
      poll,
      active ? (document.hidden ? 15000 : delay) : Math.min(expiry, 30000),
    );
  }
}
async function check() {
  if (deletedUnknown) {
    await recoverDeletion();
    return;
  }
  try {
    S.boot = await api("/bootstrap");
    if (S.intent) await continueSubmission();
    else {
      await refresh();
      S.unknown = false;
      error("");
      render();
    }
  } catch (e) {
    error(e.message);
  }
}
function navigate(url, push = true) {
  stopAudio();
  const target = new URL(url, location.href);
  if (S.overlay) {
    closeOverlay(false);
    history.replaceState({}, "", target.pathname + target.hash);
  } else if (push) history.pushState({}, "", target.pathname + target.hash);
  showRoute();
}
function showRoute() {
  const path = location.pathname;
  shownRoute = path + location.hash;
  $("#studio-page").hidden = path !== "/" && path !== "/studio";
  $("#help-page").hidden = path !== "/how-it-works";
  $$(".desktop-nav a[data-nav]").forEach((a) =>
    a.classList.toggle("active", a.getAttribute("href") === path),
  );
  if (!["/", "/studio", "/how-it-works"].includes(path)) navigate("/");
  requestAnimationFrame(() => {
    if (location.hash)
      document.getElementById(location.hash.slice(1))?.scrollIntoView();
    else window.scrollTo(0, 0);
  });
  render();
}
document.addEventListener("click", (e) => {
  const a = e.target.closest("a[data-nav]");
  if (!a || e.metaKey || e.ctrlKey) return;
  e.preventDefault();
  navigate(a.getAttribute("href"));
});
let shownRoute = null;
function openOverlay(kind) {
  if (!S.overlay) {
    returnFocus = document.activeElement;
    history.pushState({ overlay: true }, "", location.href);
    $("#overlay").showModal();
  }
  S.overlay = kind;
  $("#overlay").dataset.mode = kind;
  $("#overlay-close").hidden = false;
  if (kind === "menu") {
    $("#overlay-title").textContent = "PaperVoice";
    const nav = el("nav", null, "menu-links");
    for (const [text, href] of [
      ["Home", "/"],
      ["How it works", "/how-it-works"],
      ["Experiment cases", "/static/casebook/index.html"],
    ]) {
      const a = el("a", text);
      a.href = href;
      if (!href.startsWith("/static/")) a.dataset.nav = "";
      a.className = "secondary";
      nav.append(a);
    }
    const b = el("button", "Recent recordings", "secondary");
    b.onclick = () => openOverlay("session");
    nav.append(b);
    $("#overlay-content").replaceChildren(nav);
  } else if (kind === "session") {
    sessionListKey = "";
    $("#overlay-title").textContent = "Recent recordings";
    $("#overlay-content").textContent = "Loading your recordings…";
    refresh()
      .then(renderSession)
      .catch(() => {
        $("#overlay-content").replaceChildren(
          el("p", "We couldn’t load your session."),
        );
        const b = el("button", "Try again", "secondary");
        b.onclick = () => openOverlay("session");
        $("#overlay-content").append(b);
      });
  }
  $("#overlay-close").focus({ preventScroll: true });
}
function closeOverlay(back = true) {
  if (S.overlay === "deleting") return;
  S.overlay = null;
  $("#overlay").close();
  if (back && history.state?.overlay) history.back();
  returnFocus?.focus({ preventScroll: true });
}
window.addEventListener("popstate", () => {
  if (S.overlay) {
    if (S.overlay === "deleting") {
      history.pushState({ overlay: true }, "", location.href);
      return;
    }
    if (S.overlay === "delete" && overlayOrigin === "session") {
      history.pushState({ overlay: true }, "", location.href);
      keepFiles();
      return;
    }
    closeOverlay(false);
  } else if (shownRoute !== location.pathname + location.hash) showRoute();
});
$("#overlay").addEventListener("cancel", (e) => {
  e.preventDefault();
  if (S.overlay === "delete") keepFiles();
  else closeOverlay();
});
$("#overlay").addEventListener("keydown", (e) => {
  if (e.key !== "Tab") return;
  const items = [
    ...$("#overlay").querySelectorAll(
      "button:not(:disabled),a[href],input:not(:disabled),[tabindex='0']",
    ),
  ].filter((element) => element.getClientRects().length && !element.hidden);
  if (!items.length) {
    e.preventDefault();
    return;
  }
  const first = items[0],
    last = items.at(-1);
  if (e.shiftKey && document.activeElement === first) {
    e.preventDefault();
    last.focus();
  } else if (!e.shiftKey && document.activeElement === last) {
    e.preventDefault();
    first.focus();
  }
});
$("#overlay").addEventListener("click", (e) => {
  const r = e.currentTarget.getBoundingClientRect();
  if (
    e.target === e.currentTarget &&
    (e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom)
  ) {
    if (S.overlay === "delete") keepFiles();
    else closeOverlay();
  }
});
function renderSession() {
  if (S.overlay !== "session") return;
  const panel = $("#overlay-content"),
    scroll = $("#overlay").scrollTop;
  const items = [...S.workspaces.values()]
    .filter((x) => x.lifecycle === "active")
    .sort((a, b) => b.uploaded_at - a.uploaded_at);
  const key =
    items.map((x) => x.id + ":" + x.revision).join(",") +
    ":" +
    !!S.phase +
    ":" +
    deletedUnknown;
  if (key === sessionListKey) return;
  sessionListKey = key;
  const focusKey = document.activeElement?.dataset.focusKey;
  panel.replaceChildren(
    el("p", "Your recordings and the voices you’ve tried.", "small"),
    el("hr"),
  );
  if (!items.length)
    panel.append(
      el("h3", "No recordings yet"),
      el("p", "Uploaded recordings and their takes will appear here."),
    );
  for (const x of items) {
    const box = el("article", null, "session-workspace");
    const heading = el("div", null, "row"),
      name = el("h3", x.source.original_filename);
    name.title = x.source.original_filename;
    heading.append(
      name,
      el(
        "span",
        x.active_job ? "Creating" : x.takes.length ? "Ready" : "Uploaded",
        "badge",
      ),
    );
    box.append(
      heading,
      el(
        "p",
        x.source.duration_seconds.toFixed(1) +
          " seconds · " +
          x.takes.length +
          (x.takes.length === 1 ? " take" : " takes"),
        "small",
      ),
      el("p", until(x), "small"),
    );
    const open = el("button", "Open workspace →", "primary wide");
    open.dataset.focusKey = "open-" + x.id;
    open.onclick = () => {
      if (S.phase) {
        error(
          "Wait until the upload is accepted before opening another recording.",
        );
        return;
      }
      save();
      const previous = preferences[x.id];
      if (S.local) URL.revokeObjectURL(S.local);
      Object.assign(S, {
        file: null,
        local: null,
        wid: x.id,
        take: previous?.take || x.takes.at(-1)?.id || null,
        voice:
          x.active_job?.voice_id ||
          previous?.voice ||
          x.takes.at(-1)?.voice_id ||
          "voice-01",
        expanded: !x.takes.length,
        unknown: false,
      });
      navigate("/");
      save();
      if (deletedUnknown === x.id) recoverDeletion();
    };
    box.append(open);
    if (x.active_job)
      box.append(
        identity(
          x.active_job.voice_id,
          "Creating " + voice(x.active_job.voice_id)?.name,
        ),
      );
    for (const t of x.takes) {
      const row = el("div", null, "session-take");
      row.append(
        identity(
          t.voice_id,
          voice(t.voice_id)?.name + " · Take " + t.take_number,
        ),
      );
      const button = el("button", "Download WAV", "text");
      button.dataset.focusKey = t.id;
      button.disabled = x.id === deletedUnknown;
      button.onclick = () => download(x, t);
      row.append(button);
      box.append(row);
    }
    const del = el("button", "Delete files", "text danger");
    del.dataset.focusKey = "delete-" + x.id;
    del.onclick = () => confirmDelete(x.id);
    box.append(del);
    panel.append(box);
  }
  panel.append(
    el(
      "p",
      "Files expire one hour after upload. Starting a new recording keeps earlier work here until it expires.",
      "small",
    ),
  );
  const add = el(
    "button",
    items.length ? "Start a new recording" : "Open studio",
    "secondary wide",
  );
  add.disabled = !!S.phase;
  add.dataset.focusKey = "new";
  add.onclick = () => {
    if (items.length) newDraft();
    navigate("/");
  };
  panel.append(add);
  if (focusKey)
    panel
      .querySelector('[data-focus-key="' + focusKey + '"]')
      ?.focus({ preventScroll: true });
  $("#overlay").scrollTop = scroll;
}
function confirmDelete(wid) {
  if (deletedUnknown) {
    showDeletionUnknown();
    return;
  }
  deleteReturnFocus = document.activeElement?.dataset.focusKey;
  overlayOrigin = S.overlay === "session" ? "session" : null;
  overlayScroll = $("#overlay").scrollTop;
  if (!S.overlay) openOverlay("delete");
  S.overlay = "delete";
  $("#overlay").dataset.mode = "delete";
  deleteTarget = wid;
  $("#overlay-title").textContent = "Delete this workspace’s audio?";
  $("#overlay-close").hidden = true;
  const panel = $("#overlay-content");
  panel.replaceChildren(
    el(
      "p",
      "This removes the uploaded recording and all its generated versions from the service.",
    ),
  );
  panel.append(el("p", "Downloaded copies stay on your device.", "small"));
  const actions = el("div", null, "actions delete-actions"),
    keep = el("button", "Keep files", "secondary"),
    remove = el("button", "Delete files", "primary destructive");
  keep.onclick = keepFiles;
  remove.onclick = performDelete;
  actions.append(keep, remove);
  panel.append(actions);
  keep.focus();
}
function keepFiles() {
  deleteTarget = null;
  deletedUnknown = null;
  storage.set("delete-intent", null);
  if (overlayOrigin === "session") {
    S.overlay = "session";
    $("#overlay").dataset.mode = "session";
    $("#overlay-title").textContent = "Recent recordings";
    $("#overlay-close").hidden = false;
    sessionListKey = "";
    renderSession();
    if (deleteReturnFocus)
      $("#overlay-content")
        .querySelector('[data-focus-key="' + deleteReturnFocus + '"]')
        ?.focus({ preventScroll: true });
    $("#overlay").scrollTop = overlayScroll;
  } else closeOverlay();
}
async function performDelete() {
  const wid = deleteTarget || deletedUnknown;
  if (!wid) return;
  deletedUnknown = wid;
  storage.set("delete-intent", wid);
  S.overlay = "deleting";
  $("#overlay").dataset.mode = "deleting";
  $("#overlay-close").hidden = true;
  $("#overlay-title").textContent = "Deleting your files";
  $("#overlay-content").replaceChildren(el("p", "Deleting…"));
  if (wid === S.wid) stopAudio();
  try {
    let x = await api("/workspaces/" + wid);
    if (x.lifecycle !== "deleted")
      x = await api("/workspaces/" + wid, { method: "DELETE" });
    merge(x);
    deleteTarget = null;
    deletedUnknown = null;
    storage.set("delete-intent", null);
    S.overlay = "delete";
    closeOverlay();
    render();
  } catch {
    showDeletionUnknown();
  }
}
async function recoverDeletion() {
  try {
    const x = await api("/workspaces/" + deletedUnknown);
    merge(x);
    if (x.lifecycle === "deleted" || x.lifecycle === "expired") {
      deleteTarget = null;
      deletedUnknown = null;
      storage.set("delete-intent", null);
      if (S.overlay === "delete-unknown") closeOverlay();
      render();
    } else showDeletionUnknown();
  } catch {
    showDeletionUnknown();
  }
}
function showDeletionUnknown() {
  if (!S.overlay) openOverlay("delete-unknown");
  S.overlay = "delete-unknown";
  $("#overlay").dataset.mode = "delete-unknown";
  $("#overlay-close").hidden = false;
  $("#overlay-title").textContent = "We couldn’t confirm deletion";
  const b = el("button", "Try again", "secondary");
  b.onclick = performDelete;
  $("#overlay-content").replaceChildren(
    el(
      "p",
      "Check the same workspace again to confirm whether its files were removed.",
    ),
    b,
  );
  render();
}
$("#menu-button").onclick = () => openOverlay("menu");
$("#session-button").onclick = () => openOverlay("session");
$("#overlay-close").onclick = () => closeOverlay();
$$("[data-record]").forEach(button => button.onclick = async () => {
  if (!S.boot || busy() || S.validating || S.sampleLoading) return;
  try {
    const { recordClip } = await import("./recorder.js");
    if (busy() || S.validating || S.sampleLoading) return;
    stopAudio();
    const file = await recordClip();
    if (file && !busy()) {
      await selectFile(file);
    }
  } catch (e) { error(e.message); }
});
$("#choose-file").onclick = $("#replace-file").onclick = () =>
  $("#file-input").click();
$("#file-input").onchange = (e) => {
  selectFile(e.target.files[0]);
  e.target.value = "";
};
$("#clear-file").onclick = () => {
  if (!busy()) newDraft();
};
$$("[data-sample]").forEach((b) => (b.onclick = sample));
$("#generate").onclick = submit;
$("#check-connection").onclick = check;
$("#download-take").onclick = () => {
  const t = w()?.takes.find((x) => x.id === S.take);
  if (t) download(w(), t);
};
$("#delete-files").onclick = () => confirmDelete(S.wid);
$("#another-voice").onclick = $("#edit-choices").onclick = () => {
  S.expanded = true;
  render();
  $("#voices-section").scrollIntoView({ block: "center" });
  $("#voices input:checked")?.focus();
};
for (const name of ["dragenter", "dragover"])
  $("#dropzone").addEventListener(name, (e) => {
    e.preventDefault();
    if (!busy()) $("#dropzone").classList.add("dragging");
  });
for (const name of ["dragleave", "drop"])
  $("#dropzone").addEventListener(name, (e) => {
    e.preventDefault();
    $("#dropzone").classList.remove("dragging");
  });
$("#dropzone").addEventListener("drop", (e) => {
  if (busy()) return;
  if (e.dataTransfer.files.length !== 1)
    return error("Choose one recording at a time.", "#input-error");
  selectFile(e.dataTransfer.files[0]);
});
window.addEventListener("beforeunload", (e) => {
  if (S.phase) {
    e.preventDefault();
    e.returnValue = "";
  }
});
window.addEventListener("online", () => {
  check();
  pollSoon();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pollSoon();
});
const faq = [
  [
    "Which recordings work best?",
    "Use one person speaking English in a clear 3–20 second WAV or FLAC recording, no larger than 10 MiB (10,485,760 bytes). Background noise and overlapping speech can affect the result.",
  ],
  [
    "Can I choose the output voice?",
    "Yes. Preview the available presets and choose one before generating. These are supported presets, not arbitrary voice cloning or verified child voices.",
  ],
  [
    "Will every word sound exactly the same?",
    "The system aims to preserve speech content, but errors can happen. Listen to the result before sharing it.",
  ],
  [
    "Does this guarantee anonymity?",
    "No. Identity may still be inferred from the speech, context or other information.",
  ],
  [
    "What if I close the page?",
    "Keep the tab open until upload and task acceptance finish. Then return in the same browser to reconnect to your session. Files are only available until their expiry time. Unsubmitted local files need to be selected again after refresh.",
  ],
];
for (const [q, a] of faq) {
  const article = el("article", null, "card");
  article.append(el("h4", q), el("p", a));
  $("#faq-items").append(article);
}
async function initialize() {
  error("");
  try {
    S.boot = await api("/bootstrap");
    mountVoices();
    $("#limits").textContent =
      "WAV / FLAC · " + S.boot.capabilities.min_duration_seconds + "–" +
      S.boot.capabilities.max_duration_seconds + " seconds · up to " +
      (S.boot.capabilities.max_bytes / 1048576).toLocaleString() + " MiB";
    S.intent = storage.get("intent");
    const saved = storage.get("current");
    if (saved)
      Object.assign(S, {
        wid: saved.wid,
        voice: saved.voice || "voice-01",
        take: saved.take,
      });
    if (!voice(S.voice)) S.voice = "voice-01";
    await refresh();
    if (S.wid && !w()) S.wid = null;
    if (w()?.takes.length && !w()?.active_job) S.expanded = false;
    if (S.intent) {
      S.wid = S.intent.wid || S.wid;
      S.voice = S.intent.voiceId;
      S.unknown = true;
    }
    homePlayer.setSources(
      {
        original: { url: S.boot.sample.original_url },
        anonymous: { url: S.boot.sample.anonymous_url },
      },
      "anonymous",
    );
    showRoute();
    if (S.intent) await continueSubmission();
    if (deletedUnknown) await recoverDeletion();
    pollSoon();
  } catch (e) {
    error(
      "Could not connect to PaperVoice. Check your connection and try again.",
    );
    const retry = el("button", "Check again", "secondary");
    retry.onclick = initialize;
    $("#global-error").append(retry);
    showRoute();
  }
}
initialize();
